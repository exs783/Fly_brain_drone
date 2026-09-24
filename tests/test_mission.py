"""Mission: takeoff -> search/approach -> glide down -> land. Pure state machine, fake link and inner policy (no sim)."""
import math

import numpy as np
import pytest

from config import load
from control.mission import MissionPolicy
from eval.metrics import touchdown
from sim.client import make_setpoint

CFG = load()
FOV, R = CFG["sim_link"]["camera_fov_deg"], 0.4
K, PAD = CFG["mission"]["range_k"], CFG["mission"]["blob_pad_px"]
F_PX = 80 / math.tan(math.radians(FOV / 2))


class Link:
    def __init__(self):
        self.calls = []

    def takeoff(self):
        self.calls.append("takeoff")

    def land(self):
        self.calls.append("land")


class Inner:
    last = {"mode": "APPROACH"}

    def reset(self):
        pass

    def __call__(self, ctx):
        return make_setpoint(vx=0.3, yaw_rate_dps=5)


def frame(slant=None, cx=79.5):
    """160x120 grey frame; food at `slant` metres (column cx), drawn as the sim renders it (fitted width = range_k*2*f*R/slant + pad), or none."""
    f = np.full((120, 160, 3), 100, np.uint8)
    if slant:
        yy, xx = np.mgrid[:120, :160]
        f[(xx - cx) ** 2 + (yy - 60) ** 2 <= ((K * 2 * F_PX * R / slant + PAD) / 2) ** 2] = (255, 217, 0)
    return f


def ctx(i, alt, slant=None, x=0.0, cx=79.5, yaw=0.0):
    """x: metres travelled north (PX4 position estimate)."""
    return {"header": {"t": 0.05 * i, "frame_id": i, "pos": [x, 0.0, alt], "yaw_deg": yaw}, "rgb": frame(slant, cx)}


def slant_for(d_h, alt):
    return math.hypot(d_h, alt - R)


def airborne():
    link = Link()
    p = MissionPolicy(CFG, Inner(), link)
    p.reset()
    p(ctx(0, 0.0))
    p(ctx(1, 2.0))
    assert p.phase == "FLY"
    return p, link


def test_takeoff_commanded_once_holds_still_then_flies():
    link = Link()
    p = MissionPolicy(CFG, Inner(), link)
    p.reset()
    sps = [p(ctx(i, a)) for i, a in enumerate([0.0, 0.0, 1.0])]
    assert link.calls == ["takeoff"] and p.phase == "TAKEOFF" and all(sp["vx"] == 0.0 for sp in sps)
    p(ctx(3, 1.8))
    assert p.phase == "FLY" and link.calls == ["takeoff"]


def test_takeoff_timeout_fails_without_landing_command():
    link = Link()
    p = MissionPolicy(CFG, Inner(), link)
    p.reset()
    p(ctx(0, 0.0))
    late = {**ctx(1, 0.0), "header": {**ctx(1, 0.0)["header"], "t": CFG["mission"]["takeoff_timeout_s"] + 1}}
    p(late)
    assert p.phase == "FAILED" and link.calls == ["takeoff"]


def test_no_target_holds_search_altitude():
    p, link = airborne()
    sp = p(ctx(2, 2.0))
    assert p.phase == "FLY" and sp["vz"] == pytest.approx(0.0, abs=1e-6) and sp["vx"] == pytest.approx(0.3)


def test_glide_slope_descends_as_the_target_gets_close():
    p, _ = airborne()
    far, near = p(ctx(2, 2.0, slant_for(3.0, 2.0))), p(ctx(3, 2.0, slant_for(1.2, 2.0)))
    assert far["vz"] < 0 and near["vz"] < 0 and near["vz"] <= far["vz"]  # steeper as it closes in
    assert far["vz"] >= -CFG["mission"]["max_descent_mps"] - 1e-9


def test_range_estimate_recovers_horizontal_distance():
    p, _ = airborne()
    assert p._distance(frame(slant_for(2.0, 2.0)), 2.0) == pytest.approx(2.0, rel=0.1)


def test_blind_creep_steers_toward_the_last_seen_bearing_and_stops_turning_when_pointed_at_it():
    p, _ = airborne()
    p(ctx(2, 0.9, slant_for(1.6, 0.9), cx=120))  # food seen well to the right of the axis
    assert p._heading > 10
    sp = p(ctx(3, 0.9))  # now clipped out; still facing north
    assert sp["vx"] == CFG["mission"]["creep_mps"] and sp["yaw_rate_dps"] > 0
    sp = p(ctx(4, 0.9, yaw=p._heading))  # turned onto the bearing
    assert sp["yaw_rate_dps"] == pytest.approx(0.0, abs=1e-6)


def test_range_is_the_median_of_recent_frames_so_one_noisy_width_does_not_move_it():
    p, _ = airborne()
    for i in range(2, 5):
        p(ctx(i, 2.0, slant_for(3.0, 2.0)))
    good = p._d
    p(ctx(5, 2.0, slant_for(1.0, 2.0)))  # one wildly wrong (too-wide) blob
    assert abs(p._d - good) < 0.3


def test_blob_clipped_by_the_frame_edge_is_not_ranged():
    p, _ = airborne()
    f = frame()
    f[50:70, :12] = (255, 217, 0)  # half a food blob sliding out the left edge
    assert p._distance(f, 2.0) is None


def test_blob_clipped_by_the_bottom_edge_is_not_ranged():
    p, _ = airborne()
    f = frame()
    f[100:, 70:90] = (255, 217, 0)  # top cap of a sphere whose centre is below the frame: narrower than the real thing
    assert p._distance(f, 2.0) is None


def test_over_target_but_still_high_stops_forward_motion_then_lands_when_low():
    p, link = airborne()
    sp = p(ctx(2, 1.6, slant_for(0.5, 1.6)))
    assert sp["vx"] == 0.0 and sp["vz"] < 0 and link.calls == ["takeoff"]
    sp = p(ctx(3, 0.9, slant_for(0.5, 0.9)))
    assert p.phase == "LAND" and link.calls == ["takeoff", "land"] and sp["vx"] == sp["vz"] == 0.0
    p(ctx(4, 0.5, slant_for(0.5, 0.5)))
    assert link.calls.count("land") == 1  # commanded once


def test_too_close_to_range_creeps_straight_then_lands_when_the_vehicle_has_moved_far_enough():
    p, link = airborne()
    p(ctx(2, 0.9, slant_for(1.2, 0.9)))  # last good range: ~1.2 m; then the food clips out of the frame
    x = None
    for i in range(3, 3 + 100):  # the vehicle actually creeps at 0.2 m/s (commanded 0.3)
        x = 0.2 * 0.05 * (i - 2)
        sp = p(ctx(i, 0.9, x=x))
        if p.phase == "LAND":
            break
        assert sp["vx"] == CFG["mission"]["creep_mps"] and sp["yaw_rate_dps"] == 0.0
    assert p.phase == "LAND" and link.calls[-1] == "land"
    assert 0.4 < x < 0.65  # 1.2 - 0.7 = ~0.5 m of travel, not the 0.9 m a commanded-speed estimate would demand


def test_creep_that_goes_nowhere_lands_at_the_backstop():
    p, link = airborne()
    p(ctx(2, 0.9, slant_for(1.2, 0.9)))
    for i in range(3, 3 + int(CFG["mission"]["lost_land_s"] * 20) + 2):
        p(ctx(i, 0.9))  # position never changes: stuck
    assert p.phase == "LAND" and link.calls[-1] == "land"


def test_food_clipping_out_the_bottom_at_range_creeps_instead_of_climbing_back():
    p, link = airborne()
    p(ctx(2, 1.4, slant_for(2.9, 1.4)))  # good range 2.9 m, then only the top cap of the sphere is left at the bottom edge
    clipped = ctx(3, 1.4)
    clipped["rgb"][105:, 70:90] = (255, 217, 0)
    sps = []
    for i in range(3, 3 + 80):  # 4 s: longer than lost_hold_s, which would otherwise send it back up to cruise height
        clipped["header"] = {**clipped["header"], "t": 0.05 * i, "pos": [0.2 * 0.05 * (i - 2), 0.0, 1.4]}
        sps.append(p(clipped))
    assert p.phase == "FLY" and all(sp["vx"] == CFG["mission"]["creep_mps"] and sp["yaw_rate_dps"] == 0.0 for sp in sps)
    assert sps[-1]["vz"] <= 0 and "land" not in link.calls


def test_target_lost_while_close_lands_within_the_backstop():
    p, link = airborne()
    p(ctx(2, 1.0, slant_for(1.0, 1.0)))
    for i in range(3, 3 + int(CFG["mission"]["lost_land_s"] * 20) + 2):
        p(ctx(i, 1.0))
    assert p.phase == "LAND" and link.calls[-1] == "land"


def test_target_lost_while_far_keeps_searching_and_climbs_back():
    p, link = airborne()
    p(ctx(2, 1.5, slant_for(3.0, 1.5)))
    sps = [p(ctx(i, 1.5)) for i in range(3, 3 + 80)]
    assert p.phase == "FLY" and "land" not in link.calls and sps[-1]["vz"] > 0


def test_last_shows_phase_for_the_brain_view():
    p, _ = airborne()
    assert p.last["mode"] == "APPROACH"
    p(ctx(2, 0.9, slant_for(0.5, 0.9)))
    assert p.last["mode"] == "LAND"


def test_touchdown_needs_landed_and_within_tolerance():
    assert touchdown((1.0, 0.0, 0.1), (1.5, 0.0), True, 1.0)["mission_success"]
    assert not touchdown((3.0, 0.0, 0.1), (1.5, 0.0), True, 1.0)["mission_success"]
    assert not touchdown((1.0, 0.0, 1.0), (1.0, 0.0), False, 1.0)["mission_success"]
    assert touchdown((3.0, 0.0, 0.1), (0.0, 4.0), True, 1.0)["touchdown_dist_m"] == pytest.approx(5.0)
