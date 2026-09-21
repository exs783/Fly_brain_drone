import copy

import pytest
from jsonschema import ValidationError

from config import load, validate
from control.arbiter import Arbiter
from semantic.mock_vlm import MockVLM

CFG = load()
MAXV = CFG["arbiter"]["max_speed"]


def reflex(**kw):
    r = {"t": 10.0, "steer": 0.5, "speed": 1.0, "climb": 0.0,
         "avoid": {"active": False, "vector": [0, 0, 0]}, "confidence": 0.9}
    r.update(kw)
    return r


def goal(**kw):
    g = {"t": 10.0, "mode": "APPROACH", "target": {"label": "food", "bearing_deg": 15.0, "seen": True},
         "desired_heading_deg": 15.0, "desired_altitude_m": 2.0, "speed_cap": 0.5, "rationale": "x"}
    g.update(kw)
    return g


def step(r, g, t=10.0, **kw):
    return Arbiter(CFG).step(r, g, t, **kw)


def test_schemas_accept_examples_and_reject_bad():
    validate("neural_activity", {"t": 1.0, "cell_order": ["T4a", "LPLC2"], "activity": [0.1, 0.2], "frame_id": 1})
    validate("reflex", reflex())
    validate("goal", goal())
    with pytest.raises(ValidationError):
        validate("neural_activity", {"t": 1.0, "cell_order": ["T4a"], "activity": [0.1, 0.2], "frame_id": 1})
    with pytest.raises(ValidationError):
        validate("reflex", reflex(steer=2))
    with pytest.raises(ValidationError):
        validate("goal", goal(mode="DANCE"))


def test_approach_brain_drives_goal_caps_speed():
    sp = step(reflex(), goal())
    assert sp["vx"] == pytest.approx(0.5 * MAXV)  # speed_cap 0.5
    assert sp["yaw_rate_dps"] == pytest.approx(0.5 * CFG["arbiter"]["max_yaw_rate_dps"])


@pytest.mark.parametrize("g,t", [(None, 10.0), (goal(), 99.0), ({"junk": 1}, 10.0)])
def test_missing_stale_or_invalid_goal_falls_back_to_search(g, t):
    sp = step(reflex(), g, t=t)
    assert sp["vx"] <= CFG["arbiter"]["search_speed_cap"] * MAXV + 1e-9
    assert sp["vx"] > 0  # brain still flies


@pytest.mark.parametrize("mode", ["HOLD", "ABORT"])
def test_hold_abort_zero_motion(mode):
    sp = step(reflex(), goal(mode=mode))
    assert (sp["vx"], sp["vy"], sp["vz"], sp["yaw_rate_dps"]) == (0, 0, 0, 0)


def test_search_scans_when_brain_unsure():
    sp = step(reflex(confidence=0.0, steer=-1), goal(mode="SEARCH"))
    assert sp["yaw_rate_dps"] == CFG["arbiter"]["scan_yaw_rate_dps"]


def test_avoid_veto_beats_goal_cap():
    sp = step(reflex(avoid={"active": True, "vector": [0, -2, 0]}), goal(speed_cap=0.1))
    assert (sp["vx"], sp["vy"]) == (0, -CFG["arbiter"]["avoid_speed"])
    assert sp["yaw_rate_dps"] == 0


def test_altitude_clamps():
    up, down = reflex(climb=1.0), reflex(climb=-1.0)
    assert step(up, goal(), altitude_m=99)["vz"] == 0
    assert step(down, goal(), altitude_m=0.0)["vz"] == 0
    assert step(up, goal(), altitude_m=2)["vz"] > 0


def test_total_speed_clamped():
    cfg = copy.deepcopy(CFG)
    cfg["arbiter"]["max_speed"] = 1.0
    sp = Arbiter(cfg).step(reflex(climb=1.0), goal(speed_cap=1.0), 10.0)
    assert (sp["vx"] ** 2 + sp["vy"] ** 2 + sp["vz"] ** 2) ** 0.5 <= 1.0 + 1e-9


@pytest.mark.parametrize("bad", [reflex(steer=5), reflex(steer=float("nan")), {"junk": 1}])
def test_bad_reflex_gives_zero_setpoint_not_crash(bad):
    sp = step(bad, goal())
    assert (sp["vx"], sp["vy"], sp["vz"], sp["yaw_rate_dps"]) == (0, 0, 0, 0)
    validate("setpoint", sp)


@pytest.mark.parametrize("truth,mode", [
    ({"seen": False, "bearing_deg": 0, "range_m": 9}, "SEARCH"),
    ({"seen": True, "bearing_deg": 20, "range_m": 5}, "APPROACH"),
    ({"seen": True, "bearing_deg": 1, "range_m": 0.5}, "INSPECT"),
])
def test_mock_vlm(truth, mode):
    g = MockVLM(lambda: truth, CFG).decide(None, {"t": 3.0}, "find food", None)
    validate("goal", g)
    assert g["mode"] == mode


def test_loop_holds_20hz_and_stays_in_bounds():
    """§13 integration: mock VLM @1 Hz -> arbiter @20 Hz, fake PX4 sink, simulated clock."""
    hz, vlm_hz = CFG["rates"]["setpoint_hz"], CFG["rates"]["vlm_hz"]
    truth = {"seen": True, "bearing_deg": 10.0, "range_m": 5.0}
    vlm, arb, g, out = MockVLM(lambda: truth, CFG), Arbiter(CFG), None, []
    for i in range(5 * hz):
        t = i / hz
        if i % (hz // vlm_hz) == 0:
            g = vlm.decide(None, {"t": t}, "find food", g)
        out.append(arb.step(reflex(t=t), g, t))
    assert len(out) == 5 * hz
    assert all((s["vx"] ** 2 + s["vy"] ** 2 + s["vz"] ** 2) ** 0.5 <= MAXV + 1e-9 for s in out)
    assert all(b["t"] - a["t"] == pytest.approx(1 / hz) for a, b in zip(out, out[1:]))


def test_search_scans_when_vlm_says_target_unseen_even_if_reflex_is_confident():
    g = goal(mode="SEARCH", target={"label": "food", "bearing_deg": 0.0, "seen": False})
    assert step(reflex(confidence=0.9, steer=-1), g)["yaw_rate_dps"] == CFG["arbiter"]["scan_yaw_rate_dps"]
    g_seen = goal(mode="SEARCH", target={"label": "food", "bearing_deg": 0.0, "seen": True})
    assert step(reflex(confidence=0.9, steer=-1), g_seen)["yaw_rate_dps"] < 0  # brain keeps steering
