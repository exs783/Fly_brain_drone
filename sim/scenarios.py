"""B2 randomized scenarios + scripted resets. Ground truth is used here for scripting only; the brain never sees it.
World frame: x = east, y = north. Headings are degrees clockwise from north (PX4 convention)."""
import math
import xml.etree.ElementTree as ET

from semantic.cv_vlm import food_mask  # noqa: F401 (re-exported for callers)
from sim.client import make_setpoint


def wrap180(a):
    return (a + 180) % 360 - 180


def bearing_deg(frm, to):
    return math.degrees(math.atan2(to[0] - frm[0], to[1] - frm[1])) % 360


def clip(v, lim):
    return max(-lim, min(lim, v))


def load_obstacles(world_path):
    """Circular footprints of the world's `obstacle_*` models: [{"x","y","r","h"}] (h = top height, m)."""
    out = []
    for m in ET.parse(world_path).getroot().iter("model"):
        if not m.get("name", "").startswith("obstacle"):
            continue
        x, y, z = (float(v) for v in m.findtext("pose").split()[:3])
        geom = m.find(".//collision/geometry")
        if (box := geom.find("box")) is not None:
            sx, sy, sz = (float(v) for v in box.findtext("size").split())
            r, height = math.hypot(sx, sy) / 2, sz
        else:
            cyl = geom.find("cylinder")
            r, height = float(cyl.findtext("radius")), float(cyl.findtext("length"))
        out.append({"x": x, "y": y, "r": r, "h": z + height / 2})
    return out


def _seg_dist(a, b, q):
    """Distance from point q to segment a-b (2D)."""
    ax, ay, bx, by = *a, *b
    dx, dy = bx - ax, by - ay
    u = clip(((q[0] - ax) * dx + (q[1] - ay) * dy) / (dx * dx + dy * dy), 1) if dx or dy else 0
    return math.dist(q, (ax + max(0, u) * dx, ay + max(0, u) * dy))


def sample_scenario(rng, cfg, obstacles, home=None):
    """Random food position (annulus around `home`, default eval.home; clear of obstacles, home->food line clear) and start heading."""
    e = cfg["eval"]
    home = tuple(home if home is not None else e["home"])
    for _ in range(1000):
        d, th = rng.uniform(*e["food_range_m"]), rng.uniform(0, 2 * math.pi)
        food = (home[0] + d * math.cos(th), home[1] + d * math.sin(th))
        if all(math.dist(food, (o["x"], o["y"])) > o["r"] + e["food_obstacle_clearance_m"] for o in obstacles) and \
           all(_seg_dist(home, food, (o["x"], o["y"])) > o["r"] + e["path_clearance_m"] for o in obstacles):
            return {"food": food, "yaw_deg": float(rng.uniform(0, 360))}
    raise RuntimeError("no valid food position found; loosen eval clearances")


def go_home(c, cfg, tol_m=0.5, timeout_s=90):
    """Fly (P on heading) to eval.home, then stop."""
    home, last, t_end = tuple(cfg["eval"]["home"]), -1, None
    while True:
        h, _ = c.next_frame(after_id=last)
        last = h["frame_id"]
        if h["truth"] is None:
            continue
        t_end = t_end or h["t"] + timeout_s
        if h["t"] > t_end:
            raise TimeoutError("go_home did not converge")
        if math.dist(h["truth"][:2], home) < tol_m:
            c.send_setpoint(make_setpoint())
            return
        err = wrap180(bearing_deg(h["truth"][:2], home) - h["yaw_deg"])
        c.send_setpoint(make_setpoint(vx=0.8 if abs(err) < 45 else 0.0, yaw_rate_dps=clip(1.5 * err, 45)))


def turn_to(c, heading_deg, tol_deg=6, timeout_s=20):
    """P-turn to a heading. Yaw responds ~0.5 s late, so the gain stays low (K*lag < 1); on timeout just carry on
    (an imprecise start heading is fine, a skipped episode is a waste)."""
    last, t_end = -1, None
    while True:
        h, _ = c.next_frame(after_id=last)
        last, t_end = h["frame_id"], t_end or h["t"] + timeout_s
        err = wrap180(heading_deg - h["yaw_deg"])
        if abs(err) < tol_deg or h["t"] > t_end:
            c.send_setpoint(make_setpoint())
            return
        c.send_setpoint(make_setpoint(yaw_rate_dps=clip(1.0 * err, 60)))


def settle(c, sim_seconds=1.0):
    h, _ = c.next_frame()
    t_end, last = h["t"] + sim_seconds, h["frame_id"]
    while h["t"] < t_end:
        c.send_setpoint(make_setpoint())
        h, _ = c.next_frame(after_id=last)
        last = h["frame_id"]


def _place_food(c, food, attempts=5, frames=40):
    """The server's gz set_pose request can fail when gz is busy: resend until a frame header reports the food there."""
    for _ in range(attempts):
        c.set_food(*food)
        last = -1
        for _ in range(frames):
            h, _ = c.next_frame(after_id=last)
            last = h["frame_id"]
            if math.dist(h["food"], food) < 1e-3:
                return True
    return False


def reset_episode(c, cfg, obstacles, rng, local=False):
    """Home, place the food, face the random start heading, settle. Returns the scenario.
    local=True (data collection): skip the fly-home and place the food around where the drone already is, unless it is
    within reach of an obstacle or far from the origin, in which case go home first."""
    h, _ = c.next_frame()
    here = tuple(h["truth"][:2])
    near_obstacle = any(math.dist(here, (o["x"], o["y"])) < o["r"] + 1.5 for o in obstacles)
    if local and not near_obstacle and math.dist(here, cfg["eval"]["home"]) < 20:
        sc = sample_scenario(rng, cfg, obstacles, home=here)
    else:
        sc = sample_scenario(rng, cfg, obstacles)
        go_home(c, cfg)
    if not _place_food(c, sc["food"]):
        raise TimeoutError("food did not move")
    turn_to(c, sc["yaw_deg"])
    settle(c)
    return sc


def run_episode(c, cfg, policy, obstacles, rng, recorder=None, local=False):
    """One episode: reset, then policy(ctx) -> setpoint per camera frame until success/timeout. Returns metrics dict."""
    from eval.metrics import EpisodeMetrics

    e = cfg["eval"]
    sc = reset_episode(c, cfg, obstacles, rng, local)
    if hasattr(policy, "reset"):
        policy.reset()  # stateful policies (encoder, reservoir) restart with the episode
    m, last, i = EpisodeMetrics(obstacles, e["success_radius_m"], e["timeout_s"]), -1, 0
    while True:
        h, rgb = c.next_frame(after_id=last)
        last = h["frame_id"]
        ctx = {"header": h, "rgb": rgb, "truth": h["truth"], "food": h["food"]}
        done = m.update(h["t"], h["truth"], h["food"])
        sp = make_setpoint() if done else policy(ctx)
        c.send_setpoint(sp)
        if recorder:
            recorder.add(i, ctx, sp)
        i += 1
        if done:
            break
    return {**m.result(), "scenario": sc}


def run_mission(c, cfg, policy, obstacles, rng, recorder=None):
    """Ground-start mission (needs `FB_GROUND_START=1 sim/up.sh`): place the food, then `policy` (a MissionPolicy) takes off,
    searches, glides down and lands. Success = on the ground within mission.touchdown_tol_m of the food. Ground truth scores it."""
    from eval.metrics import EpisodeMetrics, touchdown

    e, mc = cfg["eval"], cfg["mission"]
    sc = sample_scenario(rng, cfg, obstacles)  # the vehicle spawns at eval.home
    if not _place_food(c, sc["food"]):
        raise TimeoutError("food did not move")
    policy.reset()
    m, last, i, landed = EpisodeMetrics(obstacles, 0.0, e["timeout_s"] + mc["takeoff_timeout_s"]), -1, 0, False
    while True:
        h, rgb = c.next_frame(after_id=last)
        last = h["frame_id"]
        if h["truth"] is None:
            continue
        ctx = {"header": h, "rgb": rgb, "truth": h["truth"], "food": h["food"]}
        timeout = m.update(h["t"], h["truth"], h["food"])
        sp = policy(ctx)
        c.send_setpoint(sp)
        if recorder:
            recorder.add(i, ctx, sp)
        i += 1
        landed = policy.phase == "LAND" and h["truth"][2] < mc["touchdown_alt_m"] and h["t"] - policy.marks["land"] > 1.0
        if landed or timeout or policy.phase == "FAILED":
            break
    td = touchdown(h["truth"], h["food"], landed, mc["touchdown_tol_m"])
    fly, land = policy.marks.get("fly"), policy.marks.get("land")
    return {**m.result(), **td, "success": td["mission_success"], "phase": policy.phase,
            "time_to_food_s": land - fly if land and fly else None, "scenario": sc}
