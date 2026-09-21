"""Fuse fast reflex + cached slow goal -> setpoint (PLAN §3.1, brain-leads variant).

The brain's reflex drives the motion. The VLM goal is advisory: `mode` gates it
(HOLD/ABORT stop, SEARCH/INSPECT slow it) and `speed_cap` limits it. An active
obstacle veto in the reflex beats any goal. A stale/missing/invalid goal falls
back to cfg stale_mode; an invalid or non-finite reflex yields a zero setpoint,
so the 20 Hz OFFBOARD stream never stalls or crashes.
"""
import math

from jsonschema import ValidationError

from config import validate


def _zero(t):
    return {"t": t, "type": "velocity", "vx": 0.0, "vy": 0.0, "vz": 0.0,
            "yaw_rate_dps": 0.0, "frame": "body"}


class Arbiter:
    def __init__(self, cfg):
        self.c = cfg["arbiter"]

    def step(self, reflex, goal, t, altitude_m=None):
        """One fixed-rate tick. Always returns a valid `setpoint`."""
        c = self.c
        try:
            validate("reflex", reflex)
        except ValidationError:
            return _zero(t)
        try:
            validate("goal", goal)
            fresh = t - goal["t"] <= c["goal_timeout_s"]
        except (ValidationError, TypeError):
            fresh = False

        mode = goal["mode"] if fresh else c["stale_mode"]
        cap = goal["speed_cap"] if fresh else 1.0
        cap = min(cap, {"SEARCH": c["search_speed_cap"], "INSPECT": c["inspect_speed_cap"],
                        "HOLD": 0.0, "ABORT": 0.0}.get(mode, 1.0))

        vx, vy = reflex["speed"] * cap * c["max_speed"], 0.0
        vz = reflex["climb"] * c["max_climb"]
        yaw = reflex["steer"] * c["max_yaw_rate_dps"]
        unseen = fresh and not goal["target"]["seen"]  # the VLM says there is no target in view
        if mode == "SEARCH" and (reflex["confidence"] < c["min_confidence"] or unseen):
            yaw = c["scan_yaw_rate_dps"]  # nobody sees the target: scan
        if mode in ("HOLD", "ABORT"):
            vx = vz = yaw = 0.0

        av = reflex["avoid"]
        norm = math.sqrt(sum(a * a for a in av["vector"]))
        if av["active"] and norm > 0 and mode not in ("HOLD", "ABORT"):
            vx, vy, vz = (a / norm * c["avoid_speed"] for a in av["vector"])
            yaw = 0.0

        if altitude_m is not None:
            if altitude_m >= c["max_altitude_m"]:
                vz = min(vz, 0.0)
            if altitude_m <= c["min_altitude_m"]:
                vz = max(vz, 0.0)

        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed > c["max_speed"]:
            vx, vy, vz = (v * c["max_speed"] / speed for v in (vx, vy, vz))

        sp = {"t": t, "type": "velocity", "vx": vx, "vy": vy, "vz": vz,
              "yaw_rate_dps": yaw, "frame": "body"}
        if not all(math.isfinite(v) for v in (vx, vy, vz, yaw)):
            return _zero(t)
        return validate("setpoint", sp)
