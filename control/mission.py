"""Mission wrapper: take off, search/approach with the wrapped policy, glide down onto the target, land.

Phases: TAKEOFF -> FLY -> LAND (terminal), or FAILED (takeoff never reached height; nothing else is commanded).
The wrapped policy runs every frame in every phase (encoder warm-up, brain view); the mission only decides whether
its setpoint is used and overrides two things in FLY:
  vz  glide slope: desired height = target height + slope * horizontal distance, so the food stays inside the forward
      camera's narrow vertical FOV all the way down (level at 2 m the target leaves the frame 3-5 m out).
  vx  zero once over the target (within land_radius_m): stop pushing forward, just come down.
  The food clips out of the camera's bottom edge (1.3-3 m out, depending on height), so from there the distance is dead-reckoned (creep straight
  ahead at creep_mps, yaw held) until the vehicle's own position estimate says land_radius_m is reached.
LAND is commanded once, at land_radius_m and <= land_max_alt_m, or when the target slides out of view while close
(under the camera). PX4 then descends vertically from ~1 m, so the touchdown error is the hand-off error.

Target distance is camera-only: pinhole range from the blob's width less a fixed pad (the food is a known-size sphere; the
rendered blob is a few px wider than the pinhole says; median of the last few frames), then horizontal = sqrt(slant^2 - height_above_target^2)
using the vehicle's own height. range_k and blob_pad_px are fitted on sim frames vs ground truth (calibrate per camera/target). ponytail: colour blob, not the YOLO box, so it is independent of the wrapped policy's
detector; swap in the detector's box if the target stops being a yellow sphere.
`link` needs takeoff() and land() (sim/client.py SimClient in the sim; a bridge adapter on hardware).
"""
import math
from collections import deque

import numpy as np

from semantic.cv_vlm import FOOD_RADIUS_M, food_mask
from sim.client import make_setpoint
from sim.scenarios import clip, wrap180

MIN_BLOB_FRAC = 0.0005  # same "visible" floor as semantic.cv_vlm.blob_state


class MissionPolicy:
    def __init__(self, cfg, inner, link):
        self.c, self.inner, self.link = cfg["mission"], inner, link
        self.k, self.fov, self.cruise_alt = self.c["range_k"], cfg["sim_link"]["camera_fov_deg"], cfg["bridge"]["takeoff_alt_m"]
        self.reset()

    def reset(self):
        self.inner.reset()
        self._bottom_clipped = False
        self.phase, self.marks, self.trace = "TAKEOFF", {}, []  # trace: per-frame estimator state, for calibrating range_k / height
        self._took = False
        self._d, self._lost_t, self._anchor = math.inf, None, None  # last horizontal distance to the target, when we lost it, (position, distance) of the last good range
        self._recent, self._heading, self._seen = deque(maxlen=self.c["range_smooth_n"]), None, None  # raw ranges for the median, heading (deg) at the target's last bearing, last blob

    def __getattr__(self, name):  # dec / save_log / tracking_report of the wrapped policy (brain view, run_episodes)
        if name in ("inner", "c"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def last(self):
        """The wrapped policy's brain-view record, with the mode replaced by the mission phase once we are not flying."""
        last = self.inner.last
        return last if self.phase == "FLY" else {**last, "mode": self.phase}

    def _blob(self, rgb):
        """(width_px, centre row, centre column) of the food blob, or None if it is not in view or is clipped by the frame edge (bottom clip sets _bottom_clipped)."""
        m, self._bottom_clipped = food_mask(rgb), False
        if m.mean() < MIN_BLOB_FRAC:
            return None
        xs, ys = np.flatnonzero(m.any(0)), np.flatnonzero(m.any(1))
        if ys.max() == m.shape[0] - 1:  # cut off at the bottom: a sphere's top cap is narrower than its equator, so no range; and it is close/below us
            self._bottom_clipped = True
            return None
        if xs.min() == 0 or xs.max() == m.shape[1] - 1:  # cut off at the side: width says nothing about range
            return None
        return float(xs.max() - xs.min() + 1), float((ys.min() + ys.max()) / 2), float((xs.min() + xs.max()) / 2)

    def _distance(self, rgb, alt):
        """Horizontal distance (m) to the food from pixels + own height, or None if it is not in view."""
        self._seen = blob = self._blob(rgb)
        if blob is None:
            return None
        f_px = (rgb.shape[1] / 2) / math.tan(math.radians(self.fov / 2))
        slant = self.k * 2 * f_px * FOOD_RADIUS_M / max(blob[0] - self.c["blob_pad_px"], 1.0)
        return math.sqrt(max(slant ** 2 - max(alt - FOOD_RADIUS_M, 0.0) ** 2, 0.0))

    def __call__(self, ctx):
        h, c = ctx["header"], self.c
        sp = self.inner(ctx)
        t, alt = h["t"], h["pos"][2]
        if self.phase == "TAKEOFF":
            if not self._took:
                self.link.takeoff()
                self._took, self.marks["takeoff"] = True, t
            if alt >= self.cruise_alt - 0.3:
                self.phase, self.marks["fly"] = "FLY", t
            elif t - self.marks["takeoff"] > c["takeoff_timeout_s"]:
                self.phase = "FAILED"
            return make_setpoint()
        if self.phase != "FLY":
            return make_setpoint()

        raw = self._distance(ctx["rgb"], alt)
        if raw is not None:
            self._recent.append(raw)
            d = float(np.median(self._recent))
            f_px = (ctx["rgb"].shape[1] / 2) / math.tan(math.radians(self.fov / 2))
            self._heading = h["yaw_deg"] + math.degrees(math.atan((self._seen[2] - (ctx["rgb"].shape[1] - 1) / 2) / f_px))
        else:
            d = None
            if self._lost_t is not None and t - self._lost_t > 0.5:
                self._recent.clear()  # stale ranges must not mix into a re-acquisition
        blind = d is None and (self._d < 2.0 or self._bottom_clipped)  # close, but too close to range: creep straight on, dead-reckoning the distance from the position estimate
        if blind and self._anchor:  # distance left = last good range minus how far the vehicle has actually moved since (not the commanded speed: it creeps at ~2/3 of it)
            self._d = max(self._anchor[1] - math.dist(h["pos"][:2], self._anchor[0]), 0.0)
        if d is not None:
            self._d, self._lost_t, self._anchor = d, None, (tuple(h["pos"][:2]), d)
        elif self._lost_t is None:
            self._lost_t = t
        lost_close = self._lost_t is not None and t - self._lost_t > c["lost_land_s"] and self._d < 2.0
        if (self._d <= c["land_radius_m"] and alt <= c["land_max_alt_m"]) or lost_close:
            self.phase, self.marks["land"] = "LAND", t
            self.link.land()
            return make_setpoint()

        near = d is not None or blind or self._d < 2.0 or t - self._lost_t < c["lost_hold_s"]  # a target we can still place: glide toward it; else hold cruise height
        want = min(max(FOOD_RADIUS_M + c["glide_slope"] * self._d, c["min_alt_m"]), self.cruise_alt) if near else self.cruise_alt
        vz = min(max(c["descent_kp"] * (want - alt), -c["max_descent_mps"]), c["max_climb_mps"])
        over = self._d <= c["land_radius_m"]
        blob = self._seen
        self.trace.append({"t": t, "alt": alt, "d_est": None if d is None else round(d, 3), "d_held": round(self._d, 3), "want": round(want, 3), "vz": round(vz, 3),
                           "w_px": blob and blob[0], "cy": blob and blob[1],
                           "d_true": math.dist(ctx["truth"][:2], ctx["food"]) if "truth" in ctx else None})  # d_true: sim only, calibration
        if blind:  # keep pointing at where the target was last seen (yaw from the estimator), so displacement is progress toward it
            err = wrap180(self._heading - h["yaw_deg"]) if self._heading is not None else 0.0
            return make_setpoint(vx=c["creep_mps"], vz=vz, yaw_rate_dps=clip(c["blind_yaw_kp"] * err, c["blind_max_yaw_dps"]))
        return make_setpoint(vx=0.0 if over else sp["vx"], vy=sp["vy"], vz=vz, yaw_rate_dps=sp["yaw_rate_dps"])
