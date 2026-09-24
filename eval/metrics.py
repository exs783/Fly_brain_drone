"""B4 episode metrics: success (within R of food within T), time-to-food, path length, collisions.
Pure python, fed with ground-truth samples; no sim needed (tests/test_metrics.py)."""
import math

DRONE_RADIUS_M = 0.35
# ponytail: collision = geometric proxy (inside an obstacle footprint, below its top), not a Gazebo contact event.
# Upgrade path: a contact sensor on the airframe if the proxy proves too coarse.
COLLISION_TOP_MARGIN_M = 0.3
PATH_DEADBAND_M = 0.05  # simulated GPS noise is ~3 mm per sample; without a deadband a hovering drone racks up metres


class EpisodeMetrics:
    def __init__(self, obstacles, success_radius_m, timeout_s):
        """obstacles: [{"x","y","r","h"}] circular footprints (east, north, radius m) and top height h (m)."""
        self.obstacles, self.R, self.T = obstacles, success_radius_m, timeout_s
        self.t0 = self.anchor = None
        self.path_length_m = 0.0
        self.collisions = 0
        self.min_dist_m = math.inf
        self.final_dist_m = math.inf
        self.time_to_food_s = None
        self.duration_s = 0.0
        self._inside = set()

    def update(self, t, pos, food_xy):
        """Feed one ground-truth sample (t s, pos=(east, north, up) m, food=(east, north)). True when the episode is over."""
        if self.t0 is None:
            self.t0 = t
        if self.anchor is None:
            self.anchor = pos
        elif (step := math.dist(pos, self.anchor)) >= PATH_DEADBAND_M:
            self.path_length_m += step
            self.anchor = pos
        self.duration_s = t - self.t0
        d = math.dist(pos[:2], food_xy)
        self.min_dist_m, self.final_dist_m = min(self.min_dist_m, d), d
        now = {i for i, o in enumerate(self.obstacles)
               if math.dist(pos[:2], (o["x"], o["y"])) < o["r"] + DRONE_RADIUS_M and pos[2] < o["h"] + COLLISION_TOP_MARGIN_M}
        self.collisions += len(now - self._inside)  # count entries, not samples spent inside
        self._inside = now
        if d <= self.R:
            self.time_to_food_s = self.duration_s
            return True
        return self.duration_s >= self.T

    def result(self):
        return {"success": self.time_to_food_s is not None, "time_to_food_s": self.time_to_food_s,
                "path_length_m": self.path_length_m, "collisions": self.collisions,
                "min_dist_m": self.min_dist_m, "final_dist_m": self.final_dist_m, "duration_s": self.duration_s}


def touchdown(truth, food_xy, landed, tol_m):
    """Mission scoring from ground truth (eval only): landed and within tol_m (horizontal) of the food."""
    d = math.dist(truth[:2], food_xy)
    return {"landed": bool(landed), "touchdown_dist_m": d, "mission_success": bool(landed and d <= tol_m)}
