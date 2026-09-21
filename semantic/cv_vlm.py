"""Camera-only semantic layer without a model: find the yellow food blob in the image.
`blob_state` gives seen / bearing / range from pixels alone (pinhole camera, known food size), used by the B5 baseline
policy. `CvVLM` wraps it as a VLMClient (PLAN section 9.4): the stand-in for a real VLM in sim runs."""
import math

import numpy as np

FOOD_RADIUS_M = 0.4  # sim/worlds/food.sdf


def food_mask(rgb):
    """Pixels of the emissive yellow food (255,217,0)."""
    return (rgb[..., 0] > 200) & (rgb[..., 1] > 170) & (rgb[..., 2] < 90)


def blob_state(rgb, fov_deg, min_frac=0.0005):
    """{"seen", "bearing_deg" (+ = right of the optical axis), "range_m" (from apparent size), "area_frac"}. No ground truth."""
    m = food_mask(rgb)
    frac = float(m.mean())
    if frac < min_frac:
        return {"seen": False, "bearing_deg": 0.0, "range_m": math.inf, "area_frac": frac}
    h, w = m.shape
    xs = np.flatnonzero(m.any(0))
    cx = (xs.min() + xs.max()) / 2  # bbox centre: robust to an occluded edge
    f_px = (w / 2) / math.tan(math.radians(fov_deg / 2))
    bearing = math.degrees(math.atan((cx - (w - 1) / 2) / f_px))
    radius_px = math.sqrt(m.sum() / math.pi)
    return {"seen": True, "bearing_deg": bearing, "range_m": f_px * FOOD_RADIUS_M / max(radius_px, 1.0), "area_frac": frac}


class CvVLM:
    """VLMClient: decide(frame, neural_activity, mission, last_goal) -> goal (PLAN section 9.3), from pixels only."""

    def __init__(self, cfg):
        self.fov, self.cap, self.alt = cfg["sim_link"]["camera_fov_deg"], cfg["mock_vlm"]["approach_speed_cap"], cfg["mock_vlm"]["altitude_m"]
        self.inspect_range = cfg["mock_vlm"]["inspect_range_m"]

    def decide(self, frame, neural_activity, mission, last_goal):
        b = blob_state(frame, self.fov)
        mode = "SEARCH" if not b["seen"] else "INSPECT" if b["range_m"] <= self.inspect_range else "APPROACH"
        return {"t": neural_activity["t"], "mode": mode,
                "target": {"label": "food", "bearing_deg": b["bearing_deg"], "seen": b["seen"]},
                "desired_heading_deg": b["bearing_deg"], "desired_altitude_m": self.alt, "speed_cap": self.cap,
                "rationale": f"cv: {mode.lower()}" + (f", food {b['range_m']:.1f} m at {b['bearing_deg']:+.0f} deg" if b["seen"] else "")}
