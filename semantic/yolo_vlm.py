"""E3 alternative to HostedVLM: a small local YOLO detector for "food", trained on auto-labeled sim frames
(semantic/yolo_data.py). Same VLMClient interface as CvVLM/HostedVLM (PLAN 9.4) -- fully local, no network,
Jetson-appropriate. Unlike CvVLM's fixed color threshold, this generalizes to a real trained appearance."""
import math

from semantic.cv_vlm import FOOD_RADIUS_M

DEFAULT_WEIGHTS = "semantic/yolo_weights/food.pt"


class YoloVLM:
    def __init__(self, cfg, weights=DEFAULT_WEIGHTS, conf=0.4):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.fov, self.cap, self.alt = cfg["sim_link"]["camera_fov_deg"], cfg["mock_vlm"]["approach_speed_cap"], cfg["mock_vlm"]["altitude_m"]
        self.inspect_range = cfg["mock_vlm"]["inspect_range_m"]

    def decide(self, frame, neural_activity, mission, last_goal):
        r = self.model.predict(frame[..., ::-1], conf=self.conf, verbose=False)[0]  # frame is RGB; ultralytics expects BGR for raw arrays
        seen, bearing, range_m = False, 0.0, math.inf
        if len(r.boxes):
            box = max(r.boxes, key=lambda b: float(b.conf[0]))
            x0, y0, x1, y1 = box.xyxy[0].tolist()
            h, w = frame.shape[:2]
            f_px = (w / 2) / math.tan(math.radians(self.fov / 2))
            bearing = math.degrees(math.atan(((x0 + x1) / 2 - (w - 1) / 2) / f_px))
            radius_px = math.sqrt((x1 - x0) * (y1 - y0) / math.pi)
            range_m = f_px * FOOD_RADIUS_M / max(radius_px, 1.0)
            seen = True
        mode = "SEARCH" if not seen else "INSPECT" if range_m <= self.inspect_range else "APPROACH"
        return {"t": neural_activity["t"], "mode": mode,
                "target": {"label": "food", "bearing_deg": bearing, "seen": seen},
                "desired_heading_deg": bearing, "desired_altitude_m": self.alt, "speed_cap": self.cap,
                "rationale": f"yolo: {mode.lower()}" + (f", food {range_m:.1f} m at {bearing:+.0f} deg" if seen else "")}
