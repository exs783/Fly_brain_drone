"""Deterministic VLMClient (PLAN §9.4) for CI: goals come from ground truth, no model."""


class MockVLM:
    def __init__(self, truth, cfg):
        """truth() -> {"seen": bool, "bearing_deg": float, "range_m": float}"""
        self.truth = truth
        self.c = cfg["mock_vlm"]

    def decide(self, frame, neural_activity, mission, last_goal):
        g = self.truth()
        if not g["seen"]:
            mode, bearing = "SEARCH", 0.0
        else:
            mode = "INSPECT" if g["range_m"] <= self.c["inspect_range_m"] else "APPROACH"
            bearing = g["bearing_deg"]
        return {
            "t": neural_activity["t"], "mode": mode,
            "target": {"label": "food", "bearing_deg": bearing, "seen": g["seen"]},
            "desired_heading_deg": bearing,
            "desired_altitude_m": self.c["altitude_m"],
            "speed_cap": self.c["approach_speed_cap"],
            "rationale": "mock: " + mode.lower(),
        }
