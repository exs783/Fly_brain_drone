"""Streaming reflex decoder: `neural_activity` -> `reflex` (PLAN §9.2) with the weights from decoder/train_decoder.py."""
import numpy as np

from config import validate
from decoder.reservoir import Reservoir

TARGETS = ("steer", "speed", "confidence")


class ReflexDecoder:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.cell_order = [str(c) for c in d["cell_order"]]
        self.mean, self.std, self.coef, self.intercept = d["mean"], d["std"], d["coef"], d["intercept"]
        self.use_reservoir = bool(d["use_reservoir"])
        self.use_efference = bool(d["use_efference"]) if "use_efference" in d else False  # corollary discharge input
        self.grid = tuple(int(v) for v in d["grid"]) if "grid" in d else (3, 3)  # readout the weights were trained on
        self.cell_types = str(d["cell_types"]) if "cell_types" in d else "output"
        self.res = Reservoir.from_matrices(d["w_in"], d["w"], d["leak"]) if self.use_reservoir else None
        self.reset()

    def reset(self):
        if self.res:
            self.res.reset()
        self.prev_steer = 0.0  # no previous command at the start of an episode

    def step(self, na):
        if na["cell_order"] != self.cell_order:
            raise ValueError("neural_activity cell_order differs from the one the decoder was trained on")
        u = (np.asarray(na["activity"], dtype=float) - self.mean) / self.std
        if self.use_efference:
            u = np.concatenate([u, [self.prev_steer]])
        phi = np.concatenate([u, self.res.step(u)]) if self.res else u
        steer, speed, conf = self.coef @ phi + self.intercept
        steer = float(np.clip(steer, -1, 1))
        # ponytail: feeds back the decoder's own steer, not the arbiter's post-override yaw (e.g. a SEARCH scan
        # overrides it downstream); good enough as an approximation, thread the real applied yaw through if it matters.
        self.prev_steer = steer
        return validate("reflex", {
            "t": na["t"], "steer": steer, "speed": float(np.clip(speed, 0, 1)), "climb": 0.0,
            "avoid": {"active": False, "vector": [0.0, 0.0, 0.0]}, "confidence": float(np.clip(conf, 0, 1))})
