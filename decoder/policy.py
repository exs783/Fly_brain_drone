"""D4 policies for the episode runner: policy(ctx) -> setpoint, ctx = {"header","rgb","truth","food"}.

TeacherDrive   ground-truth PID -> arbiter (the reference the decoder must match; privileged).
DecoderPolicy  camera -> flyvis encoder -> ReflexDecoder -> arbiter. No ground truth in the control path. The arbiter
               mode comes from the decoder's own smoothed `confidence` (APPROACH when it sees the food, else SEARCH,
               which scans) so no VLM is needed. The teacher's reflex is computed in parallel and only LOGGED,
               for closed-loop tracking metrics.
"""
import math
from pathlib import Path

import numpy as np

from control.arbiter import Arbiter
from decoder.pid_reference import PursuitPID
from sim.client import make_setpoint
from sim.scenarios import bearing_deg, food_mask, wrap180


def approach_goal(cfg, t, mode, err_deg, seen):
    return {"t": t, "mode": mode, "target": {"label": "food", "bearing_deg": err_deg, "seen": bool(seen)},
            "desired_heading_deg": err_deg, "desired_altitude_m": 2.0, "speed_cap": cfg["mock_vlm"]["approach_speed_cap"],
            "rationale": mode.lower()}


def ground_truth(cfg, ctx):
    """(bearing error deg, range m, food visible in the image) from sim ground truth: teacher/logging only.
    On hardware the ctx has no truth/food: returns (0.0, nan, visible) so callers skip the shadow teacher."""
    if "truth" not in ctx:
        return 0.0, math.nan, bool(food_mask(ctx["rgb"]).mean() > cfg["decoder"]["collect"]["visible_area"])
    err = wrap180(bearing_deg(ctx["truth"][:2], ctx["food"]) - ctx["header"]["yaw_deg"])
    visible = bool(food_mask(ctx["rgb"]).mean() > cfg["decoder"]["collect"]["visible_area"])
    return err, math.dist(ctx["truth"][:2], ctx["food"]), visible


class TeacherDrive:
    def __init__(self, cfg):
        self.cfg, self.pid, self.arb = cfg, PursuitPID(cfg), Arbiter(cfg)

    def reset(self):
        self.pid.reset()

    def __call__(self, ctx):
        h, (err, rng, visible) = ctx["header"], ground_truth(self.cfg, ctx)
        reflex = self.pid.step(h["t"], err, rng, visible)
        return self.arb.step(reflex, approach_goal(self.cfg, h["t"], "APPROACH", err, visible), h["t"], altitude_m=h["pos"][2])


class DecoderPolicy:
    CONF_EMA = 0.3  # smoothing of the decoder's confidence for the mode switch
    APPROACH_AT = 0.5

    def __init__(self, cfg, weights=None, encoder=None):
        from brain.flyvis_encoder import FlyvisEncoder
        from decoder.decoder import ReflexDecoder

        self.cfg = cfg
        self.dec = ReflexDecoder(weights or cfg["decoder"]["weights"])
        self.enc = encoder or FlyvisEncoder(fov_deg=cfg["sim_link"]["camera_fov_deg"], grid=self.dec.grid, cell_types=self.dec.cell_types)
        self.arb, self.teacher = Arbiter(cfg), PursuitPID(cfg)
        self.warm, self.rows, self.ep = cfg["decoder"]["collect"]["warmup_frames"], [], -1

    def reset(self):
        self.enc.reset()
        self.dec.reset()
        self.teacher.reset()
        self.ep, self.n, self.conf = self.ep + 1, 0, 0.0

    def _goal(self, ctx, reflex, err, visible):
        """(goal, reflex for the arbiter). D4: no semantic layer; mode from the decoder's own smoothed confidence."""
        h = ctx["header"]
        self.conf += self.CONF_EMA * (reflex["confidence"] - self.conf)
        mode = "APPROACH" if self.conf >= self.APPROACH_AT else "SEARCH"
        return approach_goal(self.cfg, h["t"], mode, err, visible), {**reflex, "confidence": self.conf}

    def __call__(self, ctx):
        h = ctx["header"]
        na = self.enc.encode(ctx["rgb"], h["t"], h["frame_id"])
        reflex = self.dec.step(na)
        err, rng, visible = ground_truth(self.cfg, ctx)  # shadow teacher: logged, never used to steer
        ref = self.teacher.step(h["t"], err, rng, visible) if not math.isnan(rng) else {"steer": math.nan, "speed": math.nan}
        goal, arb_reflex = self._goal(ctx, reflex, err, visible)
        self.last = {"na": na, "res": self.dec.res.x.copy() if self.dec.res else None, "reflex": arb_reflex,  # for brain_view only
                     "mode": goal["mode"] if goal else self.cfg["arbiter"]["stale_mode"]}
        self.rows.append((self.ep, self.n, h["t"], reflex["steer"], reflex["speed"], reflex["confidence"], ref["steer"], ref["speed"],
                          visible, err, rng, bool(goal and goal["mode"] == "APPROACH")))
        self.n += 1
        if self.n <= self.warm:  # encoder start-up transient: hold still
            return make_setpoint()
        return self.arb.step(arb_reflex, goal, h["t"], altitude_m=h["pos"][2])

    # ---- logging / report
    def save_log(self, path):
        cols = ("ep", "n", "t", "dec_steer", "dec_speed", "dec_conf", "ref_steer", "ref_speed", "visible", "err_deg", "range_m", "approach")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{c: np.array([r[i] for r in self.rows]) for i, c in enumerate(cols)})

    def tracking_report(self):
        """Closed-loop decoder-vs-teacher agreement on frames past warm-up where the food is visible."""
        if not self.rows:
            return {}
        a = {c: np.array([r[i] for r in self.rows]) for i, c in enumerate(
            ("ep", "n", "t", "ds", "dv", "dc", "rs", "rv", "vis", "err", "rng", "app"))}
        m = (a["n"] >= self.warm) & a["vis"].astype(bool)
        r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
        big = m & (np.abs(a["rs"]) > 0.2)
        return {"frames": int(m.sum()), "steer_r2": r2(a["rs"][m], a["ds"][m]), "steer_rmse": float(np.sqrt(((a["rs"][m] - a["ds"][m]) ** 2).mean())),
                "steer_sign_agree": float((np.sign(a["ds"][big]) == np.sign(a["rs"][big])).mean()) if big.any() else float("nan"),
                "speed_r2": r2(a["rv"][m], a["dv"][m]),
                "visible_acc": float(((a["dc"][a["n"] >= self.warm] > 0.5) == a["vis"][a["n"] >= self.warm].astype(bool)).mean())}


class StackPolicy(DecoderPolicy):
    """E5: decoder reflex (fast, brain) + a semantic goal from `vlm` (slow, ~1 Hz, off the hot loop) -> arbiter.
    vlm=None is the "no VLM" ablation: no goal, so the arbiter runs its stale-goal fallback (SEARCH: slow, scans when unsure)."""

    def __init__(self, cfg, vlm=None, weights=None, encoder=None):
        from semantic.scheduler import AsyncGoalProvider

        super().__init__(cfg, weights, encoder)
        self.provider = None if vlm is None else AsyncGoalProvider(vlm, hz=cfg["rates"]["vlm_hz"], stale_after_s=cfg["arbiter"]["goal_timeout_s"])

    def reset(self):
        super().reset()
        if self.provider:
            self.provider.reset()

    def _goal(self, ctx, reflex, err, visible):
        if self.provider is None:
            return None, reflex
        t = ctx["header"]["t"]
        self.provider.update(t, ctx["rgb"], {"reflex": reflex})
        return self.provider.goal(t), reflex
