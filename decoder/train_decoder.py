"""D3: distil the PID teacher (D1) into a linear readout over the reservoir (D2).

collect  fly the teacher through randomized episodes (needs the sim up), logging (neural_activity, teacher reflex).
         The steer SENT to the drone gets OU noise so it sees off-centre views; the LABELS stay the clean teacher output.
fit      ridge readout; held-out-episode CV report (reservoir features vs raw activity); save weights refit on all data.

  .venv312/bin/python -m decoder.train_decoder collect --n 30 --seed 100
  .venv312/bin/python -m decoder.train_decoder fit

What the decoder can learn: steer/speed only where the food is visible in the image (elsewhere the teacher's
turn-toward-the-food comes from ground truth the eye can't see), so those two targets train on visible frames only.
`confidence` (food visible) trains on all frames. climb = 0 and avoid = inactive are constants, not learned.
"""
import argparse
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from config import load
from decoder.decoder import TARGETS
from decoder.pid_reference import PursuitPID
from decoder.reservoir import Reservoir

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


# ---------------------------------------------------------------- collect (needs the sim)
class TeacherPolicy:
    """policy(ctx) -> setpoint: encoder -> [teacher reflex + noise] -> arbiter; logs one row per frame.
    DAgger: with a `driver` (a DecoderPolicy) each episode is driven by the decoder with probability 1 - beta, by the
    noisy teacher otherwise; the LABELS are always the teacher's reflex, so the decoder gets supervision on the states
    its own mistakes lead to (search phase, off-centre views)."""

    def __init__(self, cfg, encoder, seed=0, driver=None, beta=1.0):
        from control.arbiter import Arbiter

        self.driver, self.beta = driver, beta

        self.cfg, self.enc, self.pid, self.arb = cfg, encoder, PursuitPID(cfg), Arbiter(cfg)
        self.col, self.rng, self.rows, self.ep = cfg["decoder"]["collect"], np.random.default_rng(seed), [], -1

    def reset(self):
        self.enc.reset()
        self.pid.reset()
        self.ep, self.n, self.ou, self.last_t = self.ep + 1, 0, 0.0, None
        self.use_driver = self.driver is not None and self.rng.random() >= self.beta
        if self.driver is not None:
            self.driver.reset()

    def __call__(self, ctx):
        from decoder.policy import approach_goal
        from sim.scenarios import bearing_deg, food_mask, wrap180

        h, rgb = ctx["header"], ctx["rgb"]
        hexals = self.enc.retina(rgb)  # stored raw: activity for any readout grid is re-encoded offline
        err = wrap180(bearing_deg(ctx["truth"][:2], ctx["food"]) - h["yaw_deg"])
        rng_m = math.dist(ctx["truth"][:2], ctx["food"])
        visible = bool(food_mask(rgb).mean() > self.col["visible_area"])
        reflex = self.pid.step(h["t"], err, rng_m, visible)
        dt = 0.0 if self.last_t is None else h["t"] - self.last_t
        self.last_t = h["t"]
        tau, sigma = self.col["noise_tau_s"], self.col["noise_sigma"]
        self.ou += -self.ou / tau * dt + sigma * math.sqrt(2 * dt / tau) * self.rng.standard_normal()
        sent = {**reflex, "steer": max(-1.0, min(1.0, reflex["steer"] + self.ou))}
        goal = approach_goal(self.cfg, h["t"], "APPROACH", err, visible)
        sp = self.driver(ctx) if self.use_driver else self.arb.step(sent, goal, h["t"], altitude_m=h["pos"][2])
        # efference copy: the yaw actually commanded this frame (whichever policy drove), for the NEXT frame's optic-flow
        # self-motion cue. steer_sent stays the noisy teacher label target; applied_steer is what really moved the drone.
        applied_steer = self.driver.rows[-1][3] if self.use_driver else sent["steer"]
        self.rows.append((self.ep, self.n, h["t"], hexals.flatten().cpu().numpy(), reflex["steer"], reflex["speed"], reflex["confidence"],
                          visible, err, rng_m, sent["steer"], self.use_driver, applied_steer))
        self.n += 1
        return sp

    def save(self, path):
        r = self.rows
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ep=np.array([x[0] for x in r]), n=np.array([x[1] for x in r]), t=np.array([x[2] for x in r]),
                            hexals=np.array([x[3] for x in r], dtype=np.float32), steer=np.array([x[4] for x in r]),
                            speed=np.array([x[5] for x in r]), conf=np.array([x[6] for x in r]),
                            visible=np.array([x[7] for x in r]), err_deg=np.array([x[8] for x in r]),
                            range_m=np.array([x[9] for x in r]), steer_sent=np.array([x[10] for x in r]),
                            decoder_driven=np.array([x[11] for x in r]), applied_steer=np.array([x[12] for x in r]))


def encode_dataset(d, grid, cell_types="output"):
    """Re-encode stored hexal input with a readout grid; the encoder restarts at every episode. Adds activity + cell_order."""
    import torch

    from brain.flyvis_encoder import FlyvisEncoder

    enc = FlyvisEncoder(grid=tuple(grid), cell_types=cell_types)
    X = torch.as_tensor(d["hexals"])
    act = np.zeros((len(X), len(enc.cell_order)), np.float32)
    for e in np.unique(d["ep"]):
        enc.reset()
        for i in np.flatnonzero(d["ep"] == e):
            act[i] = enc.encode_hexals(X[i].reshape(1, 1, 1, -1))["activity"]
    return {**d, "activity": act, "cell_order": np.array(enc.cell_order), "grid": np.array(grid),
            "cell_types": np.array(cell_types if isinstance(cell_types, str) else "custom")}


def collect(a):
    from brain.flyvis_encoder import FlyvisEncoder
    from decoder.policy import DecoderPolicy
    from sim.client import SimClient
    from sim.scenarios import load_obstacles, run_episode

    cfg = load()
    if a.timeout:
        cfg["eval"]["timeout_s"] = a.timeout
    obstacles = load_obstacles(cfg["eval"]["world"])
    if a.dagger:  # decoder drives (1 - beta) of the episodes; encoder shared with the retina capture
        driver = DecoderPolicy(cfg, a.dagger)
        policy = TeacherPolicy(cfg, driver.enc, seed=a.seed, driver=driver, beta=a.beta)
    else:
        policy = TeacherPolicy(cfg, FlyvisEncoder(fov_deg=cfg["sim_link"]["camera_fov_deg"]), seed=a.seed)
    c = SimClient()
    for i in range(a.n):
        try:
            r = run_episode(c, cfg, policy, obstacles, np.random.default_rng(a.seed + i), local=a.local)
        except TimeoutError as e:
            print(f"ep {i}: skipped ({e})", flush=True)
            continue
        policy.save(a.data)  # after every episode: a long run survives a crash
        who = "decoder" if policy.use_driver else "teacher"
        print(f"ep {i}: {'OK  ' if r['success'] else 'FAIL'} {r['duration_s']:.1f}s [{who}] frames so far {len(policy.rows)}", flush=True)
    if not policy.rows:
        raise SystemExit("no episode was recorded")  # lets sim.chunked restart the sim and retry


# ---------------------------------------------------------------- fit (offline)
def _features(U, ep, res):
    """[u, reservoir state] per row; the reservoir restarts at every episode. res=None -> u only."""
    if res is None:
        return U
    X = np.zeros((len(U), res.n))
    for e in np.unique(ep):
        m = ep == e
        X[m] = res.run(U[m])
    return np.hstack([U, X])


def _r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def _cv_pred(F, y, groups, alpha, k=5, w=None):
    """Held-out-episode predictions (GroupKFold) for one ridge alpha (optional sample weights)."""
    P = np.zeros_like(y)
    for tr, te in GroupKFold(min(k, len(np.unique(groups)))).split(F, y, groups):
        P[te] = Ridge(alpha=alpha).fit(F[tr], y[tr], sample_weight=None if w is None else w[tr]).predict(F[te])
    return P


def load_datasets(paths):
    """Concatenate collect() outputs (episode ids made unique). Files from before DAgger get decoder_driven = False."""
    parts, off = [], 0
    for p in paths:
        z = dict(np.load(p, allow_pickle=False))
        z.setdefault("decoder_driven", np.zeros(len(z["ep"]), bool))
        z["ep"] = z["ep"] + off
        off = int(z["ep"].max()) + 1
        parts.append(z)
    keys = set.intersection(*(set(z) for z in parts))
    return {k: np.concatenate([z[k] for z in parts]) for k in keys}


def _prev_applied_steer(d):
    """Efference copy: the yaw actually commanded on the PREVIOUS frame (corollary discharge), zeroed at each episode's
    first frame. flyvis output cells are motion-driven, so without this the decoder can't tell target motion in the
    image from motion its own last command caused (worse right after a big turn, or during a pursuit)."""
    x = d["applied_steer"]
    prev = np.zeros_like(x)
    prev[1:] = x[:-1]
    prev[np.flatnonzero(np.diff(d["ep"], prepend=d["ep"][0] - 1) != 0)] = 0.0
    return prev


def fit(d, cfg, use_reservoir=True, steer_target="pd", use_efference=False):
    """d: dict of arrays (see TeacherPolicy.save + encode_dataset). Returns (weights, report).
    Report = pooled held-out-EPISODE predictions (5-fold grouped CV) at the best ridge alpha per target; weights = refit on
    all rows. Inputs: per-feature mean removed, ONE global scale (per-feature standardisation amplified the near-silent
    cells' noise: held-out |z| up to 70). The scale/mean are fit on all frames (unsupervised)."""
    ep, warm = d["ep"], cfg["decoder"]["collect"]["warmup_frames"]
    ok = d["n"] >= warm  # drop the encoder's start-up transient
    U = d["activity"].astype(np.float64)
    mean = U.mean(0)
    std = np.full(U.shape[1], np.sqrt(((U - mean) ** 2).mean()))
    U = (U - mean) / std
    if use_efference:
        if "applied_steer" not in d:
            raise SystemExit("--efference needs data collected after the applied_steer column was added; recollect")
        U = np.hstack([U, _prev_applied_steer(d)[:, None]])  # already in [-1, 1], no need to standardise
    res = None
    if use_reservoir:
        res = Reservoir(U.shape[1], **cfg["decoder"]["reservoir"])
        res.w_in, res.w = res.w_in.astype(np.float32).astype(np.float64), res.w.astype(np.float32).astype(np.float64)  # as saved
    F = _features(U, ep, res)
    steer = d["steer"] if steer_target == "pd" else np.clip(cfg["decoder"]["pid"]["kp"] * d["err_deg"], -1, 1)  # "p": drop the noisy D term
    Y = np.stack([steer, d["speed"], d["conf"]], 1)
    rows = [ok & d["visible"], ok & d["visible"], ok]  # per target: steer/speed only where the food is visible
    coef, intercept, alphas, report = [], [], [], {}
    for k, name in enumerate(TARGETS):
        m = rows[k]
        y = Y[m, k]
        w = None
        if name == "confidence":  # class-balanced: 80% of frames are food-visible, a plain fit just predicts "visible"
            pos = y > 0.5
            w = np.where(pos, 0.5 / pos.mean(), 0.5 / (1 - pos.mean()))
        cvs = {al: _cv_pred(F[m], y, ep[m], al, w=w) for al in ALPHAS}
        best = max(ALPHAS, key=lambda al: _r2(y, cvs[al]) if w is None else -float(np.average((y - cvs[al]) ** 2, weights=w)))
        p = cvs[best]
        model = Ridge(alpha=best).fit(F[m], y, sample_weight=w)
        coef.append(model.coef_), intercept.append(model.intercept_), alphas.append(best)
        big = np.abs(y) > 0.2  # sign agreement where the teacher actually steers
        report[name] = ({"r2": _r2(y, p), "rmse": float(np.sqrt(((y - p) ** 2).mean())), "alpha": best, "n": int(m.sum()),
                         "sign_acc": float((np.sign(p[big]) == np.sign(y[big])).mean()) if name == "steer" else None}
                        if name != "confidence" else
                        {"acc": float(((np.clip(p, 0, 1) > 0.5) == (y > 0.5)).mean()), "baseline": float(max(y.mean(), 1 - y.mean())),
                         "bal_acc": float(0.5 * ((p[y > 0.5] > 0.5).mean() + (p[y <= 0.5] <= 0.5).mean())),
                         "alpha": best, "n": int(m.sum())})
    w = {"mean": mean, "std": std, "coef": np.array(coef), "intercept": np.array(intercept), "use_reservoir": np.array(use_reservoir),
         "use_efference": np.array(use_efference), "cell_order": d["cell_order"], "alphas": np.array(alphas)}
    if res is not None:
        w.update(w_in=res.w_in.astype(np.float32), w=res.w.astype(np.float32), leak=np.array(res.leak))
    for k in ("grid", "cell_types"):  # so policies can rebuild the matching encoder
        if k in d:
            w[k] = d[k]
    return w, report


def fit_cli(a):
    cfg = load()
    d = load_datasets(a.data)
    key = hashlib.md5(repr([(p, os.path.getsize(p), int(os.path.getmtime(p))) for p in a.data] + [list(a.grid), a.cell_types]).encode()).hexdigest()[:12]
    cache = Path(f"decoder/data/act_cache_{key}.npz")  # re-encoding ~15k frames takes minutes: reuse across fits
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        d = {**d, "activity": z["activity"], "cell_order": z["cell_order"], "grid": np.array(a.grid), "cell_types": np.array(a.cell_types)}
    else:
        d = encode_dataset(d, a.grid, a.cell_types)
        np.savez_compressed(cache, activity=d["activity"], cell_order=d["cell_order"])
    print(f"{len(d['ep'])} frames, {len(np.unique(d['ep']))} episodes, food visible in {d['visible'].mean():.0%}")
    out = None
    for use_res in (False, True):
        w, rep = fit(d, cfg, use_res, a.steer_target, a.efference)
        tag = ("reservoir + raw" if use_res else "raw activity only") + (" + efference" if a.efference else "")
        s, v, c = rep["steer"], rep["speed"], rep["confidence"]
        print(f"[{tag}] held-out-episode CV: steer R2 {s['r2']:.2f} (rmse {s['rmse']:.2f}, sign agrees {s['sign_acc']:.0%} when |teacher|>0.2, n={s['n']}) | "
              f"speed R2 {v['r2']:.2f} (rmse {v['rmse']:.2f}) | visible? acc {c['acc']:.2f} (baseline {c['baseline']:.2f})")
        if use_res == (a.save == "reservoir"):
            out = w
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"saved {a.out} ({a.save} variant, refit on all episodes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, default=30)
    c.add_argument("--seed", type=int, default=100)
    c.add_argument("--data", default="decoder/data/teacher.npz")
    c.add_argument("--dagger", default=None, help="weights of the decoder that drives (DAgger)")
    c.add_argument("--beta", type=float, default=0.3, help="DAgger: probability an episode is teacher-driven")
    c.add_argument("--local", action="store_true", help="place the food around the drone instead of flying home first")
    c.add_argument("--timeout", type=float, default=None, help="episode timeout in sim seconds (default eval.timeout_s)")
    f = sub.add_parser("fit")
    f.add_argument("--data", nargs="+", default=["decoder/data/teacher.npz"])
    f.add_argument("--steer-target", choices=("pd", "p"), default="pd")
    f.add_argument("--efference", action="store_true", help="add the previous commanded yaw as a decoder input (corollary discharge)")
    f.add_argument("--cell-types", default="output", choices=("output", "all"))
    f.add_argument("--save", default="reservoir", choices=("reservoir", "raw"), help="which variant to write to --out")
    f.add_argument("--out", default="decoder/weights/reflex_decoder.npz")
    f.add_argument("--grid", type=int, nargs=2, default=[3, 3], help="readout pooling rows cols")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else fit_cli(a)
