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
import math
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
    """policy(ctx) -> setpoint: encoder -> [teacher reflex + noise] -> arbiter; logs one row per frame."""

    def __init__(self, cfg, encoder, seed=0):
        from control.arbiter import Arbiter

        self.cfg, self.enc, self.pid, self.arb = cfg, encoder, PursuitPID(cfg), Arbiter(cfg)
        self.col, self.rng, self.rows, self.ep = cfg["decoder"]["collect"], np.random.default_rng(seed), [], -1
        self.cap = cfg["mock_vlm"]["approach_speed_cap"]

    def reset(self):
        self.enc.reset()
        self.pid.reset()
        self.ep, self.n, self.ou, self.last_t = self.ep + 1, 0, 0.0, None

    def __call__(self, ctx):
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
        goal = {"t": h["t"], "mode": "APPROACH", "target": {"label": "food", "bearing_deg": err, "seen": visible},
                "desired_heading_deg": err, "desired_altitude_m": 2.0, "speed_cap": self.cap, "rationale": "teacher run"}
        sp = self.arb.step(sent, goal, h["t"], altitude_m=h["pos"][2])
        self.rows.append((self.ep, self.n, h["t"], hexals.flatten().cpu().numpy(), reflex["steer"], reflex["speed"], reflex["confidence"],
                          visible, err, rng_m, sent["steer"]))
        self.n += 1
        return sp

    def save(self, path):
        r = self.rows
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ep=np.array([x[0] for x in r]), n=np.array([x[1] for x in r]), t=np.array([x[2] for x in r]),
                            hexals=np.array([x[3] for x in r], dtype=np.float32), steer=np.array([x[4] for x in r]),
                            speed=np.array([x[5] for x in r]), conf=np.array([x[6] for x in r]),
                            visible=np.array([x[7] for x in r]), err_deg=np.array([x[8] for x in r]),
                            range_m=np.array([x[9] for x in r]), steer_sent=np.array([x[10] for x in r]))


def encode_dataset(d, grid):
    """Re-encode stored hexal input with a readout grid; the encoder restarts at every episode. Adds activity + cell_order."""
    import torch

    from brain.flyvis_encoder import FlyvisEncoder

    enc = FlyvisEncoder(grid=tuple(grid))
    X = torch.as_tensor(d["hexals"])
    act = np.zeros((len(X), len(enc.cell_order)), np.float32)
    for e in np.unique(d["ep"]):
        enc.reset()
        for i in np.flatnonzero(d["ep"] == e):
            act[i] = enc.encode_hexals(X[i].reshape(1, 1, 1, -1))["activity"]
    return {**d, "activity": act, "cell_order": np.array(enc.cell_order)}


def collect(a):
    from brain.flyvis_encoder import FlyvisEncoder
    from sim.client import SimClient
    from sim.scenarios import load_obstacles, run_episode

    cfg = load()
    obstacles = load_obstacles(cfg["eval"]["world"])
    policy = TeacherPolicy(cfg, FlyvisEncoder(fov_deg=cfg["sim_link"]["camera_fov_deg"]), seed=a.seed)
    c = SimClient()
    for i in range(a.n):
        try:
            r = run_episode(c, cfg, policy, obstacles, np.random.default_rng(a.seed + i))
        except TimeoutError as e:
            print(f"ep {i}: skipped ({e})", flush=True)
            continue
        policy.save(a.data)  # after every episode: a long run survives a crash
        print(f"ep {i}: {'OK  ' if r['success'] else 'FAIL'} {r['duration_s']:.1f}s  frames so far {len(policy.rows)}", flush=True)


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


def _cv_pred(F, y, groups, alpha, k=5):
    """Held-out-episode predictions (GroupKFold) for one ridge alpha."""
    P = np.zeros_like(y)
    for tr, te in GroupKFold(min(k, len(np.unique(groups)))).split(F, y, groups):
        P[te] = Ridge(alpha=alpha).fit(F[tr], y[tr]).predict(F[te])
    return P


def fit(d, cfg, use_reservoir=True):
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
    res = None
    if use_reservoir:
        res = Reservoir(U.shape[1], **cfg["decoder"]["reservoir"])
        res.w_in, res.w = res.w_in.astype(np.float32).astype(np.float64), res.w.astype(np.float32).astype(np.float64)  # as saved
    F = _features(U, ep, res)
    Y = np.stack([d["steer"], d["speed"], d["conf"]], 1)
    rows = [ok & d["visible"], ok & d["visible"], ok]  # per target: steer/speed only where the food is visible
    coef, intercept, alphas, report = [], [], [], {}
    for k, name in enumerate(TARGETS):
        m = rows[k]
        cvs = {al: _cv_pred(F[m], Y[m, k], ep[m], al) for al in ALPHAS}
        best = max(ALPHAS, key=lambda al: _r2(Y[m, k], cvs[al]))
        p, y = cvs[best], Y[m, k]
        model = Ridge(alpha=best).fit(F[m], y)
        coef.append(model.coef_), intercept.append(model.intercept_), alphas.append(best)
        big = np.abs(y) > 0.2  # sign agreement where the teacher actually steers
        report[name] = ({"r2": _r2(y, p), "rmse": float(np.sqrt(((y - p) ** 2).mean())), "alpha": best, "n": int(m.sum()),
                         "sign_acc": float((np.sign(p[big]) == np.sign(y[big])).mean()) if name == "steer" else None}
                        if name != "confidence" else
                        {"acc": float(((np.clip(p, 0, 1) > 0.5) == (y > 0.5)).mean()), "baseline": float(max(y.mean(), 1 - y.mean())),
                         "alpha": best, "n": int(m.sum())})
    w = {"mean": mean, "std": std, "coef": np.array(coef), "intercept": np.array(intercept), "use_reservoir": np.array(use_reservoir),
         "cell_order": d["cell_order"], "alphas": np.array(alphas)}
    if res is not None:
        w.update(w_in=res.w_in.astype(np.float32), w=res.w.astype(np.float32), leak=np.array(res.leak))
    return w, report


def fit_cli(a):
    cfg = load()
    d = encode_dataset(dict(np.load(a.data, allow_pickle=False)), a.grid)
    print(f"{len(d['ep'])} frames, {len(np.unique(d['ep']))} episodes, food visible in {d['visible'].mean():.0%}")
    out = None
    for use_res in (False, True):
        w, rep = fit(d, cfg, use_res)
        tag = "reservoir + raw" if use_res else "raw activity only"
        s, v, c = rep["steer"], rep["speed"], rep["confidence"]
        print(f"[{tag}] held-out-episode CV: steer R2 {s['r2']:.2f} (rmse {s['rmse']:.2f}, sign agrees {s['sign_acc']:.0%} when |teacher|>0.2, n={s['n']}) | "
              f"speed R2 {v['r2']:.2f} (rmse {v['rmse']:.2f}) | visible? acc {c['acc']:.2f} (baseline {c['baseline']:.2f})")
        if use_res:
            out = w
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"saved {a.out} (reservoir version, refit on all episodes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, default=30)
    c.add_argument("--seed", type=int, default=100)
    c.add_argument("--data", default="decoder/data/teacher.npz")
    f = sub.add_parser("fit")
    f.add_argument("--data", default="decoder/data/teacher.npz")
    f.add_argument("--out", default="decoder/weights/reflex_decoder.npz")
    f.add_argument("--grid", type=int, nargs=2, default=[3, 3], help="readout pooling rows cols")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else fit_cli(a)
