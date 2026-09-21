"""Offline readout experiments on the stored teacher data (no sim). Grouped-CV over held-out episodes.
Run: .venv312/bin/python -m decoder.exp.offline_sweep"""
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from config import load
from decoder.reservoir import Reservoir
from decoder.train_decoder import _features, encode_dataset

CFG = load()
d = dict(np.load("decoder/data/teacher.npz"))
ep, n = d["ep"], d["n"]
ok = n >= CFG["decoder"]["collect"]["warmup_frames"]
vis = d["visible"].astype(bool)
kp = CFG["decoder"]["pid"]["kp"]
Y = {"steer": d["steer"], "steer_p": np.clip(kp * d["err_deg"], -1, 1), "speed": d["speed"], "err": d["err_deg"] / 60}
ALPHAS = (10.0, 100.0, 1e3, 1e4, 1e5)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cv_r2(F, y, m):
    idx = np.flatnonzero(m)
    best = (-9, None)
    for a in ALPHAS:
        P = np.zeros(len(idx))
        for tr, te in GroupKFold(5).split(idx, groups=ep[idx]):
            P[te] = Ridge(alpha=a).fit(F[idx[tr]], y[idx[tr]]).predict(F[idx[te]])
        best = max(best, (r2(y[idx], P), a), key=lambda x: x[0])
    return best


def cv_conf(F, balanced):
    """Visibility detection: AUC + balanced accuracy, held-out episodes. balanced -> class-weighted logistic; else ridge."""
    idx = np.flatnonzero(ok)
    y = vis[idx].astype(float)
    best = None
    for a in ((0.001, 0.01, 0.1) if balanced else ALPHAS):
        P = np.zeros(len(idx))
        for tr, te in GroupKFold(5).split(idx, groups=ep[idx]):
            if balanced:
                P[te] = LogisticRegression(C=a, class_weight="balanced", max_iter=300).fit(F[idx[tr]], y[tr]).decision_function(F[idx[te]])
            else:
                P[te] = Ridge(alpha=a).fit(F[idx[tr]], y[tr]).predict(F[idx[te]])
        thr = 0.0 if balanced else y.mean()
        pred = P > thr
        bal = 0.5 * ((pred[y == 1]).mean() + (~pred[y == 0]).mean())
        cand = (roc_auc_score(y, P), bal, a)
        best = cand if best is None or cand[0] > best[0] else best
    return best


def norm(U):
    U = U - U.mean(0)
    return U / np.sqrt((U ** 2).mean())


def report(tag, F, conf_balanced=True):
    t0 = time.time()
    out = {k: cv_r2(F, Y[k], ok & vis) for k in ("steer", "steer_p", "speed", "err")}
    auc, bal, a = cv_conf(F, conf_balanced)
    print(f"{tag:46s} steer {out['steer'][0]:+.2f} steer_p {out['steer_p'][0]:+.2f} err {out['err'][0]:+.2f} speed {out['speed'][0]:+.2f} | "
          f"visible AUC {auc:.2f} balAcc {bal:.2f} ({time.time()-t0:.0f}s)", flush=True)


def acts(grid, cell_types="output"):
    f = Path(f"decoder/data/act_{grid[0]}x{grid[1]}_{cell_types if isinstance(cell_types, str) else 'custom'}.npy")
    if f.exists():
        return np.load(f)
    a = encode_dataset(d, grid, cell_types)["activity"]
    np.save(f, a)
    return a


def res_feats(Z, **kw):
    cfgr = {**CFG["decoder"]["reservoir"], **kw}
    return _features(Z, ep, Reservoir(Z.shape[1], **cfgr))


if __name__ == "__main__":
    print(f"{len(ep)} frames, {len(np.unique(ep))} episodes, visible {vis[ok].mean():.0%}; targets: steer=PD teacher, steer_p=clip(err/30), err=bearing/60deg", flush=True)
    A33 = acts((3, 3))
    Z33 = norm(A33.astype(float))
    report("out-types 3x3, no reservoir", Z33)
    report("out-types 3x3, reservoir n500 leak.3 (current)", res_feats(Z33))
    report("out-types 3x3, reservoir n1000", res_feats(Z33, n=1000))
    report("out-types 3x3, reservoir input_scale .3", res_feats(Z33, input_scale=0.3))
    report("out-types 3x3, reservoir leak .6", res_feats(Z33, leak=0.6))
    Aall = acts((3, 3), "all")
    Zall = norm(Aall.astype(float))
    report("ALL 65 types 3x3, no reservoir", Zall)
    report("ALL 65 types 3x3, reservoir n500", res_feats(Zall))
    A15 = acts((1, 5))
    Z15 = norm(A15.astype(float))
    report("out-types 1x5, reservoir n500", res_feats(Z15))
    Aall15 = acts((1, 5), "all")
    report("ALL 65 types 1x5, reservoir n500", res_feats(norm(Aall15.astype(float))))
    H = d["hexals"].astype(float)
    report("raw retina hexals (721), no reservoir", norm(H))
    report("raw retina hexals (721), reservoir n500", res_feats(norm(H)))
    print("done", flush=True)
