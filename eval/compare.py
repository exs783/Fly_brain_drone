"""Markdown comparison table. Each argument is a label; all eval/runs/<label>* dirs (chunks/instances) are merged.
Run: .venv312/bin/python -m eval.compare teacher cv decoder ...   (paired episodes when run through eval.matrix)"""
import json
import sys
from pathlib import Path

import numpy as np


def load(label):
    eps, tracks, pol = [], [], ""
    for p in sorted(Path("eval/runs").glob(f"{label}_i*_c*/summary.json")) or sorted(Path("eval/runs").glob(f"{label}/summary.json")):
        s = json.loads(p.read_text())
        eps += s["episodes"]
        pol = s["policy"]
        if s.get("tracking"):
            tracks.append(s["tracking"])
    return pol, eps, tracks


def row(label):
    pol, eps, tracks = load(label)
    if not eps:
        return f"| {label} | - | 0 | - | - | - | - | - |"
    ok = [e for e in eps if e["success"]]
    wsum = sum(t["frames"] for t in tracks)
    tr = ({k: sum(t[k] * t["frames"] for t in tracks) / wsum for k in ("steer_r2", "steer_sign_agree")} if wsum else None)
    ttf = f"{np.mean([e['time_to_food_s'] for e in ok]):.1f}" if ok else "-"
    return (f"| {label} | {pol} | {len(eps)} | {len(ok) / len(eps):.0%} ({len(ok)}/{len(eps)}) | {ttf} | "
            f"{np.mean([e['path_length_m'] for e in eps]):.1f} | {sum(e['collisions'] for e in eps)} | "
            + (f"{tr['steer_r2']:.2f} / {tr['steer_sign_agree']:.0%}" if tr else "-") + " |")


if __name__ == "__main__":
    print("| run | policy | n | success | mean time-to-food (s) | mean path (m) | collisions | steer R2 / sign vs teacher |")
    print("|---|---|---|---|---|---|---|---|")
    for label in sys.argv[1:]:
        print(row(label))
