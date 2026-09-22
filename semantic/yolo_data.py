"""Auto-labeled YOLO dataset capture: drive with CvBaseline (SEARCH/APPROACH/INSPECT coverage, matches what YoloVLM
sees once deployed in StackPolicy) and label every saved frame from the existing color-mask ground truth
(semantic.cv_vlm.food_mask) -- valid because the sim food target is a solid, easily-thresholded color. No manual
annotation needed.

  .venv312/bin/python -m semantic.yolo_data collect --n 20 --seed 200 --local
  .venv312/bin/python -m semantic.yolo_data yaml     # writes data.yaml for `yolo train`
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from semantic.cv_vlm import food_mask

OUT = Path("semantic/yolo_data")


def bbox_from_mask(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


class CaptureWrapper:
    """Drives with `inner`; every `every`-th frame, saves the RGB frame + a YOLO-format label (class 0 "food").
    Frames with no food get an empty label file (background negatives)."""

    def __init__(self, inner, out_dir, every=2, min_frac=0.0005):
        self.inner, self.out, self.every, self.min_frac = inner, Path(out_dir), every, min_frac
        (self.out / "images").mkdir(parents=True, exist_ok=True)
        (self.out / "labels").mkdir(parents=True, exist_ok=True)
        self.n, self.saved = 0, 0

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def __call__(self, ctx):
        if self.n % self.every == 0:
            self._save(ctx["rgb"])
        self.n += 1
        return self.inner(ctx)

    def _save(self, rgb):
        stem = f"{self.saved:08d}"
        Image.fromarray(rgb).save(self.out / "images" / f"{stem}.jpg", quality=90)
        m = food_mask(rgb)
        box = bbox_from_mask(m) if m.mean() > self.min_frac else None
        label = ""
        if box is not None:
            h, w = rgb.shape[:2]
            x0, y0, x1, y1 = box
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            bw, bh = (x1 - x0) / w, (y1 - y0) / h
            label = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        (self.out / "labels" / f"{stem}.txt").write_text(label)
        self.saved += 1


def collect(a):
    from config import load
    from eval.policies import CvBaseline
    from sim.client import SimClient
    from sim.scenarios import load_obstacles, run_episode

    cfg = load()
    if a.timeout:
        cfg["eval"]["timeout_s"] = a.timeout
    obstacles = load_obstacles(cfg["eval"]["world"])
    wrapped = CaptureWrapper(CvBaseline(cfg), OUT, every=a.every)
    c = SimClient()
    for i in range(a.n):
        try:
            r = run_episode(c, cfg, wrapped, obstacles, np.random.default_rng(a.seed + i), local=a.local)
        except TimeoutError as e:
            print(f"ep {i}: skipped ({e})", flush=True)
            continue
        print(f"ep {i}: {'OK  ' if r['success'] else 'FAIL'} frames saved so far {wrapped.saved}", flush=True)


def write_yaml():
    """Reuses the capture dir as both train and val (demo scale, not meant to report an honest held-out mAP)."""
    (OUT / "data.yaml").write_text(f"path: {OUT.resolve()}\ntrain: images\nval: images\nnames:\n  0: food\n")
    print(f"wrote {OUT / 'data.yaml'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, default=20)
    c.add_argument("--seed", type=int, default=200)
    c.add_argument("--every", type=int, default=2)
    c.add_argument("--local", action="store_true")
    c.add_argument("--timeout", type=float, default=None)
    sub.add_parser("yaml")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else write_yaml()
