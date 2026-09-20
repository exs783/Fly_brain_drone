"""A4 acceptance: does the readout carry a food signal? Synthetic RGB clips: red food disc
approaching (growing) over a green textured ground, vs the same ground without food.
Run: .venv312/bin/python -m brain.verify_signal
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from brain.flyvis_encoder import FlyvisEncoder

H, W, WARM, N = 480, 640, 20, 40
YY, XX = np.mgrid[:H, :W]


def ground(seed):
    n = gaussian_filter(np.random.default_rng(seed).standard_normal((H, W)), 6)
    n = 0.5 + 0.4 * n / n.std() * 0.25
    return np.stack([90 * n * 2, 140 * n * 2, 90 * n * 2], -1).clip(0, 255)


def clip(seed, food_x=None, food_rgb=(220, 30, 30)):
    g = ground(seed)
    for i in range(WARM + N):
        f = g.copy()
        if food_x is not None and i >= WARM:
            r = 15 + (i - WARM) * 95 / N
            f[(XX - food_x) ** 2 + (YY - H / 2) ** 2 < r * r] = food_rgb
        yield f.astype(np.uint8)


def run(enc, *a, **k):
    enc.reset()
    acts = [enc.encode(f, i / 20, i)["activity"] for i, f in enumerate(clip(*a, **k))]
    return np.array(acts)[WARM:]  # (N, 306)


def col_energy(d, order):  # response energy per grid column, summed over cell types/rows/time
    cols = np.array([int(n.split("c")[-1]) for n in order])
    return np.array([np.abs(d[:, cols == c]).sum() for c in range(3)])


if __name__ == "__main__":
    # fov 170 = image fills the 177 deg retina; at a real ~90 deg camera the signal is squeezed into the centre column
    enc = FlyvisEncoder(fov_deg=170)
    absent = run(enc, 0)
    texture_var = np.linalg.norm(run(enc, 1) - absent)  # background-only variability
    print("ground luminance ~119/255 (x texture). resp = |food - no food| / |texture change|; energy = share per column L/C/R")
    for label, rgb in (("red (lum 87)", (220, 30, 30)), ("white (lum 255)", (255, 255, 255))):
        res = {}
        for name, x in (("left", 160), ("center", 320), ("right", 480)):
            d = run(enc, 0, food_x=x, food_rgb=rgb) - absent
            res[name] = col_energy(d, enc.cell_order)
            print(f"{label:16s} {name:7s} resp {np.linalg.norm(d) / texture_var:5.2f}  energy {np.round(res[name] / res[name].sum(), 2)}")
        assert res["left"][0] > res["left"][2] and res["right"][2] > res["right"][0], f"no left/right signal ({label})"
    print("OK: response energy follows food side")
