"""Point-cloud "brain view" of the running policy. Logging only: reads what the policy already computed.

Every dot is a real signal, grouped into regions that light up as they are used:
  visual  the non-motion flyvis output cell types (T1-T3, Tm*, TmY*), one dot per type x 3x3 grid cell
  motion  the T4/T5 direction-selective cells
  memory  the 500 reservoir units (echo-state memory over the flyvis activity)
  hunger  the food drive: decoder confidence + arbiter APPROACH (not neurons; a state readout, drawn as a cluster)
  motor   decoder steer left / steer right / speed
Visual and motion dots light on deviation from their own running baseline (fly cells adapt; a sustained scene
fades, a change lights up), so a still scene is dark and motion or contrast events pop.
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

COLORS = {"visual": (70, 160, 255), "motion": (255, 150, 50), "memory": (170, 110, 255), "hunger": (255, 70, 90), "motor": (70, 230, 150)}
FLOW = (("visual", "memory"), ("motion", "memory"), ("memory", "motor"), ("memory", "hunger"), ("hunger", "motor"))
EDGES_PER_LINK = 90
BG = (6, 8, 14)


class BrainView:
    ALPHA = 0.05  # baseline adaptation per rendered frame

    def __init__(self, cell_order, n_res=500, size=(480, 360), seed=0):
        rng = np.random.default_rng(seed)
        self.size = size
        types = [c.split(":")[0] for c in cell_order]
        self.motion = np.array([t[:2] in ("T4", "T5") for t in types])
        rc = np.array([[int(x) for x in c.split(":")[1][1:].split("c")] for c in cell_order])
        toff = {t: rng.uniform(-0.45, 0.45) for t in dict.fromkeys(types)}
        # (N,3) world positions, X across regions, retinotopic row/col spread inside the sensory sheets
        sheet = np.stack([[toff[t] for t in types], (1 - rc[:, 0]) * 0.6, (rc[:, 1] - 1) * 0.6], 1) + rng.normal(0, 0.12, (len(types), 3))
        self.n = {"visual": int((~self.motion).sum()), "motion": int(self.motion.sum()), "memory": n_res, "hunger": 40, "motor": 90}
        self.pos = {"visual": sheet[~self.motion] + [-1.9, 0, 0], "motion": sheet[self.motion] + [-0.95, 0, 0],
                    "memory": rng.normal(0, 0.46, (n_res, 3)) + [0.3, -0.1, 0], "hunger": rng.normal(0, 0.2, (40, 3)) + [0.3, 1.45, 0],
                    "motor": np.concatenate([rng.normal(0, 0.17, (30, 3)) + [2.15, y, 0] for y in (0.6, -0.6, 0.0)])}  # left, right, speed
        self.twinkle = rng.uniform(0.6, 1.0, 40)
        self.edges = {}
        for a, b in FLOW:
            self.edges[a, b] = (rng.integers(0, self.n[a], EDGES_PER_LINK), rng.integers(0, self.n[b], EDGES_PER_LINK))
        self.reset()

    def reset(self):
        self.base = self.mad = None
        self.res_scale, self.frame = 1e-6, 0
        self.levels, self.motor = {r: 0.0 for r in COLORS}, {"left": 0.0, "right": 0.0, "speed": 0.0}
        self.history = []  # one row per render: t, mode, region levels, motor split

    def _sensory(self, act):
        act = np.asarray(act, dtype=float)
        if self.base is None:
            self.base, self.mad = act.copy(), np.maximum(np.abs(act) * 0.1, 1e-3)
        dev = np.abs(act - self.base)
        a = 1 - np.exp(-dev / (2 * self.mad + 1e-6))
        self.base += self.ALPHA * (act - self.base)
        self.mad += self.ALPHA * (dev - self.mad)
        return a

    def _activity(self, na, res, reflex, mode):
        a = self._sensory(na["activity"])
        if res is None:
            mem = np.zeros(self.n["memory"])
        else:
            self.res_scale = max(self.res_scale * 0.99, float(np.abs(res).max()))
            mem = (np.abs(np.asarray(res)) / self.res_scale) ** 2  # squared: only the strongly driven units light
        hunger = float(np.clip(0.6 * reflex["confidence"] + 0.4 * (mode == "APPROACH"), 0, 1))
        s = float(np.clip(reflex["steer"], -1, 1))
        self.motor = {"left": max(-s, 0.0), "right": max(s, 0.0), "speed": float(np.clip(reflex["speed"], 0, 1))}
        motor = np.repeat(list(self.motor.values()), 30)
        act = {"visual": a[~self.motion], "motion": a[self.motion], "memory": mem, "hunger": hunger * self.twinkle[:self.n["hunger"]] if hunger else np.zeros(40), "motor": motor}
        self.levels = {r: float(np.quantile(v, 0.9)) for r, v in act.items()}
        self.levels["hunger"], self.levels["motor"] = hunger, max(self.motor.values())
        return act

    def _project(self, p, ang):
        c, s = math.cos(ang), math.sin(ang)
        x, y, z = p[:, 0] * c + p[:, 2] * s, p[:, 1], -p[:, 0] * s + p[:, 2] * c
        y, z = y * 0.94 - z * 0.34, y * 0.34 + z * 0.94  # slight downward tilt
        k = 3.6 / (3.6 - z)
        w, h = self.size
        return np.stack([w / 2 + 8 + x * k * w * 0.165, h / 2 - y * k * w * 0.165], 1), k

    def render(self, rgb, na, res, reflex, mode, t=None):
        act = self._activity(na, res, reflex, mode)
        self.history.append({"t": t, "mode": mode, **{r: round(x, 4) for r, x in self.levels.items()}, **{f"motor_{k}": round(x, 4) for k, x in self.motor.items()}})
        ang = 0.5 * math.sin(self.frame * 0.03) + 0.35  # slow sway keeps the depth readable
        self.frame += 1
        w, h = self.size
        lines, dots = Image.new("RGB", self.size, (0, 0, 0)), Image.new("RGB", self.size, (0, 0, 0))
        ld, dd = ImageDraw.Draw(lines), ImageDraw.Draw(dots)
        xy = {r: self._project(self.pos[r], ang) for r in COLORS}
        for (ra, rb), (ia, ib) in self.edges.items():
            lit = np.minimum(act[ra][ia], act[rb][ib])
            for i, j, v in zip(ia, ib, lit):
                base = 0.07 + 0.93 * v
                ld.line([tuple(xy[ra][0][i]), tuple(xy[rb][0][j])], fill=tuple(int(c * base * 0.55) for c in COLORS[ra]), width=1)
        for r, col in COLORS.items():
            pts, k = xy[r]
            for (px, py), kk, v in zip(pts, k, act[r]):
                b, rad = 0.14 + 0.86 * float(v), 1 + 1.6 * float(v)
                dd.ellipse([px - rad, py - rad, px + rad, py + rad], fill=tuple(int(c * b * min(kk, 1.2)) for c in col))
        glow = dots.filter(ImageFilter.GaussianBlur(5)).point(lambda v: v // 2)
        img = ImageChops.add(ImageChops.add(Image.new("RGB", self.size, BG), lines), ImageChops.add(dots, glow))
        d = ImageDraw.Draw(img)
        for r, col in COLORS.items():
            cx = xy[r][0][:, 0].mean()
            lv = self.levels[r]
            d.text((cx - 3 * len(r), xy[r][0][:, 1].min() - 14 if r == "hunger" else h - 34), r.upper(), fill=tuple(int(70 + (c - 70) * lv) for c in col))
        img.paste(Image.fromarray(rgb).resize((w // 4, h // 4)), (6, 6))
        d.rectangle([6, 6, 6 + w // 4, 6 + h // 4], outline=(60, 70, 90))
        d.text((6, h - 16), f"{mode}  steer {reflex['steer']:+.2f}  speed {reflex['speed']:.2f}  conf {reflex['confidence']:.2f}", fill=(150, 160, 180))
        return img
