"""B3 + A4 on real sim frames: fly a scripted, net-zero-displacement route (toward food, turn away, back) N times,
encode every camera frame live with the flyvis encoder, then test whether the readout carries the food signal
the decoder will need: leave-one-flight-out prediction of food visibility and horizontal position from
neural_activity alone. Needs the sim up (sim/up.sh).
Run: .venv312/bin/python -m sim.live_encode [n_flights]"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from brain.flyvis_encoder import FlyvisEncoder
from config import load, validate
from sim.client import SimClient

CFG = load()
HZ = CFG["rates"]["setpoint_hz"]
# (sim seconds, vx m/s, yaw deg/s): approach food, turn 180 away, fly away, turn 180 back (ends where it started)
ROUTE = [(4, 0.5, 0), (4, 0, 45), (4, 0.5, 0), (4, 0, 45)]


def food_mask(rgb):  # emissive yellow (255,217,0)
    return (rgb[..., 0] > 200) & (rgb[..., 1] > 170) & (rgb[..., 2] < 90)


def setpoint(vx, yaw):
    return validate("setpoint", {"t": time.time(), "type": "velocity", "vx": vx, "vy": 0.0, "vz": 0.0,
                                 "yaw_rate_dps": float(yaw), "frame": "body"})


FOOD_NE = (0.0, 8.0)  # food position (north, east) in the local frame; from sim/worlds/food.sdf. Scripting only, the brain never sees it


def face_food(c):
    """Turn in place until the nose points at the food (P on ground-truth heading). Makes every flight start alike."""
    while True:
        h, _ = c.next_frame()
        want = math.degrees(math.atan2(FOOD_NE[1] - h["pos"][1], FOOD_NE[0] - h["pos"][0]))
        err = (want - h["yaw_deg"] + 180) % 360 - 180
        if abs(err) < 5:
            return
        c.send_setpoint(setpoint(0.0, max(-45, min(45, 1.5 * err))))
        time.sleep(1 / HZ)


def fly_and_record(c, enc):
    face_food(c)
    enc.reset()
    rows, lat, gaps, last_id = [], [], 0, None
    h, _ = c.next_frame()
    t_end, legs, t_leg = h["t"], iter(ROUTE), None
    seg = None
    while True:
        if seg is None or h["t"] >= t_end:
            seg = next(legs, None)
            if seg is None:
                break
            t_end = h["t"] + seg[0]
        c.send_setpoint(setpoint(seg[1], seg[2]))
        h, rgb = c.next_frame(after_id=last_id if last_id is not None else -1, timeout=5)
        gaps += 0 if last_id is None else h["frame_id"] - last_id - 1
        last_id = h["frame_id"]
        t0 = time.perf_counter()
        na = validate("neural_activity", enc.encode(rgb, h["t"], h["frame_id"]))
        lat.append((time.perf_counter() - t0) * 1000)
        m = food_mask(rgb)
        xs = np.flatnonzero(m.any(0))
        rows.append((na["activity"], m.mean(), (xs.mean() / rgb.shape[1] * 2 - 1) if len(xs) else np.nan, h["t"]))
    A = np.array([r[0] for r in rows])
    return A, np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows]), np.array(lat), gaps


if __name__ == "__main__":
    n_flights = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    c = SimClient()
    enc = FlyvisEncoder(fov_deg=CFG["sim_link"]["camera_fov_deg"], camera_hz=20.0)
    flights = [fly_and_record(c, enc) for _ in range(n_flights)]
    A = np.concatenate([f[0] for f in flights]); area = np.concatenate([f[1] for f in flights])
    fx = np.concatenate([f[2] for f in flights]); fid = np.concatenate([np.full(len(f[0]), i) for i, f in enumerate(flights)])
    lat = np.concatenate([f[4] for f in flights]); gaps = sum(f[5] for f in flights)
    Path("sim/out").mkdir(exist_ok=True)
    np.savez("sim/out/live.npz", A=A, area=area, food_x=fx, flight=fid)
    print(f"{n_flights} flights, {len(A)} frames | dropped {gaps} | encode {lat.mean():.1f} ms mean, {np.percentile(lat, 95):.1f} ms p95")
    vis = area > 0.0005
    print(f"food visible in {vis.mean():.0%} of frames; activity finite: {np.isfinite(A).all()}")
    pred_v, pred_x = np.zeros(len(A)), np.full(len(A), np.nan)
    for f in range(n_flights):
        te, tr = fid == f, fid != f
        sc = StandardScaler().fit(A[tr])
        pred_v[te] = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(A[tr]), vis[tr]).predict(sc.transform(A[te]))
        trv = tr & vis
        pred_x[te] = Ridge(alpha=100).fit(sc.transform(A[trv]), fx[trv]).predict(sc.transform(A[te]))
    print(f"visible? leave-one-flight-out accuracy {np.mean(pred_v == vis):.2f} (majority baseline {max(vis.mean(), 1 - vis.mean()):.2f})")
    for f in range(n_flights):
        ok = vis & np.isfinite(pred_x) & (fid == f)
        print(f"  flight {f}: food-x R2 {r2_score(fx[ok], pred_x[ok]):+.2f} on {ok.sum()} visible frames")
    ok = vis & np.isfinite(pred_x)
    print(f"food x (-1 left .. +1 right), all held-out: R2 {r2_score(fx[ok], pred_x[ok]):+.2f}, corr {np.corrcoef(fx[ok], pred_x[ok])[0, 1]:+.2f}")
