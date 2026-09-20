"""M1: prove the control loop with hard-coded setpoints (no brain). Hover, fly forward, hover; check telemetry.
Needs the sim up (sim/up.sh).  Run: .venv312/bin/python -m sim.hover"""
import math
import time
from pathlib import Path

import matplotlib.image as mpimg

from config import load, validate
from sim.client import SimClient

HZ = load()["rates"]["setpoint_hz"]


def sp(vx=0.0, yaw=0.0):
    return {"t": time.time(), "type": "velocity", "vx": vx, "vy": 0.0, "vz": 0.0, "yaw_rate_dps": yaw, "frame": "body"}


def hold(c, sim_seconds, **kw):
    """Send a fixed setpoint at HZ (wall) for `sim_seconds` of SIM time (sim runs slower than real time,
    frame stamps carry sim time). Returns the newest (header, rgb)."""
    t0 = c.next_frame()[0]["t"]
    while c.latest()[0]["t"] - t0 < sim_seconds:
        c.send_setpoint(validate("setpoint", sp(**kw)))
        time.sleep(1 / HZ)
    return c.latest()


if __name__ == "__main__":
    c = SimClient()
    h0, rgb = hold(c, 3)
    Path("sim/out").mkdir(exist_ok=True)
    mpimg.imsave("sim/out/frame_hover.png", rgb)
    h1, _ = hold(c, 4, vx=1.0)  # forward 1 m/s for 4 s
    h2, rgb2 = hold(c, 3)
    mpimg.imsave("sim/out/frame_after_forward.png", rgb2)
    d = math.dist(h0["pos"][:2], h2["pos"][:2])
    print("mode", h0["mode"], h1["mode"], h2["mode"])
    print(f"hover alt {h0['pos'][2]:.2f} m, yaw {h0['yaw_deg']:.0f} deg | after fwd 1 m/s x 4 s: moved {d:.2f} m, alt {h2['pos'][2]:.2f} m")
    assert abs(h0["pos"][2] - 2.0) < 0.5, "hover altitude off"
    assert 2.0 < d < 6.0, "forward setpoint did not move the drone ~4 m"
    assert abs(h2["pos"][2] - h0["pos"][2]) < 0.3, "altitude not held during forward flight"  # bridge height hold
    print("OK M1: offboard hover + velocity setpoints work")
