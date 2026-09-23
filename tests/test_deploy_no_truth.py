"""Deployed policies see only {"header", "rgb"} (hardware has no Gazebo truth/food). Hardware migration plan, Task 1."""
import math

import numpy as np
import pytest

from config import load, validate
from eval.policies import POLICIES

DEPLOYABLE = ["cv", "decoder", "stack", "stack_yolo"]
CMD = ("vx", "vy", "vz", "yaw_rate_dps")


def rgb(cx=200, r=12):
    f = np.full((120, 160, 3), 100, np.uint8)
    yy, xx = np.mgrid[:120, :160]
    f[(xx - cx) ** 2 + (yy - 60) ** 2 < r * r] = (255, 217, 0)
    return f


def ctx(i, **extra):
    h = {"t": 0.05 * i, "frame_id": i, "w": 160, "h": 120, "pos": [0.0, 0.0, 2.0], "yaw_deg": 0.0, "mode": "OFFBOARD"}
    return {"header": h, "rgb": rgb(), **extra}


def run(name, n=12, **extra):
    policy = POLICIES[name](load())
    getattr(policy, "reset", lambda: None)()
    return [policy(ctx(i, **extra)) for i in range(n)]


@pytest.mark.parametrize("name", DEPLOYABLE)
def test_policy_runs_without_truth(name):
    for sp in run(name):
        validate("setpoint", sp)


@pytest.mark.parametrize("name", ["cv", "decoder"])  # stack's async VLM thread makes it timing-dependent
def test_truth_never_steers(name):
    nan = float("nan")
    real = run(name, truth=[0.0, 0.0, 2.0], food=[5.0, 1.0])
    poisoned = run(name, truth=[nan, nan, nan], food=[nan, nan])
    for a, b in zip(real, poisoned):
        assert [a[k] for k in CMD] == [b[k] for k in CMD]
        assert all(math.isfinite(b[k]) for k in CMD)
