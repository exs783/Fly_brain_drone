import time
from pathlib import Path

import numpy as np
import pytest

from config import validate

if not (Path(__file__).parent.parent / "brain/data/results/flow").exists():
    pytest.skip("pretrained flyvis models not downloaded (see brain/connectome/README.md)", allow_module_level=True)

from brain.flyvis_encoder import FlyvisEncoder  # must be the first flyvis import: it sets FLYVIS_ROOT_DIR


@pytest.fixture(scope="module")
def enc():
    return FlyvisEncoder()


def frame(x):
    f = np.full((480, 640, 3), 128, np.uint8)
    f[200:280, x:x + 80] = 255
    return f


def test_encode_is_valid_fixed_length_and_finite(enc):
    enc.reset()
    na = validate("neural_activity", enc.encode(frame(100), t=1.0, frame_id=7))
    assert len(na["activity"]) == 34 * 9 and na["frame_id"] == 7
    assert np.isfinite(na["activity"]).all()
    assert enc.encode(frame(100))["cell_order"] == na["cell_order"]


def test_stateful_and_resettable(enc):
    enc.reset()
    a = enc.encode(frame(100))["activity"]
    b = enc.encode(frame(140))["activity"]  # moved -> different
    assert not np.allclose(a, b)
    enc.reset()
    assert np.allclose(enc.encode(frame(100))["activity"], a)


def test_latency_under_50ms_batch1(enc):
    enc.reset()
    enc.encode(frame(100))
    t0 = time.perf_counter()
    for _ in range(10):
        enc.encode(frame(100))
    assert (time.perf_counter() - t0) / 10 < 0.05  # PLAN A acceptance (measured on the Mac, not the Jetson)
