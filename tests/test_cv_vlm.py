import numpy as np
import pytest

from config import load, validate
from semantic.cv_vlm import CvVLM, blob_state

FOV = 99.7


def frame(cx=160, r=10):
    f = np.full((240, 320, 3), 100, np.uint8)
    yy, xx = np.mgrid[:240, :320]
    f[(xx - cx) ** 2 + (yy - 120) ** 2 < r * r] = (255, 217, 0)
    return f


def test_no_blob_not_seen():
    b = blob_state(np.full((240, 320, 3), 100, np.uint8), FOV)
    assert not b["seen"] and b["range_m"] == float("inf")


def test_bearing_sign_and_centre():
    assert blob_state(frame(cx=159.5), FOV)["bearing_deg"] == pytest.approx(0, abs=1)
    assert blob_state(frame(cx=250), FOV)["bearing_deg"] > 15
    assert blob_state(frame(cx=70), FOV)["bearing_deg"] < -15
    assert blob_state(frame(cx=300), FOV)["bearing_deg"] == pytest.approx(-blob_state(frame(cx=19), FOV)["bearing_deg"], abs=1.5)


def test_range_shrinks_as_blob_grows_and_matches_geometry():
    far, near = blob_state(frame(r=6), FOV), blob_state(frame(r=30), FOV)
    assert near["range_m"] < far["range_m"]
    assert near["range_m"] == pytest.approx(135 * 0.4 / 30, rel=0.1)  # f_px ~ 135 at 320 px / 99.7 deg


def test_cvvlm_goal_modes_and_schema():
    vlm, na = CvVLM(load()), {"t": 1.0}
    assert validate("goal", vlm.decide(frame(r=8), na, "find food", None))["mode"] == "APPROACH"
    assert vlm.decide(np.full((240, 320, 3), 100, np.uint8), na, "find food", None)["mode"] == "SEARCH"
    assert vlm.decide(frame(r=80), na, "find food", None)["mode"] == "INSPECT"
