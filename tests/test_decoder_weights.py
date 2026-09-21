from pathlib import Path

import numpy as np
import pytest

from config import validate

WEIGHTS = Path(__file__).parent.parent / "decoder/weights/reflex_decoder.npz"
if not WEIGHTS.exists() or not (Path(__file__).parent.parent / "brain/data/results/flow").exists():
    pytest.skip("trained weights or flyvis models missing", allow_module_level=True)

from brain.flyvis_encoder import FlyvisEncoder  # must be the first flyvis import: it sets FLYVIS_ROOT_DIR
from decoder.decoder import ReflexDecoder


def test_saved_decoder_matches_encoder_and_emits_valid_reflex():
    enc, dec = FlyvisEncoder(grid=(3, 3)), ReflexDecoder(WEIGHTS)
    assert enc.cell_order == dec.cell_order  # same readout grid/cell types the weights were trained on
    frame = np.full((240, 320, 3), 128, np.uint8)
    for i in range(5):
        frame[100:140, 20 + 10 * i:60 + 10 * i] = 255  # a moving bright blob
        r = dec.step(enc.encode(frame, t=i / 20, frame_id=i))
        validate("reflex", r)
        assert r["climb"] == 0.0 and not r["avoid"]["active"]


def _ctx(i, yaw=0.0):
    frame = np.full((240, 320, 3), 128, np.uint8)
    frame[100:140, 20 + 10 * i:60 + 10 * i] = 255
    return {"header": {"t": i / 20, "frame_id": i, "yaw_deg": yaw, "pos": [0.0, 0.0, 2.0]}, "rgb": frame,
            "truth": (0.0, 0.0, 2.0), "food": (8.0, 0.0)}


def test_decoder_policy_holds_during_warmup_then_drives_and_logs():
    from config import load
    from decoder.policy import DecoderPolicy

    cfg = load()
    pol = DecoderPolicy(cfg, WEIGHTS)
    pol.reset()
    warm = cfg["decoder"]["collect"]["warmup_frames"]
    for i in range(warm + 3):
        sp = validate("setpoint", pol(_ctx(i % 20)))
        if i < warm:
            assert (sp["vx"], sp["vy"], sp["vz"], sp["yaw_rate_dps"]) == (0, 0, 0, 0)
    assert len(pol.rows) == warm + 3
    assert set(pol.tracking_report()) >= {"steer_r2", "steer_sign_agree", "speed_r2", "visible_acc"} or pol.tracking_report() == {}


def test_teacher_drive_turns_toward_food_and_needs_no_encoder():
    from config import load
    from decoder.policy import TeacherDrive

    t = TeacherDrive(load())
    t.reset()
    right = validate("setpoint", t(_ctx(0, yaw=90.0)))   # food due east (bearing 90)... drone facing 90: aligned
    left = validate("setpoint", t(_ctx(1, yaw=45.0)))    # facing NE, food at east -> turn right
    assert left["yaw_rate_dps"] > 0 and abs(right["yaw_rate_dps"]) < abs(left["yaw_rate_dps"])
