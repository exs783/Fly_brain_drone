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
