"""Brain view: point-cloud render of the running policy (logging only; never touches the control path)."""
import numpy as np
from PIL import Image

from brain.brain_view import BrainView
from config import load
from eval.policies import POLICIES

CELLS = [f"{t}:r{r}c{c}" for t in ("T4a", "T5b", "Tm1", "TmY3") for r in range(3) for c in range(3)]
RGB = np.full((120, 160, 3), 100, np.uint8)
REFLEX = {"steer": 0.0, "speed": 0.0, "confidence": 0.0}


def warm(v, act, n=30):
    for _ in range(n):
        v.render(RGB, {"activity": act}, None, REFLEX, "SEARCH")


def test_render_is_rgb_image_of_requested_size():
    v = BrainView(CELLS, size=(320, 240))
    img = v.render(RGB, {"activity": [0.0] * len(CELLS)}, None, REFLEX, "SEARCH")
    assert isinstance(img, Image.Image) and img.mode == "RGB" and img.size == (320, 240)


def test_motion_region_lights_when_motion_cells_move_visual_stays_dark():
    v, base = BrainView(CELLS), np.zeros(len(CELLS))
    warm(v, base)
    act = base.copy()
    act[[i for i, c in enumerate(CELLS) if c[:2] in ("T4", "T5")]] = 1.0
    v.render(RGB, {"activity": act}, None, REFLEX, "SEARCH")
    assert v.levels["motion"] > 0.5 > v.levels["visual"]


def test_hunger_follows_confidence_and_mode():
    v = BrainView(CELLS)
    v.render(RGB, {"activity": [0.0] * len(CELLS)}, None, {**REFLEX, "confidence": 1.0}, "APPROACH")
    seen = v.levels["hunger"]
    v.render(RGB, {"activity": [0.0] * len(CELLS)}, None, REFLEX, "SEARCH")
    assert seen > 0.5 > v.levels["hunger"]


def test_motor_left_right_and_memory_levels():
    v = BrainView(CELLS)
    x = np.random.default_rng(0).uniform(-1, 1, 500)
    v.render(RGB, {"activity": [0.0] * len(CELLS)}, x, {**REFLEX, "steer": 1.0}, "SEARCH")
    assert v.levels["memory"] > 0.3 and v.levels["motor"] > 0.3
    assert v.motor["right"] > 0.5 > v.motor["left"]


def test_same_input_same_picture_and_rotation_moves_it():
    a, b = BrainView(CELLS, seed=1), BrainView(CELLS, seed=1)
    act = {"activity": [0.0] * len(CELLS)}
    ia, ib = a.render(RGB, act, None, REFLEX, "SEARCH"), b.render(RGB, act, None, REFLEX, "SEARCH")
    assert np.array_equal(np.asarray(ia), np.asarray(ib))
    assert not np.array_equal(np.asarray(ia), np.asarray(a.render(RGB, act, None, REFLEX, "SEARCH")))


def test_decoder_policy_exposes_last_for_the_view():
    policy = POLICIES["decoder"](load())
    policy.reset()
    for i in range(3):
        policy({"header": {"t": 0.05 * i, "frame_id": i, "w": 160, "h": 120, "pos": [0.0, 0.0, 2.0], "yaw_deg": 0.0, "mode": "OFFBOARD"}, "rgb": RGB})
    v = BrainView(policy.dec.cell_order)
    img = v.render(RGB, **policy.last)
    assert img.size == (480, 360) and set(policy.last) == {"na", "res", "reflex", "mode"}


def test_history_logs_one_row_per_render_with_region_levels():
    v = BrainView(CELLS)
    for i in range(3):
        v.render(RGB, {"activity": [0.0] * len(CELLS)}, None, {**REFLEX, "steer": -1.0}, "APPROACH", t=0.05 * i)
    assert len(v.history) == 3 and v.history[2]["t"] == 0.1 and v.history[2]["mode"] == "APPROACH"
    assert {"visual", "motion", "memory", "hunger", "motor", "motor_left"} <= set(v.history[0]) and v.history[0]["motor_left"] == 1.0
