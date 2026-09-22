import numpy as np
import pytest

from config import load, validate
from decoder.pid_reference import PursuitPID
from decoder.reservoir import Reservoir

CFG = load()


def pid():
    return PursuitPID(CFG)


def test_pid_sign_symmetry_and_schema():
    a, b = pid().step(0.0, 20.0, 5.0, True), pid().step(0.0, -20.0, 5.0, True)
    validate("reflex", a)
    assert a["steer"] > 0 > b["steer"] and a["steer"] == pytest.approx(-b["steer"])
    assert a["speed"] == pytest.approx(b["speed"])


def test_pid_saturates_turns_in_place_and_slows_near_food():
    p = pid()
    assert p.step(0.0, 170.0, 5.0, False)["steer"] == 1.0
    r = pid().step(0.0, 60.0, 5.0, False)
    assert r["speed"] == 0.0 and r["confidence"] == 0.0  # misaligned: no forward motion
    far, near = pid().step(0.0, 0.0, 9.0, True)["speed"], pid().step(0.0, 0.0, 1.6, True)["speed"]
    assert far == 1.0 and CFG["decoder"]["pid"]["min_speed"] <= near < far


def test_pid_derivative_damps_and_reset_clears():
    p = pid()
    p.step(0.0, 20.0, 5.0, True)
    closing = p.step(0.1, 10.0, 5.0, True)["steer"]  # error shrinking fast -> D term pulls steer down
    assert closing < pid().step(0.0, 10.0, 5.0, True)["steer"]
    p.reset()
    assert p.step(5.0, 10.0, 5.0, True)["steer"] == pytest.approx(pid().step(0.0, 10.0, 5.0, True)["steer"])


def test_reservoir_deterministic_bounded_and_spectral_radius():
    U = np.random.default_rng(1).standard_normal((50, 12))
    a, b = Reservoir(12, n=60, seed=3), Reservoir(12, n=60, seed=3)
    assert np.allclose(a.run(U), b.run(U))
    assert np.abs(a.run(U)).max() <= 1.0
    assert np.abs(np.linalg.eigvals(a.w)).max() == pytest.approx(0.9)
    assert np.allclose(a.run(U)[:5], a.run(U[:5]))  # run() resets; prefix identical


def test_reservoir_fading_memory():
    U = np.random.default_rng(2).standard_normal((200, 8))
    r = Reservoir(8, n=80, seed=0)
    r.x = np.random.default_rng(5).uniform(-1, 1, 80)  # different initial state
    x_a = np.array([r.step(u) for u in U])
    x_b = Reservoir(8, n=80, seed=0).run(U)
    assert np.abs(x_a[-1] - x_b[-1]).max() < 1e-3  # echo-state property: initial state forgotten


def _synthetic(n_ep=10, T=120, dim=40, seed=0):
    """Fake teacher data: activity is a noisy linear image of a slowly varying bearing/range latent."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, 2))
    cols = {k: [] for k in ("ep", "n", "activity", "steer", "speed", "conf", "visible", "applied_steer")}
    for e in range(n_ep):
        z = np.cumsum(rng.standard_normal((T, 2)) * 0.15, 0)
        z[:, 0] = np.clip(z[:, 0], -1, 1)
        vis = z[:, 1] > -0.2  # linearly decodable visibility
        cols["ep"] += [e] * T
        cols["n"] += list(range(T))
        cols["activity"] += list(z @ A.T * 3 + rng.standard_normal((T, dim)) * 0.3)
        cols["steer"] += list(np.clip(z[:, 0], -1, 1))
        cols["speed"] += list(np.clip(0.5 + 0.3 * z[:, 1], 0, 1))
        cols["conf"] += list(vis.astype(float))
        cols["visible"] += list(vis)
        cols["applied_steer"] += list(rng.uniform(-1, 1, T))
    d = {k: np.array(v) for k, v in cols.items()}
    d["cell_order"] = np.array([f"c{i}" for i in range(dim)])
    return d


def test_prev_applied_steer_shifts_within_episode_and_zeros_at_boundaries():
    from decoder.train_decoder import _prev_applied_steer

    d = {"ep": np.array([0, 0, 0, 1, 1]), "applied_steer": np.array([0.1, 0.2, 0.3, 0.4, 0.5])}
    prev = _prev_applied_steer(d)
    assert prev.tolist() == pytest.approx([0.0, 0.1, 0.2, 0.0, 0.4])


@pytest.mark.parametrize("use_res,use_efference", [(False, False), (True, False), (True, True)])
def test_fit_recovers_signal_and_streaming_decoder_matches_batch(tmp_path, use_res, use_efference):
    from decoder.decoder import ReflexDecoder
    from decoder.train_decoder import _prev_applied_steer, fit

    cfg = {**CFG, "decoder": {**CFG["decoder"], "reservoir": {**CFG["decoder"]["reservoir"], "n": 100}}}
    d = _synthetic()
    w, rep = fit(d, cfg, use_reservoir=use_res, use_efference=use_efference)
    assert rep["steer"]["r2"] > 0.8 and rep["confidence"]["acc"] > rep["confidence"]["baseline"]
    np.savez(tmp_path / "w.npz", **w)
    dec = ReflexDecoder(tmp_path / "w.npz")
    assert dec.use_efference == use_efference
    # streaming decode of one episode == the batch prediction fit() used (same standardisation, reservoir, readout).
    # Feed the SAME previous-applied-steer trace fit() saw, since a real closed loop feeds back its own steer instead.
    m = d["ep"] == 3
    U = (d["activity"][m].astype(float) - w["mean"]) / w["std"]
    if use_efference:
        U = np.hstack([U, _prev_applied_steer(d)[m][:, None]])
    if use_res:
        from decoder.reservoir import Reservoir
        r = Reservoir.from_matrices(w["w_in"].astype(float), w["w"].astype(float), float(w["leak"]))
        phi = np.hstack([U, r.run(U)])
    else:
        phi = U
    want = phi @ w["coef"].T + w["intercept"]
    dec.reset()
    prev = _prev_applied_steer(d)[m]
    for i, a in enumerate(d["activity"][m]):
        if use_efference:
            dec.prev_steer = float(prev[i])  # override the decoder's self-feedback with the trace fit() trained on
        r_ = dec.step({"t": float(i), "cell_order": [str(c) for c in d["cell_order"]], "activity": a.tolist(), "frame_id": i})
        assert r_["steer"] == pytest.approx(float(np.clip(want[i, 0], -1, 1)), abs=1e-6)
    with pytest.raises(ValueError):
        dec.step({"t": 0.0, "cell_order": ["x"], "activity": [0.0], "frame_id": 0})
