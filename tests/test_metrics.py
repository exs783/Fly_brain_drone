import pytest

from eval.metrics import EpisodeMetrics

OBS = [{"x": 5.0, "y": 0.0, "r": 1.0, "h": 3.0}]


def run(traj, food=(10.0, 0.0), obstacles=(), R=1.5, T=60):
    m = EpisodeMetrics(list(obstacles), R, T)
    for t, pos in traj:
        if m.update(t, pos, food):
            break
    return m.result()


def test_success_time_and_path():
    r = run([(t, (float(t), 0.0, 2.0)) for t in range(12)])  # 1 m/s east toward food at x=10, R=1.5 -> x>=8.5
    assert r["success"] and r["time_to_food_s"] == 9  # first sample with x=9
    assert r["path_length_m"] == pytest.approx(9.0)
    assert r["collisions"] == 0 and r["final_dist_m"] == pytest.approx(1.0)


def test_timeout_is_failure():
    r = run([(t, (0.0, 0.0, 2.0)) for t in range(0, 100, 10)], T=60)
    assert not r["success"] and r["time_to_food_s"] is None and r["duration_s"] == 60
    assert r["min_dist_m"] == 10.0


def test_collision_counts_entries_not_samples():
    inside = [(t, (5.0, 0.0, 1.0)) for t in range(3)]  # sits in the obstacle for 3 samples -> 1 collision
    out = [(3, (0.0, 0.0, 1.0))]
    again = [(4, (5.0, 0.5, 1.0))]                      # re-enters -> 2nd
    assert run(inside + out + again, obstacles=OBS)["collisions"] == 2


def test_flying_over_or_around_is_not_a_collision():
    over = [(0, (5.0, 0.0, 5.0))]  # above top + margin
    beside = [(1, (5.0, 2.0, 1.0))]  # outside r + drone radius
    assert run(over + beside, obstacles=OBS)["collisions"] == 0


def test_sensor_jitter_does_not_inflate_path():
    jitter = [(t, (0.003 * (-1) ** t, 0.0, 2.0)) for t in range(200)]  # 6 mm back-and-forth, no real motion
    assert run(jitter, T=1000)["path_length_m"] == 0.0
