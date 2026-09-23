"""Hardware flight loop (hardware/camera.py, hardware/fly.py) against fakes. Hardware migration plan, Task 2."""
import asyncio
import json
import time

import numpy as np
import pytest

from config import load
from eval.policies import POLICIES
from hardware.camera import FakeCamera, prep
from hardware.fly import decide, fly

CMD = ("vx", "vy", "vz", "yaw_rate_dps")


def blob_frame(cx=120, r=12):
    f = np.full((120, 160, 3), 100, np.uint8)
    yy, xx = np.mgrid[:120, :160]
    f[(xx - cx) ** 2 + (yy - 60) ** 2 < r * r] = (255, 217, 0)
    return f


class FakeBridge:
    def __init__(self, alt=2.0):
        self.pos, self.yaw_deg, self.mode = (0.0, 0.0, alt), 0.0, "OFFBOARD"
        self.sent, self.started, self.landed = [], False, False

    async def start(self):
        self.started = True

    def set_setpoint(self, sp):
        self.sent.append(sp)

    async def land(self):
        self.landed = True


def run_fly(policy, frames, bridge, tmp_path, hz=500.0, stall_after=None, duration_s=5.0, **kw):
    cfg = load()
    cam = FakeCamera(frames, hz=hz, stall_after=stall_after)
    log = tmp_path / "log.jsonl"
    result = asyncio.run(fly(policy, cam, bridge, cfg, log_path=log, duration_s=duration_s, **kw))
    return result, [json.loads(line) for line in log.read_text().splitlines()]


def test_prep_flips_bgr_to_rgb_and_resizes():
    bgr = np.zeros((480, 640, 3), np.uint8)
    bgr[..., 2] = 255  # pure red in OpenCV's BGR order
    out = prep(bgr)
    assert out.shape == (120, 160, 3) and out.dtype == np.uint8
    assert tuple(out[60, 80]) == (255, 0, 0)


def test_fake_camera_stalls_then_times_out():
    cam = FakeCamera([blob_frame()] * 5, hz=500.0, stall_after=2)
    assert cam.read(0.05) is not None and cam.read(0.05) is not None
    assert cam.read(0.05) is None


def test_decide_holds_on_stale_frame_without_calling_policy():
    called = []
    now = time.monotonic()
    sp, stale = decide(lambda ctx: called.append(ctx), (1, now - 0.5, blob_frame()), FakeBridge(), now, 0.2)
    assert stale and not called and [sp[k] for k in CMD] == [0.0] * 4


def test_decide_gives_policy_only_header_and_rgb():
    seen = []
    now = time.monotonic()
    decide(lambda ctx: seen.append(ctx) or {"vx": 0}, (7, now, blob_frame()), FakeBridge(), now, 0.2)
    ctx = seen[0]
    assert set(ctx) == {"header", "rgb"}
    assert {"t", "frame_id", "pos", "yaw_deg", "mode"} <= set(ctx["header"])


def test_fly_streams_setpoints_logs_and_lands(tmp_path):
    bridge = FakeBridge()
    policy = POLICIES["cv"](load())
    result, rows = run_fly(policy, [blob_frame()] * 2000, bridge, tmp_path, duration_s=0.1)  # ends on duration, camera never stalls
    assert result == "ok" and bridge.started and bridge.landed
    assert len(bridge.sent) == len(rows) >= 5
    assert {"t", "frame_id", "pos", "mode", "vx", "yaw_rate_dps", "latency_ms", "stale"} <= set(rows[0])
    assert bridge.sent[0]["vx"] > 0 or bridge.sent[0]["yaw_rate_dps"] != 0  # cv sees the blob and acts


def test_fly_aborts_and_lands_when_camera_dies(tmp_path):
    bridge = FakeBridge()
    result, rows = run_fly(POLICIES["cv"](load()), [blob_frame()] * 50, bridge, tmp_path, stall_after=3)
    assert result == "camera_lost" and bridge.landed
    assert all(r["stale"] for r in rows[3:])


def test_fly_reports_no_takeoff_and_lands(tmp_path):
    bridge = FakeBridge(alt=0.0)  # bridge.start() returned but the vehicle never climbed
    result, _ = run_fly(POLICIES["cv"](load()), [blob_frame()] * 5, bridge, tmp_path)
    assert result == "no_takeoff" and bridge.landed and not bridge.sent


def test_fly_lands_when_policy_raises(tmp_path):
    def boom(ctx):
        raise RuntimeError("policy exploded")

    bridge = FakeBridge()
    with pytest.raises(RuntimeError):
        run_fly(boom, [blob_frame()] * 3, bridge, tmp_path)
    assert bridge.landed


def test_fly_still_tries_to_land_when_start_fails(tmp_path):
    class FailingStart(FakeBridge):
        async def start(self):
            raise RuntimeError("PX4 would not arm and climb")  # may already be armed and mid-climb

    bridge = FailingStart()
    with pytest.raises(RuntimeError, match="would not arm"):
        run_fly(POLICIES["cv"](load()), [blob_frame()] * 3, bridge, tmp_path)
    assert bridge.landed


def test_failed_land_does_not_mask_the_original_error(tmp_path):
    class BadLand(FakeBridge):
        async def land(self):
            raise AttributeError("_task")  # PymavlinkBridge.land() before start() finished

    with pytest.raises(RuntimeError, match="policy exploded"):
        run_fly(lambda ctx: (_ for _ in ()).throw(RuntimeError("policy exploded")), [blob_frame()] * 3, BadLand(), tmp_path)


def test_fake_camera_paces_from_first_read_not_from_construction():
    cam = FakeCamera([blob_frame()] * 6, hz=50.0)
    time.sleep(0.3)  # e.g. the vehicle spends a while arming before the loop starts reading
    stamps = [cam.read(0.5)[1] for _ in range(4)]
    gaps = np.diff(stamps)
    assert gaps.min() >= 0.015  # 20 ms nominal; catch-up bursting would give ~0
