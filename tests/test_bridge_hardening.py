"""PymavlinkBridge safety behaviour against a fake MAVLink connection. Hardware migration plan, Task 4."""
import asyncio
import math
from types import SimpleNamespace

import pytest
from pymavlink import mavutil

from config import load
from control.px4_bridge import pymavlink_bridge as pb
from control.px4_bridge.pymavlink_bridge import PymavlinkBridge

M = mavutil.mavlink
ARM, LAND = M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_CMD_NAV_LAND
PREARM = M.MAV_SYS_STATUS_PREARM_CHECK  # SYS_STATUS health bit: PX4's own "all pre-arm checks pass" (what QGC shows as Ready)
GOOD_EST = 1 | 2 | 16 | 32  # attitude, horizontal velocity, horizontal position (abs), vertical position (abs)


class FakeConn:
    def __init__(self):
        self.target_system, self.commands, self.velocities = 1, [], []
        self.mav = SimpleNamespace(command_long_send=lambda sys, comp, cmd, *a: self.commands.append(cmd),
                                   set_position_target_local_ned_send=lambda *a: self.velocities.append(a))


def msg(kind, **f):
    return SimpleNamespace(get_type=lambda: kind, **f)


def healthy(b, now=100.0):
    """Feed the bridge a good outdoor state: fresh telemetry, EKF ok, GPS 3D fix with 12 satellites."""
    b._handle(msg("LOCAL_POSITION_NED", x=0.0, y=0.0), now)
    b._handle(msg("GLOBAL_POSITION_INT", relative_alt=0), now)
    b._handle(msg("ESTIMATOR_STATUS", flags=GOOD_EST), now)
    b._handle(msg("GPS_RAW_INT", fix_type=3, satellites_visible=12), now)
    b._handle(msg("SYS_STATUS", onboard_control_sensors_health=PREARM), now)


def bridge():
    b = PymavlinkBridge(load())
    b._conn = FakeConn()
    return b


def test_land_before_start_does_not_raise():
    b = PymavlinkBridge(load())  # never connected: nothing to land, must not raise AttributeError
    asyncio.run(b.land())


def test_land_after_failed_start_still_sends_the_land_command():
    b = bridge()  # connected, but start() died before creating its tasks
    asyncio.run(b.land())
    assert LAND in b._conn.commands


def test_preflight_needs_telemetry_first():
    ok, why = bridge().preflight_ok(now=100.0)
    assert not ok and "telemetry" in why


def test_preflight_passes_when_everything_is_good():
    b = bridge()
    healthy(b)
    assert b.preflight_ok(now=100.5) == (True, "ok")


@pytest.mark.parametrize("bad,word", [
    (lambda b: b._handle(msg("LOCAL_POSITION_NED", x=math.nan, y=0.0), 100.0), "position"),
    (lambda b: b._handle(msg("ESTIMATOR_STATUS", flags=GOOD_EST & ~16), 100.0), "estimator"),
    (lambda b: b._handle(msg("GPS_RAW_INT", fix_type=2, satellites_visible=12), 100.0), "GPS"),
    (lambda b: b._handle(msg("GPS_RAW_INT", fix_type=3, satellites_visible=5), 100.0), "satellites"),
    (lambda b: b._handle(msg("SYS_STATUS", onboard_control_sensors_health=0), 100.0), "pre-arm"),
])
def test_preflight_refuses_each_bad_condition(bad, word):
    b = bridge()
    healthy(b)
    bad(b)
    ok, why = b.preflight_ok(now=100.5)
    assert not ok and word in why


def test_preflight_refuses_stale_telemetry():
    b = bridge()
    healthy(b, now=100.0)
    ok, why = b.preflight_ok(now=110.0)  # link went quiet 10 s ago
    assert not ok and "telemetry" in why


def test_start_never_arms_when_preflight_stays_bad():
    b = bridge()  # no telemetry at all
    with pytest.raises(RuntimeError, match="preflight"):
        asyncio.run(b._wait_preflight(timeout_s=0.3))
    assert ARM not in b._conn.commands


def test_serial_link_gets_its_baud(monkeypatch):
    seen = {}
    monkeypatch.setattr(pb.mavutil, "mavlink_connection", lambda addr, **kw: seen.update(addr=addr, **kw) or FakeConn())
    b = PymavlinkBridge({**load(), "bridge": {**load()["bridge"], "mavlink_address": "/dev/ttyTHS1", "mavlink_baud": 921600}})
    b._open()
    assert seen == {"addr": "/dev/ttyTHS1", "baud": 921600}


class Clock:
    def __init__(self, monkeypatch, t=1000.0):
        self.t = t
        monkeypatch.setattr(pb.time, "monotonic", lambda: self.t)


def test_watchdog_hovers_then_lands_when_setpoints_stop(monkeypatch):
    clk, b = Clock(monkeypatch), bridge()
    b._stream_t0 = clk.t
    b.set_setpoint({"t": 0, "type": "velocity", "vx": 0.8, "vy": 0.0, "vz": 0.0, "yaw_rate_dps": 10.0, "frame": "body"})
    assert b._stream_once() == "setpoint" and b._conn.velocities[-1][8] == pytest.approx(0.8)  # vx field
    clk.t += 1.0  # stale (> setpoint_timeout_s 0.5): hover, vx 0
    assert b._stream_once() == "hover" and b._conn.velocities[-1][8] == 0
    assert LAND not in b._conn.commands
    clk.t += 3.0  # > setpoint_land_after_s
    assert b._stream_once() == "land" and b._conn.commands.count(LAND) == 1
    n = len(b._conn.velocities)
    assert b._stream_once() == "landing"  # land sent once; no more OFFBOARD velocity, no repeated land
    assert len(b._conn.velocities) == n and b._conn.commands.count(LAND) == 1


def test_watchdog_lands_if_no_setpoint_ever_arrives(monkeypatch):
    clk, b = Clock(monkeypatch), bridge()
    b._stream_t0 = clk.t
    clk.t += 4.0
    assert b._stream_once() == "land"
