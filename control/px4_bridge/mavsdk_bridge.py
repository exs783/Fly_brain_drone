"""PX4 bridge (PLAN §9.5): the only module that knows MAVLink/PX4. Takes `setpoint` JSON, streams
OFFBOARD body-velocity at a fixed rate. Schema frame is z-UP; PX4 body frame is FRD (z down), converted here.
No fresh setpoint within bridge.setpoint_timeout_s -> zero velocity (hover), so the stream never stalls.
Height hold: PX4 velocity-only offboard does not lock altitude (drifted from 2 m to 12 m in SITL), so when vz == 0
the bridge latches the current height and P-controls back to it; a non-zero vz is passed through."""
import asyncio
import time

from mavsdk import System
from mavsdk.offboard import VelocityBodyYawspeed

from config import validate


class Px4Bridge:
    def __init__(self, cfg):
        self.c, self.hz = cfg["bridge"], cfg["rates"]["setpoint_hz"]
        self.drone = System()
        self.pos = (0.0, 0.0, 0.0)  # north, east (local), up (m above home)
        self.yaw_deg = 0.0
        self.mode = "?"
        self._sp, self._sp_at = None, 0.0
        self._alt_target = None

    def set_setpoint(self, sp):
        self._sp, self._sp_at = validate("setpoint", sp), time.monotonic()

    async def start(self):
        d = self.drone
        await d.connect(system_address=self.c["mavsdk_address"])
        async for s in d.core.connection_state():
            if s.is_connected:
                break
        async for h in d.telemetry.health():
            if h.is_global_position_ok and h.is_home_position_ok:
                break
        asyncio.create_task(self._telemetry())
        await d.action.set_takeoff_altitude(self.c["takeoff_alt_m"])
        await d.action.arm()
        await d.action.takeoff()
        while self.pos[2] < self.c["takeoff_alt_m"] - 0.3:
            await asyncio.sleep(0.2)
        await d.offboard.set_velocity_body(VelocityBodyYawspeed(0, 0, 0, 0))  # OFFBOARD needs a setpoint first
        await d.offboard.start()
        self._task = asyncio.create_task(self._stream())

    async def _telemetry(self):
        # north/east from the local estimate; height from relative_altitude_m. NOT -down_m: in SITL the local z
        # carries a 1-2 m origin offset, so "up >= takeoff alt" was true on the ground.
        async def pos():
            async for p in self.drone.telemetry.position_velocity_ned():
                self.pos = (p.position.north_m, p.position.east_m, self.pos[2])

        async def alt():
            async for p in self.drone.telemetry.position():
                self.pos = (self.pos[0], self.pos[1], p.relative_altitude_m)

        async def head():
            async for h in self.drone.telemetry.heading():
                self.yaw_deg = h.heading_deg
        async def mode():
            async for m in self.drone.telemetry.flight_mode():
                self.mode = m.name
        await asyncio.gather(pos(), alt(), head(), mode())

    def _vz_down(self, vz_up):
        """z command (down-positive, m/s): passthrough while climbing/descending, else P-hold on the latched height."""
        c = self.c
        if abs(vz_up) > 1e-3 or self._alt_target is None:
            self._alt_target = self.pos[2]
            return -vz_up
        return -max(-c["max_climb"], min(c["max_climb"], c["alt_kp"] * (self._alt_target - self.pos[2])))

    async def _stream(self):
        while True:
            sp = self._sp if time.monotonic() - self._sp_at <= self.c["setpoint_timeout_s"] else None
            v = (sp["vx"], sp["vy"], self._vz_down(sp["vz"]), sp["yaw_rate_dps"]) if sp else (0, 0, self._vz_down(0.0), 0)
            await self.drone.offboard.set_velocity_body(VelocityBodyYawspeed(*v))
            await asyncio.sleep(1 / self.hz)

    async def land(self):
        self._task.cancel()
        await self.drone.offboard.stop()
        await self.drone.action.land()
