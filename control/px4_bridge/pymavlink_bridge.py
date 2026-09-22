"""PX4 bridge (PLAN §9.5), pymavlink variant: drop-in replacement for Px4Bridge (mavsdk_bridge.py) — same
constructor, set_setpoint(sp)/start()/land(), and .pos/.yaw_deg/.mode attributes, so upstream code (arbiter,
policies, eval loop) does not change. Chosen for hardware (Pixhawk 6X + QGroundControl) to drop the MAVSDK/gRPC
dependency in favor of raw MAVLink, which QGroundControl and every PX4 tool speak natively.

pymavlink itself is blocking; recv_match(blocking=False) is polled from an asyncio loop instead of a thread, so
the class stays a straightforward async drop-in like the MAVSDK bridge.

Height hold and the body-frame setpoint semantics mirror mavsdk_bridge.py exactly (see its docstring); only the
wire protocol differs.

Validated against PX4 SITL's raw MAVLink port (control/px4_bridge/pymavlink_smoke.py), NOT against real hardware
(F3 HITL). This surfaced and fixed three real bugs: (1) the connection's target_component from the first heartbeat
can be a component-0 broadcast, not the autopilot's own, which silently drops addressed commands --
MAV_COMP_ID_AUTOPILOT1 is hardcoded instead; (2) LOCAL_POSITION_NED.z carries the same 1-2 m SITL origin offset
mavsdk_bridge.py's own docstring warns about, so altitude comes from GLOBAL_POSITION_INT.relative_alt instead;
(3) arming right after connecting raced PX4's EKF convergence and could hang forever on a silent auto-disarm --
_arm_and_takeoff() now retries the whole arm+takeoff+climb sequence under a bounded timeout instead.

NOT yet confirmed end-to-end: a clean climb into a stable OFFBOARD velocity-hold. This SITL airframe logs
"Compass Sensor 0 missing" and its EKF is noisy enough that different preflight checks (yaw estimate, roll
attitude, vertical velocity) trip on different runs, sometimes exhausting all 10 arm retries. Whether that is a
property of this specific minimal sim model or something the bridge itself needs to handle better is open --
resolve at F3 HITL against the real Pixhawk 6X (real compass), not by further tuning against this airframe."""
import asyncio
import time

from pymavlink import mavutil

from config import validate

# SET_POSITION_TARGET_LOCAL_NED type_mask bits (MAVLink POSITION_TARGET_TYPEMASK): ignore everything except
# body-frame velocity + yaw rate.
_IGNORE_POS = 0b0000_0000_0111  # px, py, pz
_IGNORE_ACC = 0b0001_1100_0000  # afx, afy, afz
_IGNORE_YAW = 0b0100_0000_0000  # yaw (not yaw_rate)
_TYPE_MASK_VELOCITY_YAWRATE = _IGNORE_POS | _IGNORE_ACC | _IGNORE_YAW

# PX4's MAVLink custom main mode for OFFBOARD (PX4 firmware mavlink/mavlink_main.h numbering).
_PX4_CUSTOM_MAIN_MODE_OFFBOARD = 6


class PymavlinkBridge:
    def __init__(self, cfg):
        self.c, self.hz = cfg["bridge"], cfg["rates"]["setpoint_hz"]
        self.pos = (0.0, 0.0, 0.0)  # north, east (local), up (m above home)
        self.yaw_deg = 0.0
        self.mode = "?"
        self.armed = False
        self._sp, self._sp_at = None, 0.0
        self._alt_target = None
        self._conn = None
        self._sys, self._comp = 1, mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1

    def set_setpoint(self, sp):
        self._sp, self._sp_at = validate("setpoint", sp), time.monotonic()

    async def start(self):
        loop = asyncio.get_running_loop()
        self._conn = mavutil.mavlink_connection(self.c["mavlink_address"])
        await loop.run_in_executor(None, self._conn.wait_heartbeat)
        self._sys = self._conn.target_system  # NOT target_component: PX4 SITL's first heartbeat on this port can be a
        # component-0 (broadcast) heartbeat, not the autopilot's own -- addressing commands to it silently drops them
        # (no ACK, arm/takeoff never happen, so the altitude-wait loop hangs forever). MAV_COMP_ID_AUTOPILOT1 is correct.
        self._task_telem = asyncio.create_task(self._telemetry())
        await self._arm_and_takeoff()
        for _ in range(20):  # PX4 requires an established setpoint stream (not one message) before OFFBOARD is accepted
            self._send_velocity_body(0, 0, 0, 0)
            await asyncio.sleep(1 / self.hz)
        self._set_mode_offboard()
        self._task = asyncio.create_task(self._stream())

    async def _arm_and_takeoff(self, attempts=10, per_attempt_timeout_s=15.0):
        """Arming right after connecting races PX4's preflight checks (EKF yaw/velocity estimates still settling):
        PX4 ACKs the arm command, then auto-disarms ~1 s later on "Preflight Fail: ..." (a different check trips
        each run -- yaw estimate, vertical velocity unstable -- so this is flaky startup timing, not one fixable
        race). No MAVLink telemetry field reliably distinguishes "about to auto-disarm" from "armed for good"
        (checked HEARTBEAT.system_status and ESTIMATOR_STATUS.flags; both looked fine before the auto-disarm), and
        the disarm can land either just before or just after a short settle check -- so this retries the whole
        arm+takeoff+climb sequence under a bounded timeout, not just the arm step: a disarm discovered mid-climb
        needs the same "try again" as one caught right after arming. ponytail: no exponential backoff / jitter;
        add one if this flakes past ~2 retries on the real Pixhawk 6X at F3 HITL."""
        for attempt in range(attempts):
            try:
                await asyncio.wait_for(self._try_arm_and_takeoff(), timeout=per_attempt_timeout_s)
                return
            except asyncio.TimeoutError:
                pass  # armed but never climbed (disarmed mid-wait), or never armed at all -- either way, retry
            await asyncio.sleep(2.0)
        raise RuntimeError(f"PX4 would not arm and climb after {attempts} attempts (mode={self.mode})")

    async def _try_arm_and_takeoff(self):
        self._arm(True)
        await asyncio.sleep(1.5)
        while not self.armed:  # no timeout: the outer wait_for bounds this
            await asyncio.sleep(0.2)
        self._takeoff(self.c["takeoff_alt_m"])
        while self.pos[2] < self.c["takeoff_alt_m"] - 0.3:
            if not self.armed:  # auto-disarmed mid-climb -- stop waiting on an altitude that will never come
                raise asyncio.TimeoutError("disarmed during climb")
            await asyncio.sleep(0.2)

    def _arm(self, do_arm):
        self._conn.mav.command_long_send(self._sys, self._comp, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                         1 if do_arm else 0, 0, 0, 0, 0, 0, 0)

    def _takeoff(self, alt_m):
        self._conn.mav.command_long_send(self._sys, self._comp, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0,
                                         0, 0, 0, 0, 0, 0, alt_m)

    def _set_mode_offboard(self):
        self._conn.mav.command_long_send(self._sys, self._comp, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                         mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                         _PX4_CUSTOM_MAIN_MODE_OFFBOARD, 0, 0, 0, 0, 0)

    async def _telemetry(self):
        # north/east from LOCAL_POSITION_NED; height from GLOBAL_POSITION_INT.relative_alt, NOT -LOCAL_POSITION_NED.z:
        # in SITL the local z carries a 1-2 m origin offset (same quirk mavsdk_bridge.py works around the same way),
        # so "up >= takeoff alt" was true on the ground and the mode never actually reached OFFBOARD before landing.
        while True:
            msg = self._conn.recv_match(type=["LOCAL_POSITION_NED", "GLOBAL_POSITION_INT", "ATTITUDE", "HEARTBEAT"], blocking=False)
            if msg is None:
                await asyncio.sleep(0.01)
                continue
            t = msg.get_type()
            if t == "LOCAL_POSITION_NED":
                self.pos = (msg.x, msg.y, self.pos[2])
            elif t == "GLOBAL_POSITION_INT":
                self.pos = (self.pos[0], self.pos[1], msg.relative_alt / 1000.0)
            elif t == "ATTITUDE":
                self.yaw_deg = (msg.yaw * 180.0 / 3.141592653589793) % 360.0
            elif t == "HEARTBEAT":
                self.mode = mavutil.mode_string_v10(msg)
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def _vz_down(self, vz_up):
        """Same height-hold P-controller as mavsdk_bridge.py: passthrough while climbing/descending, else
        P-hold on the latched height (PX4 velocity-only offboard does not lock altitude on its own)."""
        c = self.c
        if abs(vz_up) > 1e-3 or self._alt_target is None:
            self._alt_target = self.pos[2]
            return -vz_up
        return -max(-c["max_climb"], min(c["max_climb"], c["alt_kp"] * (self._alt_target - self.pos[2])))

    def _send_velocity_body(self, vx, vy, vz_down, yaw_rate_dps):
        self._conn.mav.set_position_target_local_ned_send(
            int(time.monotonic() * 1000) & 0xFFFFFFFF, self._sys, self._comp,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED, _TYPE_MASK_VELOCITY_YAWRATE,
            0, 0, 0, vx, vy, vz_down, 0, 0, 0, 0, yaw_rate_dps * 3.141592653589793 / 180.0)

    async def _stream(self):
        while True:
            sp = self._sp if time.monotonic() - self._sp_at <= self.c["setpoint_timeout_s"] else None
            if sp:
                self._send_velocity_body(sp["vx"], sp["vy"], self._vz_down(sp["vz"]), sp["yaw_rate_dps"])
            else:
                self._send_velocity_body(0, 0, self._vz_down(0.0), 0)
            await asyncio.sleep(1 / self.hz)

    async def land(self):
        self._task.cancel()
        self._task_telem.cancel()
        self._conn.mav.command_long_send(self._sys, self._comp, mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
