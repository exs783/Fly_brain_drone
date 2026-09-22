"""Manual validation for PymavlinkBridge against a live PX4 (SITL or real Pixhawk) — not a pytest test, run by hand
like decoder/train_decoder.py collect or eval/run_episodes.py. Needs a fresh SITL container running ONLY sim/sitl.sh
(no sim.server, so MAVSDK never claims the MAVLink port too):

  docker run -d --name fb-mavtest -v $PWD:/work flybrain-sim bash -c 'bash sim/sitl.sh'
  # wait for "Ready for takeoff" in /tmp/px4.log, then inside the container:
  docker exec fb-mavtest python3 control/px4_bridge/pymavlink_smoke.py

Arms, takes off, holds a small forward+yaw setpoint for a few seconds, lands. Prints telemetry throughout so a
human can eyeball that pos/yaw/mode are sane, not just that nothing crashed."""
import asyncio

from config import load
from control.px4_bridge.pymavlink_bridge import PymavlinkBridge


async def main():
    cfg = load()
    b = PymavlinkBridge(cfg)
    print("connecting...")
    await b.start()
    print(f"airborne: pos={b.pos} yaw={b.yaw_deg:.0f} mode={b.mode}")
    for i in range(200):  # ~10 s at 20 Hz setpoint_hz
        b.set_setpoint({"t": i / 20, "type": "velocity", "vx": 0.5, "vy": 0.0, "vz": 0.0,
                        "yaw_rate_dps": 10.0, "frame": "body"})
        if i % 20 == 0:
            print(f"t={i / 20:.1f}s pos={tuple(round(x, 2) for x in b.pos)} yaw={b.yaw_deg:.0f} mode={b.mode}")
        await asyncio.sleep(0.05)
    print("landing...")
    await b.land()
    print("done")


if __name__ == "__main__":
    asyncio.run(main())
