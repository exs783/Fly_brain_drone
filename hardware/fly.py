"""Hardware flight loop (Jetson + Pixhawk): camera -> policy -> PymavlinkBridge, no Gazebo, no ground truth.
  python -m hardware.fly --policy cv --duration 60 --log runs/hw/flight.jsonl [--video runs/hw/flight.mp4]
The policy sees only {"header", "rgb"} (tests/test_deploy_no_truth.py). Exit code 0 only when the run ends normally;
"no_takeoff" and "camera_lost" land the vehicle and exit 2. Stack-side aborts are a second line: PX4's own failsafes
(hardware plan Task 5) are the first."""
import argparse
import asyncio
import json
import sys
import time

from config import load
from sim.client import make_setpoint


def decide(policy, frame, bridge, now, max_age_s):
    """(setpoint, stale). A frame older than max_age_s is never given to the policy: hover instead."""
    frame_id, t, rgb = frame
    if now - t > max_age_s:
        return make_setpoint(), True
    header = {"t": t, "frame_id": frame_id, "w": rgb.shape[1], "h": rgb.shape[0], "pos": list(bridge.pos),
              "yaw_deg": bridge.yaw_deg, "mode": bridge.mode}
    return policy({"header": header, "rgb": rgb}), False


async def fly(policy, camera, bridge, cfg, log_path=None, duration_s=60.0, video_path=None):
    h, loop = cfg["hardware"], asyncio.get_running_loop()
    getattr(policy, "reset", lambda: None)()
    log = open(log_path, "w") if log_path else None
    video, result = None, "ok"
    try:
        await bridge.start()
        if bridge.pos[2] < h["takeoff_min_frac"] * cfg["bridge"]["takeoff_alt_m"]:
            print("no takeoff: height", bridge.pos[2], flush=True)
            return "no_takeoff"
        end = last_fresh = time.monotonic()
        end += duration_s
        while time.monotonic() < end:
            frame = await loop.run_in_executor(None, camera.read, h["frame_max_age_s"])  # blocking calls stay off the loop
            if frame is None:  # so the bridge's 20 Hz stream and telemetry keep running
                sp, stale = make_setpoint(), True
            else:
                sp, stale = await loop.run_in_executor(None, decide, policy, frame, bridge, time.monotonic(), h["frame_max_age_s"])
            now = time.monotonic()
            last_fresh = now if not stale else last_fresh
            if now - last_fresh > h["camera_lost_s"]:
                print("camera lost, landing", flush=True)
                result = "camera_lost"
                break
            bridge.set_setpoint(sp)
            if log:
                log.write(json.dumps({"t": now, "frame_id": frame[0] if frame else None, "pos": list(bridge.pos),
                                      "yaw_deg": bridge.yaw_deg, "mode": bridge.mode, "vx": sp["vx"], "vy": sp["vy"],
                                      "vz": sp["vz"], "yaw_rate_dps": sp["yaw_rate_dps"], "stale": stale,
                                      "latency_ms": round(1000 * (now - frame[1]), 1) if frame else None}) + "\n")
            if video_path and frame:
                import cv2

                if video is None:
                    rgb = frame[2]
                    video = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (rgb.shape[1], rgb.shape[0]))
                video.write(cv2.cvtColor(frame[2], cv2.COLOR_RGB2BGR))
        return result
    finally:
        if log:
            log.close()
        if video:
            video.release()
        try:  # always: a start() that raised may have left the vehicle armed and climbing
            await bridge.land()
        except Exception as e:  # must not mask the error that got us here
            print("land failed:", repr(e), flush=True)


def main():
    from eval.policies import POLICIES
    from hardware.camera import Camera, FakeCamera

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="cv", choices=["cv", "decoder", "stack", "stack_yolo"])  # teacher/oracle need sim truth
    ap.add_argument("--duration", type=float, default=60.0, help="wall seconds after takeoff")
    ap.add_argument("--bridge", default="pymavlink", choices=["pymavlink", "mavsdk"], help="mavsdk: the SITL-proven bridge, sim only")
    ap.add_argument("--log")
    ap.add_argument("--video")
    ap.add_argument("--replay", help="npz with `frames` (N,H,W,3 RGB): replay through FakeCamera instead of a real camera (SITL)")
    a = ap.parse_args()
    cfg = load()
    if a.replay:
        import numpy as np
        cam = FakeCamera(np.load(a.replay)["frames"], hz=cfg["rates"]["setpoint_hz"])
    else:
        cam = Camera(cfg)
    if a.bridge == "mavsdk":
        from control.px4_bridge.mavsdk_bridge import Px4Bridge as Bridge
    else:
        from control.px4_bridge.pymavlink_bridge import PymavlinkBridge as Bridge
    result = asyncio.run(fly(POLICIES[a.policy](cfg), cam, Bridge(cfg), cfg, a.log, a.duration, a.video))
    print("result:", result)
    sys.exit(0 if result == "ok" else 2)


if __name__ == "__main__":
    main()
