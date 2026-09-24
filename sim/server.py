"""Sim container side: arm/takeoff via Px4Bridge, stream camera frames to the host stack over TCP and take
`setpoint` JSON back. Run inside the flybrain-sim container:  python3 -m sim.server

Wire format, server -> client: [4B big-endian len][JSON header][raw RGB bytes]
  header = {"t","frame_id","w","h","pos":[north,east,up],"yaw_deg","mode","truth":[east,north,up],"food":[x,y]}
  pos/yaw_deg: PX4 estimate. truth/food: Gazebo ground truth (world frame, x=east y=north); for scripting/eval only.
Client -> server: newline-delimited JSON: a setpoint (PLAN §9.5), {"cmd": "set_food", "x":..., "y":...}, or (mission)
{"cmd": "takeoff"} / {"cmd": "land"}. FB_GROUND_START=1 leaves the vehicle on the ground until "takeoff"; default is to
take off at start, as every non-mission run expects.
"""
import asyncio
import json
import os
import struct

from config import load
from control.px4_bridge.mavsdk_bridge import Px4Bridge
from sim.gz_camera import GzCamera
from sim.gz_world import GzWorld


async def main():
    cfg = load()
    cam, bridge, world = GzCamera(cfg["sim_link"]["camera_topic"]), Px4Bridge(cfg), GzWorld()
    ground, flight = bool(os.environ.get("FB_GROUND_START")), []  # flight: the bridge.start() task once a client asks for takeoff
    if ground:
        print("on the ground, waiting for a takeoff command", flush=True)
    else:
        await bridge.start()
        print("airborne, offboard active", flush=True)

    async def client(reader, writer):
        async def rx():
            async for line in reader:
                try:
                    msg = json.loads(line)
                    if msg.get("cmd") == "set_food":
                        await asyncio.get_running_loop().run_in_executor(None, world.set_food, msg["x"], msg["y"])
                    elif msg.get("cmd") == "takeoff":
                        if ground and not flight:
                            flight.append(asyncio.create_task(bridge.start()))
                    elif msg.get("cmd") == "land":
                        if not ground or (flight and flight[0].done()):
                            await bridge.land()
                    else:
                        bridge.set_setpoint(msg)
                except Exception as e:  # bad client input must not kill the stream
                    print("bad message:", e, flush=True)

        rx_task, last = asyncio.create_task(rx()), 0
        try:
            while not rx_task.done():
                f = cam.latest()
                if f is None or f[0] == last:
                    await asyncio.sleep(0.005)
                    continue
                last, t, rgb = f
                h = json.dumps({"t": t, "frame_id": last, "w": rgb.shape[1], "h": rgb.shape[0],
                                "pos": bridge.pos, "yaw_deg": bridge.yaw_deg, "mode": bridge.mode,
                                "truth": world.truth(), "food": world.food}).encode()
                writer.write(struct.pack(">I", len(h)) + h + rgb.tobytes())
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            rx_task.cancel()
            writer.close()

    server = await asyncio.start_server(client, "0.0.0.0", cfg["sim_link"]["port"])
    async with server:
        await server.serve_forever()


asyncio.run(main())
