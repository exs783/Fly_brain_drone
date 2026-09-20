"""Sim container side: arm/takeoff via Px4Bridge, stream camera frames to the host stack over TCP and take
`setpoint` JSON back. Run inside the flybrain-sim container:  python3 -m sim.server

Wire format, server -> client: [4B big-endian len][JSON header][raw RGB bytes]
  header = {"t","frame_id","w","h","pos":[north,east,up],"yaw_deg","mode"}
Client -> server: newline-delimited setpoint JSON (PLAN §9.5).
"""
import asyncio
import json
import struct

from config import load
from control.px4_bridge.mavsdk_bridge import Px4Bridge
from sim.gz_camera import GzCamera


async def main():
    cfg = load()
    cam, bridge = GzCamera(cfg["sim_link"]["camera_topic"]), Px4Bridge(cfg)
    await bridge.start()
    print("airborne, offboard active", flush=True)

    async def client(reader, writer):
        async def rx():
            async for line in reader:
                try:
                    bridge.set_setpoint(json.loads(line))
                except Exception as e:  # bad client input must not kill the stream
                    print("bad setpoint:", e, flush=True)

        rx_task, last = asyncio.create_task(rx()), 0
        try:
            while not rx_task.done():
                f = cam.latest()
                if f is None or f[0] == last:
                    await asyncio.sleep(0.005)
                    continue
                last, t, rgb = f
                h = json.dumps({"t": t, "frame_id": last, "w": rgb.shape[1], "h": rgb.shape[0],
                                "pos": bridge.pos, "yaw_deg": bridge.yaw_deg, "mode": bridge.mode}).encode()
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
