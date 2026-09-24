"""Host side of the sim link (see sim/server.py). Background thread keeps the newest frame."""
import json
import os
import socket
import struct
import threading
import time

import numpy as np

from config import validate


def make_setpoint(vx=0.0, yaw_rate_dps=0.0, vz=0.0, vy=0.0):
    """Validated body-frame velocity setpoint (PLAN §9.5): x fwd, y right, z up, yaw + = right."""
    return validate("setpoint", {"t": time.time(), "type": "velocity", "vx": float(vx), "vy": float(vy),
                                 "vz": float(vz), "yaw_rate_dps": float(yaw_rate_dps), "frame": "body"})


def _recvn(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("sim server closed")
        buf += chunk
    return bytes(buf)


class SimClient:
    def __init__(self, host="localhost", port=None):
        port = port or int(os.environ.get("FB_SIM_PORT", 5555))  # instance N listens on 5554+N (sim/up.sh)
        self.s = socket.create_connection((host, port))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._cv, self._latest, self.error = threading.Condition(), None, None
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        try:
            while True:
                head = json.loads(_recvn(self.s, struct.unpack(">I", _recvn(self.s, 4))[0]))
                rgb = np.frombuffer(_recvn(self.s, head["w"] * head["h"] * 3), np.uint8).reshape(head["h"], head["w"], 3)
                with self._cv:
                    self._latest = (head, rgb)
                    self._cv.notify_all()
        except Exception as e:
            with self._cv:
                self.error = e
                self._cv.notify_all()

    def next_frame(self, after_id=-1, timeout=10.0):
        """Block until a frame newer than after_id arrives. Returns (header, rgb)."""
        with self._cv:
            if not self._cv.wait_for(lambda: self.error or (self._latest and self._latest[0]["frame_id"] > after_id), timeout):
                raise TimeoutError("no frame")
            if self.error and not (self._latest and self._latest[0]["frame_id"] > after_id):
                raise self.error
            return self._latest

    def latest(self):
        with self._cv:
            return self._latest

    def send_setpoint(self, sp):
        self.s.sendall(json.dumps(sp).encode() + b"\n")

    def set_food(self, x, y):
        """Move the food (world frame, x=east y=north). Confirmed once frame headers report the new position."""
        self.s.sendall(json.dumps({"cmd": "set_food", "x": x, "y": y}).encode() + b"\n")

    def takeoff(self):
        """Ground-start sim (FB_GROUND_START=1): arm, climb and enter OFFBOARD. The stream keeps going meanwhile."""
        self.s.sendall(b'{"cmd": "takeoff"}\n')

    def land(self):
        self.s.sendall(b'{"cmd": "land"}\n')
