"""Gazebo ground truth + world edits via gz-transport (runs in the sim container).
Heading truth is deliberately not here: subscribing to the 250 Hz IMU starved the server (pure-python protobuf
parsing, "User callback queue slow") and stalled frames; PX4's heading is within ~1 deg of the IMU's anyway."""
import math
import threading

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.navsat_pb2 import NavSat
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

LAT0, LON0 = 47.397971057728974, 8.546163739800146  # <spherical_coordinates> in sim/worlds/food.sdf
_PHI = math.radians(LAT0)
M_PER_DEG_LAT = 111132.92 - 559.82 * math.cos(2 * _PHI) + 1.175 * math.cos(4 * _PHI)
M_PER_DEG_LON = 111412.84 * math.cos(_PHI) - 93.5 * math.cos(3 * _PHI)
FOOD_Z = 0.4  # sphere radius; it rests on the ground


class GzWorld:
    def __init__(self, world="food", model="x500_mono_cam_0", food=(8.0, 0.0)):
        self.world, self.food, self._t, self._lock = world, tuple(food), None, threading.Lock()
        self._node = Node()
        topic = f"/world/{world}/model/{model}/link/base_link/sensor/navsat_sensor/navsat"
        if not self._node.subscribe(NavSat, topic, self._cb):
            raise RuntimeError(f"cannot subscribe to {topic}")

    def _cb(self, m):
        with self._lock:
            self._t = ((m.longitude_deg - LON0) * M_PER_DEG_LON, (m.latitude_deg - LAT0) * M_PER_DEG_LAT, m.altitude)

    def truth(self):
        """(east, north, up) m of the drone in the world frame (gz x=east, y=north), from the simulated GPS
        (sensor height: ~0.2 m above the airframe origin). None before the first message."""
        with self._lock:
            return self._t

    def set_food(self, x, y):
        req = Pose()
        req.name, req.position.x, req.position.y, req.position.z = "food", x, y, FOOD_Z
        ok, rep = self._node.request(f"/world/{self.world}/set_pose", req, Pose, Boolean, 10000)
        if not (ok and rep.data):
            raise RuntimeError("set_pose food failed")
        self.food = (x, y)
