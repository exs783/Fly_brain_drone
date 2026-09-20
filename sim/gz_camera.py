"""Latest frame from a Gazebo camera topic via gz-transport. Runs where the gz python bindings live (sim container,
which sets PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python, see docker/sim.Dockerfile)."""
import threading

import numpy as np
from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node

RGB_INT8 = 3


class GzCamera:
    def __init__(self, topic="/camera"):
        self._lock, self._f, self._n = threading.Lock(), None, 0
        self._node = Node()
        if not self._node.subscribe(Image, topic, self._cb):
            raise RuntimeError(f"cannot subscribe to {topic}")

    def _cb(self, m):
        assert m.pixel_format_type == RGB_INT8, m.pixel_format_type
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        with self._lock:
            self._n += 1
            self._f = (self._n, m.header.stamp.sec + m.header.stamp.nsec * 1e-9, rgb)

    def latest(self):
        """(frame_id, sim_time_s, HxWx3 uint8) or None before the first frame."""
        with self._lock:
            return self._f
