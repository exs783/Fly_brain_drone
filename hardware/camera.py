"""Camera sources for the hardware flight loop. read(timeout_s) -> (frame_id, t_monotonic, rgb) or None on timeout.
Frames leave here in the stack's contract: RGB uint8, cfg["hardware"]["frame_size"]."""
import threading
import time


def prep(img, size=(160, 120), bgr=True):
    """Raw capture -> RGB uint8 at `size` (w, h). OpenCV captures BGR; policies and YoloVLM expect RGB
    (a BGR frame gives silently zero YOLO detections and a wrong colour mask, no error)."""
    import cv2  # lazy: the SITL container replays frames with FakeCamera and has no OpenCV

    if bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


class FakeCamera:
    """Replays already-prepared RGB frames at `hz`; stalls (read -> None) after `stall_after` frames or when exhausted."""

    def __init__(self, frames, hz=20.0, stall_after=None):
        self.frames, self.dt, self.stall_after = list(frames), 1.0 / hz, stall_after
        self.i, self.next = 0, None  # clock starts at the first read (the vehicle may spend minutes arming first)

    def read(self, timeout_s):
        if self.i >= len(self.frames) or (self.stall_after is not None and self.i >= self.stall_after):
            time.sleep(timeout_s)
            return None
        self.next = time.monotonic() if self.next is None else self.next
        time.sleep(max(0.0, self.next - time.monotonic()))
        self.next += self.dt
        self.i += 1
        return self.i - 1, time.monotonic(), self.frames[self.i - 1]


class Camera:
    """cfg["hardware"]["camera_source"]: int (USB index) or a GStreamer pipeline string (Jetson CSI). A thread keeps only
    the newest frame; read() hands each frame out once, so a stalled camera shows up as None, never as a repeated frame."""

    def __init__(self, cfg):
        import cv2

        c = cfg["hardware"]
        self.size, src = tuple(c["frame_size"]), c["camera_source"]
        self.cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER) if isinstance(src, str) else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {src!r} did not open")
        self._cv, self._latest, self._id, self._served = threading.Condition(), None, -1, -1
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while True:
            ok, img = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t = time.monotonic()
            with self._cv:
                self._id += 1
                self._latest = (self._id, t, prep(img, self.size))
                self._cv.notify_all()

    def read(self, timeout_s):
        with self._cv:
            if not self._cv.wait_for(lambda: self._latest and self._latest[0] > self._served, timeout_s):
                return None
            self._served = self._latest[0]
            return self._latest
