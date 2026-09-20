"""D1: the PID teacher. Ground-truth food bearing/range -> `reflex` (PLAN §9.2). The decoder (D3) distils this.

steer = PD on bearing error (deg, + = food to the right); speed = slower when badly aligned or close;
climb = 0 (the bridge holds height); avoid inactive (no obstacle reflex trained yet).
`visible` (food actually in the camera image) becomes the reflex confidence: a reflex is only as trustworthy as
what the eye can see, and the decoder can only learn steer/speed where the food is visible."""


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


class PursuitPID:
    def __init__(self, cfg):
        self.c = cfg["decoder"]["pid"]
        self.reset()

    def reset(self):
        self._prev = None  # (t, err)
        self._i = 0.0

    def step(self, t, err_deg, range_m, visible):
        c = self.c
        d_err = 0.0
        if self._prev is not None and t > self._prev[0]:
            dt = t - self._prev[0]
            d_err = (err_deg - self._prev[1]) / dt
            self._i = _clip(self._i + err_deg * dt, -30.0, 30.0)  # anti-windup
        self._prev = (t, err_deg)
        steer = _clip(c["kp"] * err_deg + c["kd"] * d_err + c["ki"] * self._i, -1.0, 1.0)
        facing = max(0.0, 1.0 - abs(err_deg) / c["facing_deg"])
        near = _clip((range_m - c["slow_range_m"]) / c["slow_span_m"], c["min_speed"], 1.0)
        return {"t": t, "steer": steer, "speed": facing * near, "climb": 0.0,
                "avoid": {"active": False, "vector": [0.0, 0.0, 0.0]}, "confidence": 1.0 if visible else 0.0}
