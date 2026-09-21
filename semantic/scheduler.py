"""E4: run a (slow) VLM off the hot loop. The fast loop calls `update` every frame (cheap, non-blocking) and `goal` to read
the newest completed goal; a worker thread makes at most one VLM call at a time, at most every 1/hz SIM seconds.
A goal older than `stale_after_s` is withheld (None), and the arbiter then falls back to its stale_mode."""
import threading


class AsyncGoalProvider:
    def __init__(self, vlm, hz=1.0, stale_after_s=3.0, mission="find the food (a bright yellow sphere) and fly to it"):
        self.vlm, self.period, self.stale, self.mission = vlm, 1.0 / hz, stale_after_s, mission
        self._goal, self._next_t, self._busy, self._lock = None, -1e9, False, threading.Lock()

    def reset(self):
        with self._lock:
            self._goal, self._next_t = None, -1e9

    def update(self, t, frame, neural_activity):
        """Called every frame with sim time t. Starts a background VLM call when one is due and none is running."""
        with self._lock:
            if self._busy or t < self._next_t:
                return
            self._busy, self._next_t = True, t + self.period
            last = self._goal
        threading.Thread(target=self._run, args=(frame.copy(), {**neural_activity, "t": t}, last), daemon=True).start()

    def _run(self, frame, na, last):
        try:
            g = self.vlm.decide(frame, na, self.mission, last)
        except Exception:  # a misbehaving client must not kill the worker; the goal just goes stale
            g = None
        with self._lock:
            if g is not None:
                self._goal = g
            self._busy = False

    def goal(self, t):
        """Newest goal, or None if there is none or it is stale (t - goal.t > stale_after_s)."""
        with self._lock:
            g = self._goal
        return g if g is not None and t - g["t"] <= self.stale else None
