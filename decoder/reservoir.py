"""D2: fixed random echo-state reservoir over `neural_activity`. Reservoir computing: fixed nonlinear recurrent
dynamics (never trained) + a trained linear readout (D3). Adds temporal memory on top of the flyvis activity."""
import numpy as np


class Reservoir:
    def __init__(self, n_in, n=500, spectral_radius=0.9, leak=0.3, input_scale=0.1, density=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.leak = n, leak
        self.w_in = rng.uniform(-1, 1, (n, n_in)) * input_scale
        w = rng.standard_normal((n, n)) * (rng.random((n, n)) < density)
        self.w = w * (spectral_radius / np.abs(np.linalg.eigvals(w)).max())
        self.reset()

    @classmethod
    def from_matrices(cls, w_in, w, leak):
        r = cls.__new__(cls)
        r.n, r.leak, r.w_in, r.w = len(w), float(leak), w_in, w
        r.reset()
        return r

    def reset(self):
        self.x = np.zeros(self.n)

    def step(self, u):
        self.x = (1 - self.leak) * self.x + self.leak * np.tanh(self.w_in @ u + self.w @ self.x)
        return self.x

    def run(self, U):
        """(T, n_in) -> (T, n) states from a reset reservoir."""
        self.reset()
        return np.array([self.step(u) for u in U])
