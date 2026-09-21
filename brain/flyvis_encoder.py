"""Camera frame -> `neural_activity` (PLAN §9.1) via a pretrained connectome-constrained flyvis network.

Image -> retina mapping (A3, kept honest):
  1. RGB -> luminance (Rec.601). flyvis photoreceptors take one luminance channel in [0,1];
     colour is invisible to this network (food must contrast in luminance).
  2. The camera image keeps its true angular size inside the fly's eye: `fov_deg` horizontal,
     vertical from the aspect ratio (pinhole approx), centred on a grey (0.5) canvas. Hexals outside
     the camera FOV see grey. One ommatidium = OMMATIDIUM_DEG, drawn 2 px wide on the canvas.
  3. flyvis BoxEye samples the 721 hexals (extent 15) from the canvas.
Dynamics are stateful: one network step per camera period, state carried between calls
(a fresh encoder starts from the 1 s grey steady state).

Readout (A4, D-lite, PLAN §3.3): the model's own 34 designated output cell types (T4/T5, Tm, TmY, ...;
optic-lobe outputs to the central brain). NOT real descending neurons. Each type is mean-pooled over a
rows x cols grid of the hex field so left/right and up/down survive. cell_order entry: "T4a:r0c2"
(row 0 = top, col 2 = right).
"""
import math
import os
from pathlib import Path

os.environ.setdefault("FLYVIS_ROOT_DIR", str(Path(__file__).parent / "data"))  # before importing flyvis

import numpy as np
import torch
import torch.nn.functional as F
from flyvis import NetworkView
from flyvis.datasets.rendering.eye import BoxEye

OMMATIDIUM_DEG = 5.8  # Drosophila interommatidial angle
EXTENT, PX_PER_OMMATIDIUM = 15, 2  # 721 hexals; 61x61 canvas
NATIVE_DT = 1 / 50  # flyvis training step; sub-step to stay <= this


class FlyvisEncoder:
    def __init__(self, model="flow/0000/000", fov_deg=90.0, camera_hz=20.0, grid=(3, 3), cell_types="output"):
        self.fov_deg, self.grid = fov_deg, grid
        self.n_sub = math.ceil(NATIVE_DT ** -1 / camera_hz)
        self.dt = 1 / camera_hz / self.n_sub
        nv = NetworkView(model)
        self.net = nv.init_network()
        c = nv.connectome
        types = np.array([x.decode() for x in c.nodes.type[:]])
        dec = lambda arr: [x.decode() if isinstance(x, bytes) else x for x in arr]
        out_types = dec(c.output_cell_types[:]) if cell_types == "output" else \
            list(dict.fromkeys(types)) if cell_types == "all" else list(cell_types)  # "all": every type incl. photoreceptors/lamina
        u, v = c.nodes.u[:].astype(float), c.nodes.v[:].astype(float)
        row = np.clip((u + v / 2 + EXTENT + 0.5) / (2 * EXTENT + 1) * grid[0], 0, grid[0] - 1e-9).astype(int)
        col = np.clip((v + EXTENT + 0.5) / (2 * EXTENT + 1) * grid[1], 0, grid[1] - 1e-9).astype(int)
        # pooling: node -> readout slot (-1 = not read out)
        slot = np.full(len(types), -1)
        self.cell_order = []
        for t in out_types:
            for r in range(grid[0]):
                for k in range(grid[1]):
                    slot[(types == t) & (row == r) & (col == k)] = len(self.cell_order)
                    self.cell_order.append(f"{t}:r{r}c{k}")
        keep = slot >= 0
        self._idx = torch.as_tensor(np.flatnonzero(keep))
        self._slot = torch.as_tensor(slot[keep])
        self._count = torch.bincount(self._slot, minlength=len(self.cell_order)).clamp(min=1).float()
        self.eye = BoxEye(EXTENT, PX_PER_OMMATIDIUM)
        self.size = int(self.eye.min_frame_size[0])
        # the connectome's hexal order must match BoxEye's or the input lands on the wrong cells
        r = self.eye.receptor_centers.numpy()
        m = types == "R1"
        assert (r[:, 0] == 2 * u[m] + v[m]).all() and (r[:, 1] == 2 * v[m]).all(), "hex order mismatch"
        self.reset()

    def reset(self):
        self.state = self.net.steady_state(1.0, self.dt, 1)

    def retina(self, frame):
        """(H,W,3) uint8 RGB -> (1,1,1,721) hexal luminance."""
        g = torch.as_tensor(frame, dtype=torch.float32) @ torch.tensor([0.299, 0.587, 0.114]) / 255
        w = min(self.size, max(2, round(self.fov_deg / (OMMATIDIUM_DEG / PX_PER_OMMATIDIUM))))
        h = min(self.size, max(2, round(w * g.shape[0] / g.shape[1])))
        img = F.interpolate(g[None, None], size=(h, w), mode="area")[0, 0]
        canvas = torch.full((self.size, self.size), 0.5)
        y0, x0 = (self.size - h) // 2, (self.size - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = img
        return self.eye(canvas[None, None])

    def encode(self, frame, t=0.0, frame_id=0):
        return self.encode_hexals(self.retina(frame), t, frame_id)

    @torch.no_grad()
    def encode_hexals(self, x, t=0.0, frame_id=0):
        """x: (1,1,1,721) hexal luminance from retina(). Split out so datasets can store the retina input and
        re-encode offline with any readout grid."""
        x = x.repeat(1, self.n_sub, 1, 1)
        self.state = self.net.simulate(x, self.dt, initial_state=self.state, as_states=True)[-1]
        act = self.state.nodes.activity[0][self._idx]
        pooled = torch.zeros(len(self.cell_order)).index_add_(0, self._slot, act) / self._count
        return {"t": float(t), "cell_order": self.cell_order, "activity": pooled.tolist(), "frame_id": int(frame_id)}
