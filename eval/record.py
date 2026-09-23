"""B4 episode recording: telemetry.jsonl (per camera frame) + episode.gif (camera view)."""
import json
from pathlib import Path

from PIL import Image


class Recorder:
    def __init__(self, gif_every=4, gif_size=(160, 120), brain=None):
        """brain: optional ctx -> PIL image (brain_view), sampled with the gif and saved as brain_view.gif."""
        self.every, self.size, self.rows, self.frames, self.brain, self.brain_frames = gif_every, gif_size, [], [], brain, []

    def add(self, i, ctx, sp):
        h = ctx["header"]
        self.rows.append({"i": i, "t": h["t"], "frame_id": h["frame_id"], "truth": h["truth"], "food": h["food"],
                          "yaw_deg": h["yaw_deg"], "mode": h["mode"],
                          "setpoint": {k: sp[k] for k in ("vx", "vy", "vz", "yaw_rate_dps")}})
        if i % self.every == 0:
            self.frames.append(Image.fromarray(ctx["rgb"]).resize(self.size))
            if self.brain:
                self.brain_frames.append(self.brain(ctx))

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "telemetry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        if self.frames:
            # frame spacing = every / 20 Hz sim
            self.frames[0].save(out / "episode.gif", save_all=True, append_images=self.frames[1:],
                                duration=int(1000 * self.every / 20), loop=0)
        if self.brain_frames:
            self.brain_frames[0].save(out / "brain_view.gif", save_all=True, append_images=self.brain_frames[1:],
                                      duration=int(1000 * self.every / 20), loop=0)
