"""Run a command in chunks, restarting the sim before each one. The Gazebo container's real-time factor halves after ~6 min
of uptime (0.6 -> 0.3), so many short runs on a fresh sim beat one long run.

  .venv312/bin/python -m sim.chunked --instance 2 --chunks 8 --per-chunk 3 --seed0 500 -- \\
      .venv312/bin/python -m decoder.train_decoder collect --n {per} --seed {seed} --data decoder/data/d1_{chunk}.npz

Placeholders: {chunk} (0-based), {seed} (seed0 + chunk*per-chunk), {per} (episodes per chunk)."""
import argparse
import os
import shlex
import subprocess
import sys
import time

from sim.client import SimClient


def wait_ready(port, timeout_s=240):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            h, _ = SimClient(port=port).next_frame(timeout=5)
            if h["mode"] == "OFFBOARD" and h["truth"] is not None and h["pos"][2] > 1.4:
                return True
        except Exception:
            pass
        time.sleep(5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--per-chunk", type=int, required=True)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="first chunk index (to resume)")
    ap.add_argument("--instance", type=int, default=1, help="sim instance N: container fb-simN on host port 5554+N (sim/up.sh N)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    port = 5554 + a.instance
    env = {**os.environ, "OMP_NUM_THREADS": "1", "FB_SIM_PORT": str(port)}
    for i in range(a.start, a.chunks):
        c = [x.format(chunk=i, seed=a.seed0 + i * a.per_chunk, per=a.per_chunk) for x in cmd]
        for attempt in range(3):  # a failed chunk (non-zero exit) gets a fresh sim and another go
            subprocess.run(["sim/up.sh", str(a.instance)], check=True, stdout=subprocess.DEVNULL)
            if not wait_ready(port):
                print(f"chunk {i}: sim did not come up (attempt {attempt})", flush=True)
                continue
            print(f"=== chunk {i}/{a.chunks} attempt {attempt}: {' '.join(shlex.quote(x) for x in c)}", flush=True)
            if subprocess.run(c, env=env).returncode == 0:
                break
        else:
            print(f"chunk {i}: giving up", flush=True)


if __name__ == "__main__":
    main()
