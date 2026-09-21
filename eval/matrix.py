"""Run a set of policies over identical seeds on parallel fresh sims, then compare.
  .venv312/bin/python -m eval.matrix --instances 3 --chunks 3 --per-chunk 2 --seed0 1000 --timeout 35 \\
      teacher:teacher cv:cv dec_r2:decoder:decoder/weights/round2.npz stack:stack
Spec: label:policy[:weights]. Instance I, chunk c uses seeds seed0 + 10*I + per*c ..., the same for every policy (paired).
Outputs eval/runs/<label>_i<I>_c<c>/summary.json; `python -m eval.compare <label>...` merges them."""
import argparse
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--per-chunk", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--timeout", type=float, default=35)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args()
    for spec in a.specs:
        label, policy, *w = spec.split(":")
        weights = ["--weights", w[0]] if w else []
        t0 = time.time()
        procs = []
        for i in range(1, a.instances + 1):
            # seed for (instance i, chunk c, episode e) = seed0 + 10*i + per*c + e  -> identical across policies
            cmd = [".venv312/bin/python", "-m", "sim.chunked", "--instance", str(i), "--chunks", str(a.chunks), "--per-chunk", str(a.per_chunk),
                   "--seed0", str(a.seed0 + 10 * i), "--", ".venv312/bin/python", "-m", "eval.run_episodes", "--policy", policy,
                   "--n", "{per}", "--seed", "{seed}", "--tag", f"{label}_i{i}_c{{chunk}}", "--timeout", str(a.timeout), *weights]
            procs.append(subprocess.Popen(cmd, stdout=open(f"/tmp/matrix_{label}_i{i}.log", "w"), stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        print(f"{label}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
    subprocess.run([sys.executable, "-m", "eval.compare", *[s.split(":")[0] for s in a.specs]])


if __name__ == "__main__":
    main()
