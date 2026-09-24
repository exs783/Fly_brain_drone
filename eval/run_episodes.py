"""Run N randomized find-food episodes with a policy; write per-episode telemetry+video and summary.json under
eval/runs/. Needs the sim up (sim/up.sh).
Run: .venv312/bin/python -m eval.run_episodes --policy oracle --n 5 --seed 0"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from brain.brain_view import BrainView
from config import load
from eval.policies import POLICIES
from eval.record import Recorder
from sim.client import SimClient
from sim.scenarios import load_obstacles, run_episode, run_mission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=POLICIES, default="oracle")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output dir name under eval/runs (default policy_timestamp)")
    ap.add_argument("--timeout", type=float, default=None, help="episode timeout in sim seconds (default eval.timeout_s)")
    ap.add_argument("--weights", default=None, help="decoder weights for the decoder/stack policies")
    ap.add_argument("--mission", action="store_true", help="ground start: take off, search, glide down and land on the food (needs FB_GROUND_START=1 sim/up.sh); success = touchdown within mission.touchdown_tol_m")
    ap.add_argument("--brain-view", action="store_true", help="also write brain_view.gif (point-cloud of the running network); decoder/stack policies only")
    a = ap.parse_args()
    cfg = load()
    if a.timeout:
        cfg["eval"]["timeout_s"] = a.timeout
    if a.weights:
        cfg["decoder"]["weights"] = a.weights
    obstacles = load_obstacles(cfg["eval"]["world"])
    out = Path("eval/runs") / (a.tag or f"{a.policy}_{time.strftime('%Y%m%d_%H%M%S')}")
    c, results, policy = SimClient(), [], POLICIES[a.policy](cfg)
    if a.mission:
        from control.mission import MissionPolicy
        policy = MissionPolicy(cfg, policy, c)
    if a.brain_view and not hasattr(policy, "dec"):
        ap.error("--brain-view needs a decoder-based policy (decoder, stack, stack_novlm, stack_yolo)")
    for i in range(a.n):
        view = BrainView(policy.dec.cell_order) if a.brain_view else None  # fresh baselines per episode
        rec = Recorder(brain=(lambda ctx, v=view: v.render(ctx["rgb"], t=ctx["header"]["t"], **policy.last)) if view else None)
        r = (run_mission if a.mission else run_episode)(c, cfg, policy, obstacles, np.random.default_rng(a.seed + i), rec)
        rec.save(out / f"episode_{i:02d}")
        if a.mission:
            (out / f"episode_{i:02d}" / "mission_trace.json").write_text(json.dumps(policy.trace))
        if view:
            (out / f"episode_{i:02d}" / "brain_activation.json").write_text(json.dumps(view.history))
        results.append(r)
        ttf = f"{r['time_to_food_s']:.1f}s" if r["success"] else "-"
        print(f"ep {i}: {'OK  ' if r['success'] else 'FAIL'} time {ttf:>6}  path {r['path_length_m']:.1f} m  "
              f"collisions {r['collisions']}  min_dist {r['min_dist_m']:.1f} m  "
              + (f"touchdown {r['touchdown_dist_m']:.2f} m ({r['phase']})  " if a.mission else "") + f"food ({r['scenario']['food'][0]:.1f},{r['scenario']['food'][1]:.1f})", flush=True)
    if hasattr(policy, "save_log"):
        policy.save_log(out / "reflex_log.npz")
    ok = [r for r in results if r["success"]]
    summary = {"policy": a.policy, "tag": a.tag, "weights": cfg["decoder"]["weights"], "timeout_s": cfg["eval"]["timeout_s"], "n": a.n, "seed": a.seed, "success_rate": len(ok) / a.n,
               "mean_time_to_food_s": float(np.mean([r["time_to_food_s"] for r in ok])) if ok else None,
               "mean_path_length_m": float(np.mean([r["path_length_m"] for r in results])),
               "collisions": sum(r["collisions"] for r in results), "episodes": results}
    if hasattr(policy, "tracking_report"):
        summary["tracking"] = policy.tracking_report()
        print("decoder vs teacher (closed loop, food visible): " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary["tracking"].items()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"success {summary['success_rate']:.0%} | mean time-to-food {summary['mean_time_to_food_s']} | collisions {summary['collisions']} | {out}")


if __name__ == "__main__":
    main()
