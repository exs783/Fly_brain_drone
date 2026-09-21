# Status and next steps

Snapshot: 2026-09-21 ~12:00, latest commits on `main`. Nothing is running (all sim containers removed).

**Interrupted overnight run:** the planned 8 h autonomous run lost ~9.5 h to macOS sleep (`caffeinate` cannot stop lid-close sleep) and then paused at 22% battery. To finish the remaining evaluations plug the Mac in, keep the lid open, and follow "Resume" below.

## Where we are

Done this session (offline + sim): readout experiments, DAgger round 1, B5 baseline, E3/E4 tooling, E5 stack policies, parallel-sim infrastructure. **Not yet run:** DAgger round 2, and the final closed-loop comparison matrix (teacher / cv baseline / decoders / stack / stack without VLM). Those need the sim and about 1-1.5 h on AC power.

### Findings so far

1. **Readout experiments (held-out-episode CV, 26 teacher episodes):** the reservoir helps (steer R2 0.23 -> 0.31); reservoir size, input scale and leak barely matter; widening the readout to all 65 flyvis cell types does NOT help (0.30); 1x5 pooling ~= 3x3; raw retina pixels are much worse than the fly network features (steer 0.16-0.18 vs 0.31-0.33 with the same reservoir), so the connectome-constrained front end does add information. A nonlinear model (ExtraTrees) only reaches ~0.49, so the features, not the linear readout, are the limit. Steer target PD vs P-only: no difference (0.31 / 0.32).
2. **DAgger round 1** (36 episodes, decoder drives 70%, teacher labels every frame; 25.3k frames incl. the original teacher data, food visible in 38% of frames): on-policy decoder success 9/26 finished episodes; held-out-episode CV of the refit: steer R2 0.31 (sign agrees 76%), speed R2 0.48, visible acc 0.82 vs 0.62 majority. Weights: `decoder/weights/round1.npz` (reservoir), `round1_raw.npz` (no reservoir, D5 ablation), `round0.npz` (original teacher-only decoder).
3. **Sim speed:** Gazebo's real-time factor halves after ~6 min of container uptime (0.6 -> 0.3) even with no client. Fix: short chunks on fresh sims, up to 3 instances in parallel (`sim/chunked.py`, `sim/up.sh N`, `GZ_PARTITION` isolation). ~3x throughput.
4. Policy step cost dropped from 20 ms to ~8 ms by caching the JSON-schema validators (`config/__init__.py`).
5. Camera is now 160x120 @ 20 Hz (the encoder only needs ~34x25 px).

### What exists now (new this session)

`semantic/cv_vlm.py` (blob detector + `CvVLM`), `--policy cv` (B5), `semantic/prompt.py` + `vlm_client.py` (`HostedVLM`, E3, untested against the live API: no key), `semantic/scheduler.py` (E4), `--policy stack` / `stack_novlm` (E5), DAgger collection, `eval/matrix.py` + `eval/compare.py`, arbiter rule "scan when the VLM says the target is unseen". Tests: see `pytest -q`.

## Resume (plugged in, lid open)

```
open -a Docker
# DAgger round 2 (about 35 min): decoder round1 drives 80% of episodes
for I in 1 2 3; do .venv312/bin/python -m sim.chunked --instance $I --chunks 4 --per-chunk 3 --seed0 $((2000+100*I)) -- \
  .venv312/bin/python -m decoder.train_decoder collect --n {per} --seed {seed} --dagger decoder/weights/round1.npz --beta 0.2 \
  --local --timeout 40 --data decoder/data/d2_${I}_{chunk}.npz & done; wait
.venv312/bin/python -m decoder.train_decoder fit --data decoder/data/teacher.npz decoder/data/d1_*.npz decoder/data/d2_*.npz --out decoder/weights/round2.npz
.venv312/bin/python -m decoder.train_decoder fit --data decoder/data/teacher.npz decoder/data/d1_*.npz decoder/data/d2_*.npz --save raw --out decoder/weights/round2_raw.npz
# final matrix (12 paired episodes per policy on 3 parallel fresh sims, ~10 min each)
.venv312/bin/python -m eval.matrix --instances 3 --chunks 2 --per-chunk 2 --seed0 1000 --timeout 35 \
  teacher:teacher cv:cv dec_r2:decoder:decoder/weights/round2.npz stack:stack:decoder/weights/round2.npz \
  stack_novlm:stack_novlm:decoder/weights/round2.npz dec_raw:decoder:decoder/weights/round2_raw.npz dec_r0:decoder:decoder/weights/round0.npz
```
(`stack` policies take weights from `config decoder.weights`; pass `--weights` through `eval.matrix` specs as `label:policy:weights`.)
Data not in git: `brain/data/`, `decoder/data/` (teacher.npz, d1_*.npz, activity caches), `eval/runs/`.

## Gotchas (added)

- **Power:** 3 parallel sims drain the battery ~1%/min. Plug in. `caffeinate` does not prevent lid-close sleep.
- Sim uptime slows the sim (see above): never run one sim for more than ~5 min.
- `sim/up.sh` was rewritten: `sim/up.sh N` -> container fb-sim (N=1) / fb-simN, host port 5554+N.

## Next steps

1. Finish DAgger round 2, refit, run the matrix above and write the table into README/STATUS (this also completes B5 comparison, D5 and E5).
2. If the decoder is still far from the teacher: keep it as the fast reflex but let the semantic layer (CvVLM now, HostedVLM with a key) carry search; consider an obstacle-avoidance reflex, which is a better fit for a motion-driven network than target bearing.
3. Run `HostedVLM` live once an `ANTHROPIC_API_KEY` is available (E3 acceptance).
4. Before hardware: horizontal geofence, hover position hold, Jetson timing, ROS 2 vs MAVSDK decision, hardware decisions (F1-F6).
