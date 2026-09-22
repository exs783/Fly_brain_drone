# Status and next steps

Snapshot: 2026-09-22 ~15:10. DAgger round 2, the closed-loop matrix, the efference-on-DAgger test, and a first local-YOLO semantic layer are DONE (tables/details in README). Nothing is running; sim containers stopped.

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

## Result (2026-09-21)

Success over 12 paired episodes: teacher 12/12, cv 12/12, decoder round 2 10/12, stack 12/12, stack_novlm 6/12. Full table in README. DAgger round 2 (97 episodes) CV steer R2 0.27, slightly below round 1 (0.31) on a harder on-policy distribution. Weights: `decoder/weights/round2.npz`, `round2_raw.npz`. D5 ablations DONE (same 12 seeds): round0 4/12, round2 no reservoir 9/12, round2 10/12. DAgger helps (p=0.04); reservoir not detectable in closed loop (p=1.0). `dec_r0` steer-R2 column in eval.compare is garbage, ignore.

## Gotchas (added)

- **Power:** 3 parallel sims drain the battery ~1%/min. Plug in. `caffeinate` does not prevent lid-close sleep.
- Sim uptime slows the sim (see above): never run one sim for more than ~5 min.
- `sim/up.sh` was rewritten: `sim/up.sh N` -> container fb-sim (N=1) / fb-simN, host port 5554+N.


**Efference copy (corollary discharge):** implemented and tested, behind `--efference`. Offline steer R2 0.21 -> 0.33 (reservoir) on a fresh 26-episode teacher-only set (`decoder/data/eff_*.npz`), bigger than the reservoir's own gain. Closed loop: 7/12 vs 6/12, no difference (p=1.0). Teacher-only data has no SEARCH phase, so it can't show the effect this is meant to fix. Not folded into round2.npz.

**Efference on DAgger data (2026-09-22):** collected 30 fresh episodes (20.7k frames, `decoder/data/eff2_*.npz`) with round2.npz driving (beta 0.3, `--local`) — has real decoder SEARCH scans. Fit both ways on the same data: `round3_noeff.npz` (steer R2 0.31 reservoir) vs `round3_eff.npz` (steer R2 0.34). Closed loop, same 12 seeds: 5/12 both — no difference, same as teacher-only. Efference copy is not worth pursuing further; the offline R2 gain doesn't cash out to success rate at either data scale tried. Both round3 variants score well below round2 (10/12) only because they're fit on 30 episodes vs round2's 97, not because of efference.

**Local YOLO semantic layer (2026-09-22):** built `--policy stack_yolo` as a from-scratch local alternative to `HostedVLM` (decided against the network dependency for hardware/Jetson). `semantic/yolo_data.py` auto-labels frames from the existing color-mask ground truth while `CvBaseline` drives (1004 frames, 541 positive); `semantic/yolo_vlm.py`'s `YoloVLM` drops into `StackPolicy` behind the same `VLMClient` interface as `CvVLM`/`HostedVLM`. Trained `yolov8n` from scratch (no internet for pretrained COCO weights here), 100 epochs, ~6 min on MPS, mAP50 0.995 (train==val, so treat as a wiring check not a real score). Closed-loop matrix (12 paired seeds): `stack_yolo` 9/12, `cv` 12/12, `stack` (CvVLM) 10/12 — on par with the CvVLM version it replaces. Weights: `semantic/yolo_weights/food.pt`.

## Next steps

1. Decoder is a slow reflex; classical `cv` already 12/12. Either show a task where the fly network wins (obstacle avoidance from motion) or keep it as the reflex under the semantic layer.
2. Capture a proper held-out val split for `yolo_data` instead of reusing train as val; try a harder/more varied food appearance to see if the local detector still generalizes.
3. Make `run_episodes` flag no-takeoff / sim-not-up episodes (path 0.0 m) instead of scoring them as failures; `eval.matrix`/`run_episodes` also crash the whole chunk on a mid-episode sim `TimeoutError` (unlike `collect`, which catches it) — costs retries under 3-instance contention.
4. Before hardware: horizontal geofence, hover position hold, Jetson timing, ROS 2 vs MAVSDK decision, hardware decisions (F1-F6).
