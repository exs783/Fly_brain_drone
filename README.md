# flybrain-drone

Fly-brain-guided autonomous drone. See [PLAN.md](PLAN.md) — §3 (design decisions) and §9 (interface contracts) are the contract.

**Control hierarchy (overrides PLAN §3.1 default):** the fly-brain network leads. Its decoded `reflex` drives setpoints; the VLM's `goal` is advisory (mode gating + speed cap). See `control/arbiter.py`.

```
python3.12 -m venv .venv312 && .venv312/bin/pip install -e '.[dev,brain]' && .venv312/bin/pytest
```

## Sim (PX4 SITL + Gazebo Harmonic, Docker, headless)

```
docker build -t flybrain-sim -f docker/sim.Dockerfile .   # ~6 GB
sim/up.sh                                                 # gz + PX4 + sim server; frames/setpoints on localhost:5555
.venv312/bin/python -m sim.hover                          # M1: hard-coded setpoints, hover + fly forward
.venv312/bin/python -m sim.live_encode 3                  # B3/A4: flyvis encoder on live frames, held-out signal check
```

The stack (brain, arbiter) runs on the host; only the PX4 bridge and gz camera live in the container
(`sim/server.py`). Camera is 320x240 @ 20 Hz (`sim/models/mono_cam`): software rendering in the container
runs the sim at ~0.6x real time, all timing is in sim time (frame stamps).

Measured on real sim frames (3 scripted flights, leave-one-flight-out): food visibility 0.99 accuracy (baseline 0.61),
food horizontal position R2 0.90 from the 306-value readout with a ridge regression.

## Episodes (B2, B4)

```
.venv312/bin/python -m eval.run_episodes --policy oracle --n 5 --seed 0   # or --policy hover
```

Each episode: fly home, place the food at a random obstacle-clear spot 5-10 m out, turn to a random heading, then run
the policy per camera frame until it gets within 1.5 m of the food or 60 sim-seconds pass. Writes `eval/runs/<policy>_<time>/`
with `summary.json` and per-episode `telemetry.jsonl` + `episode.gif`. Metrics: success, time-to-food, path length
(5 cm deadband against GPS jitter), collisions (geometric proxy: inside an obstacle footprint below its top), min distance.
`oracle` (ground-truth pursuit) and `hover` are sanity references for the eval loop, not baselines: the B5 OpenCV baseline
and the brain policies plug in as `policy(ctx) -> setpoint` in `eval/policies.py`.

## Reflex decoder (D1-D3)

```
.venv312/bin/python -m decoder.train_decoder collect --n 40 --seed 100   # sim up; ~3 min/episode, saves after each
.venv312/bin/python -m decoder.train_decoder fit                         # offline; writes decoder/weights/reflex_decoder.npz
```

`collect` flies the PID teacher (ground-truth bearing/range -> reflex) through the randomized episodes with OU noise on the
steer *sent* to the drone (labels stay clean) and stores the raw retina input (721 hexals/frame, `decoder/data/`, gitignored),
so `fit` can re-encode with any readout grid. `fit` = ridge over [activity, reservoir state], steer/speed on visible frames,
confidence (food visible) on all; report is grouped-CV over held-out *episodes*; saved weights are refit on everything.

Result (26 episodes, 6,803 frames, 3x3 grid): steer R2 0.31 (sign agrees with the teacher 77% of the time when it steers),
speed R2 0.58, food-visible accuracy 0.88 (baseline 0.83). Without the reservoir: 0.23 / 0.56 / 0.87.
The readout only imitates the teacher partly; closed-loop performance (D4) is untested.

What limits it (found on the way): flyvis output cells are motion-driven, so a food that stays near the image centre during pursuit
is a weak cue; the drone's yaw lags its command by ~0.5 s so optic flow reflects older commands (decoding the executed command
is only possible with that lag); finer pooling grids overfit at this data size; per-feature standardisation amplified silent cells
(held-out z up to 70), so one global scale is used. Raw retina luminance is not linearly decodable for bearing either (R2 <= 0.25).

### D4: closed loop, camera only

```
.venv312/bin/python -m eval.run_episodes --policy teacher --n 10 --seed 0
.venv312/bin/python -m eval.run_episodes --policy decoder --n 10 --seed 0   # camera -> flyvis -> decoder -> arbiter
```

Same 10 randomized scenarios: PID teacher 10/10 (mean 9.6 s to the food); decoder 4/10 (mean 17.1 s), no collisions in either.
Success split by whether the food was in view at the start: 3/5 in view, 1/5 not in view. Tracking against the teacher's reflex
in the loop (food visible frames): steer R2 -0.22, sign agreement 62%, speed R2 -0.26.

Why: the decoder's confidence does not separate "food visible" (mean 0.68) from "not visible" (0.62) in closed loop (accuracy 0.43,
vs 0.88 in cross-validation), so it stays in APPROACH mode and never scans; and its steer is only weakly right when it does see the
food (sign agrees 64% at |bearing| > 15 deg). Training data was 81% food-visible frames from teacher-driven trajectories, so the
decoder never saw the search phase or its own mistakes. Likely next steps: DAgger-style rounds (roll out the decoder, label with the
teacher, refit), class-balanced confidence, and widening the readout cell set (PLAN section 10 fallback).

## Baseline, VLM layer, parallel sims (B5, E3-E5 tooling)

- **B5 baseline** `--policy cv`: yellow blob in the image -> bearing/range (pinhole, known food size) -> the same PID -> arbiter. Camera only, no brain, no ground truth (`semantic/cv_vlm.py`, `eval/policies.py`).
- **E3** `semantic/vlm_client.py` + `semantic/prompt.py`: `HostedVLM` (Anthropic Messages API, image + mission + decoded reflex, returns goal JSON). Malformed output is repaired once, then replaced by a HOLD goal; transport failures never raise. Needs `ANTHROPIC_API_KEY`; **not run against the live API** (no key in the dev environment), tested with fake transports. `CvVLM` is the model-free stand-in used in sim runs.
- **E4** `semantic/scheduler.py`: `AsyncGoalProvider` runs the VLM off the hot loop (one call at a time, at most every 1/hz sim seconds); a stale goal is withheld and the arbiter falls back to SEARCH.
- **E5 policies** `--policy stack` (decoder reflex + CvVLM goal, brain leads, VLM gates mode/speed cap) and `stack_novlm` (no goal: stale-goal fallback).
- **Sim throughput:** the Gazebo container's real-time factor halves after ~6 min of uptime (0.6 -> 0.3). `sim/chunked.py` restarts a fresh sim per short chunk and `sim/up.sh N` runs up to three isolated instances in parallel (own container, host port 5554+N, `GZ_PARTITION`). `eval/matrix.py` runs a list of policies over identical seeds this way; `eval/compare.py` prints the table.
- **DAgger:** `decoder.train_decoder collect --dagger WEIGHTS --beta B --local` lets the decoder drive (1-B) of the episodes while the teacher labels every frame; `fit --data a.npz b.npz ...` aggregates.

## Closed-loop matrix (DAgger round 2, 12 paired episodes, 35 s timeout)

Same 12 seeds for every policy (`eval/matrix.py`, 3 parallel fresh sims). `stack` uses `CvVLM`, not the hosted VLM. Decoder = `decoder/weights/round2.npz` (97 episodes, 46.5k frames; held-out-episode CV steer R2 0.27, speed R2 0.25).

| policy | success | time to food (s) | path (m) | collisions |
|---|---|---|---|---|
| teacher (ground-truth reflex) | 12/12 | 9.9 | 6.5 | 0 |
| cv (blob baseline, B5) | 12/12 | 13.7 | 9.4 | 1 |
| decoder round 0 (teacher-only data) | 4/12 | 14.9 | 16.8 | 0 |
| decoder round 2, no reservoir (D5) | 9/12 | 22.3 | 9.0 | 0 |
| decoder round 2 (camera only) | 10/12 | 23.1 | 8.5 | 0 |
| stack (decoder + CvVLM goal) | 12/12 | 20.6 | 8.2 | 0 |
| stack_novlm (decoder, no goal) | 6/12 | 30.2 | 9.1 | 0 |

- Semantic layer carries search: same decoder, 6/12 without a goal vs 12/12 with `CvVLM`.
- The camera-only decoder alone (10/12) is well below the teacher's speed (23 s vs 10 s); it is a reflex, not a navigator. The simple blob baseline is already 12/12, so the fly-network decoder is not yet better than classical CV on this task.
- D5 ablations, same 12 seeds: DAgger matters (round 0 teacher-only 4/12 -> round 2 10/12, Fisher exact p = 0.04); the reservoir does not show up in closed loop (9/12 without vs 10/12 with, p = 1.0), consistent with the offline sweep where it moved steer R2 only 0.23 -> 0.31. The `steer R2` tracking column for `dec_r0` in `eval.compare` is meaningless (~-1e13); ignore it.
- Infrastructure faults (sim did not come up / no takeoff, path 0.0 m) were re-run on fresh sims, not counted as failures. `run_episodes` does not flag no-takeoff episodes itself.

## Efference copy (corollary discharge input)

flyvis's output cells are motion-driven, so a fixed target near image centre during a pursuit, or right after a turn, is a weak cue: the network can't tell "the food moved in the image" from "I just turned". `--efference` (`decoder/train_decoder.py fit`, `decoder/decoder.py`) adds the previous frame's actually-commanded yaw as an extra decoder input (own steer, fed back; the true post-arbiter yaw would need threading through the arbiter, not done — see `ponytail:` note in `decoder/decoder.py`).

On a fresh 26-episode teacher-only collection (same size as the original offline sweep, `decoder/data/eff_*.npz`): held-out-episode steer R2 0.21 -> 0.33 with the reservoir, 0.21 -> 0.30 without it — a bigger jump than the reservoir's own (0.23 -> 0.31 in the original sweep). Closed loop, same 12 seeds as the matrix: 7/12 without efference vs 6/12 with it, no difference (Fisher exact p = 1.0, n too small either way).

Reading: the extra input fits the *steer regression* better, but this dataset never exercises the actual failure mode (confidence not separating visible from not-visible, so the drone never scans) — teacher-only flight has no SEARCH phase. Feature is behind the `--efference` flag (`decoder/train_decoder.py fit --efference`, weights carry `use_efference`); round2.npz was not refit with it.

**Tried on DAgger data (2026-09-22):** collected 30 fresh episodes (20.7k frames) with round2.npz driving (beta 0.3, `--local`), which does have real decoder-driven SEARCH scans. Same result as teacher-only: offline steer R2 improves (0.31 -> 0.34 reservoir, 0.35 -> 0.38 raw; speed R2 0.14 -> 0.18) but closed loop is a wash (`decoder/weights/round3_noeff.npz` vs `round3_eff.npz`, same 12 seeds: 5/12 both). Both are well below round2's 10/12 because this fit used only 30 episodes vs round2's 97 — not an efference effect, just less data. Efference copy does not appear to help closed-loop success at any data scale tried; not worth another DAgger round on this alone.

## Local YOLO semantic layer (`stack_yolo`, 2026-09-22)

Alternative to `HostedVLM` for hardware: a small local detector instead of a network call, appropriate for a Jetson. `semantic/yolo_data.py` drives with `CvBaseline` (same SEARCH/APPROACH/INSPECT distribution the detector will see once deployed) and auto-labels every saved frame from the existing color-mask ground truth (`semantic.cv_vlm.food_mask`) — valid because the sim food target is a solid, easily-thresholded color; no manual annotation. `semantic/yolo_vlm.py`'s `YoloVLM` implements the same `VLMClient.decide()` interface as `CvVLM`/`HostedVLM`, so it drops into `StackPolicy` unchanged (`--policy stack_yolo`).

First run (1004 frames, 541 positive) trained `yolov8n` from scratch (no internet for pretrained COCO weights in this env) for 100 epochs at imgsz=192 on MPS, ~6 min. Train==val (same capture dir), so the resulting mAP50 0.995 is a memorization check, not a held-out score — fine for this demo-scale target. Smoke test (6 episodes, no efference/DAgger involved): 5/6 success.

**Gotcha:** `ultralytics.YOLO.predict()` given a raw numpy array assumes BGR (cv2 convention); our sim frames are RGB (PIL/numpy from `sim.client`). Feeding RGB directly gave zero detections on every frame despite mAP50 0.995 in training (training loads through ultralytics' own BGR-consistent pipeline, so it never saw the mismatch). Fix: reverse the channel axis (`frame[..., ::-1]`) before `predict()`. Silent failure — no error, no low-confidence detections, just nothing, so this is easy to miss if you don't test on a known-positive frame at each layer (loaded array -> predict()) rather than just trusting the training/val numbers.

**Closed-loop matrix (2026-09-22, 12 paired seeds, 35 s timeout):** `stack_yolo` 9/12, `cv` 12/12, `stack` (CvVLM) 10/12. On par with the CvVLM version it replaces; both learned/detector layers lose a bit to the exact color threshold `cv` reads directly, as expected. Training set was captured with only the trivial single-color food, so it hasn't been asked to generalize to anything harder yet; train==val split (see gotcha above) means the 0.995 mAP is not a real held-out score even though closed-loop performance backs up that it learned something real.

## Hardware PX4 bridge (`pymavlink`, 2026-09-22)

Flight controller decision: Pixhawk 6X, ground station QGroundControl, onboard offboard-control link `pymavlink` (not MAVSDK, not ROS2/px4_ros_com) — drops the MAVSDK/gRPC dependency for something QGC and every PX4 tool speaks natively. `control/px4_bridge/pymavlink_bridge.py`'s `PymavlinkBridge` matches `Px4Bridge` (`mavsdk_bridge.py`)'s exact interface — constructor, `set_setpoint`/`start`/`land`, `.pos`/`.yaw_deg`/`.mode` — per the PLAN's §9.5 contract ("the PX4 bridge is the only module that knows MAVLink/PX4 specifics... this is what makes Phase F a swap, not a rewrite"). pymavlink itself is blocking; `recv_match(blocking=False)` is polled from the same asyncio loop instead of a thread, so the class stays a straightforward async drop-in.

**Live-validated against PX4 SITL's raw MAVLink port** (not MAVSDK) via `control/px4_bridge/pymavlink_smoke.py`, run inside a throwaway container running only `sim/sitl.sh` (no `sim/server.py`, so MAVSDK never competes for the MAVLink port). This surfaced and fixed three real bugs:

1. The connection's `target_component` from the very first heartbeat can be a component-0 broadcast, not the autopilot's own — addressing commands to it silently drops them (no ACK, no error, arm/takeoff just never happen). Fixed by hardcoding `MAV_COMP_ID_AUTOPILOT1`.
2. `LOCAL_POSITION_NED.z` carries the same 1-2 m SITL origin offset `mavsdk_bridge.py`'s own docstring already warns about ("NOT -down_m: in SITL the local z carries a 1-2 m origin offset, so 'up >= takeoff alt' was true on the ground"). Height now comes from `GLOBAL_POSITION_INT.relative_alt` instead, matching MAVSDK's `relative_altitude_m`.
3. Arming right after connecting races PX4's EKF convergence: PX4 ACKs the arm, then auto-disarms ~1 s later on a preflight check, which read as an infinite hang (the old unbounded altitude-wait loop just spun forever). `_arm_and_takeoff()` now retries the whole arm+takeoff+climb sequence under a bounded per-attempt timeout and raises a clear error if it never sticks, rather than hanging silently.

**Not yet confirmed end-to-end:** a clean climb into a stable OFFBOARD velocity-hold. This particular SITL airframe (`gz_x500_mono_cam`) logs `Compass Sensor 0 missing`, and its EKF is noisy enough that a *different* preflight check trips on different runs (yaw estimate, roll attitude, vertical velocity) — sometimes exhausting all 10 arm retries. This looks like a property of this specific minimal sim model rather than a bridge bug, but that's unconfirmed; resolving it is explicitly left to **F3 HITL against the real Pixhawk 6X** (real compass, real EKF behavior) rather than further tuning against this airframe.
