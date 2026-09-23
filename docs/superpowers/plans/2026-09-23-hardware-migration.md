# Hardware Migration (Pixhawk 6X + Jetson) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Granularity note:** this is a milestone-level plan (tasks, steps, deliverables, done-criteria). Before starting a task, expand its steps into 2-5 minute TDD steps with code. Tasks 1-2 and 4 are pure software and can start today; the rest wait on hardware.

**Goal:** Run the unchanged upstream stack (`stack_yolo` / `cv`) on a Jetson driving a Pixhawk 6X, safely, up to a supervised autonomous find-food flight.

**Architecture:** Only two seams change (PLAN.md §9.5): a hardware server replaces `sim/server.py` (real camera + `PymavlinkBridge` behind the same wire format, so `SimClient` and every policy run untouched), and a truth-free flight loop replaces `eval/run_episodes.py` (whose metrics need Gazebo ground truth). Safety lives in PX4 parameters and RC hardware first, stack-side watchdogs second.

**Tech Stack:** Python 3.10-3.12, pymavlink, PX4 v1.15.4 (same as SITL image), OpenCV/GStreamer capture, ultralytics YOLOv8n (TensorRT/ONNX export on Jetson), flyvis + torch (JetPack build), QGroundControl.

**Spec:** `PLAN.md` §9.5 (setpoint contract), §12 (Phase F), `STATUS.md` (current state, open items 3-5).

## Global Constraints

- Only the PX4 bridge and camera source may know hardware specifics; policies stay sim/hardware agnostic (PLAN §9.5 rule).
- Deployed policies must not read `truth` or `food` header fields.
- Setpoint stream: fixed 20 Hz to PX4 OFFBOARD (PLAN §8 risk: OFFBOARD disarms if the rate drops).
- Camera contract: RGB uint8, 160x120 @ 20 Hz (STATUS.md finding 5). OpenCV returns BGR; flip before use (same trap as ultralytics, STATUS memory).
- Flight firmware must match SITL: PX4 v1.15.4 (`docker/sim.Dockerfile` `PX4_TAG`).
- Props stay OFF until Task 9 is signed off. Every flight step is reversible and supervised.
- Mac disk is tight: check `df -h ~` before large installs.

## Review Focus

Failure modes the tasks don't obviously exercise; each is pinned by a test in the owning task.

1. **Stale or repeated frames** (camera stalls, USB hiccup): policy must not act on a frame older than 200 ms; hold hover instead. Owner: Task 2.
2. **Frame channel order / size wrong** (BGR, 640x480 from the camera): silent zero detections. Owner: Task 2.
3. **EKF not ready** (`pos` NaN/absent, no GPS/flow/compass lock): must refuse to arm, not take off. Owner: Task 4.
4. **Lighting / target appearance**: `blob_state` thresholds the exact sim colour (255,217,0) and `FOOD_RADIUS_M = 0.4` is hardcoded; real light breaks both. Owner: Task 6.
5. **Jetson process crash or MAVLink link loss mid-flight**: PX4 must fail safe on its own, independent of the stack. Owner: Task 5.

---

## Decisions (2026-09-23)

- Task 9 uses a props-off bench test with real sensors instead of HITL. Accepted.
- First flights use `cv` (12/12 in sim), not `stack_yolo`. `stack_yolo` is promoted only after Task 6 numbers exist.
- First flights are outdoor with GPS: no optical-flow sensor needed; Task 5 keeps GPS-based geofence/RTL params.
- Hardware owned: all of it (RC set, GPS, Jetson, camera). No purchasing blocker; Task 8 can start immediately.

## Order and gates

| # | Task | Needs hardware | Depends on | Gate it unlocks |
|---|------|----------------|------------|-----------------|
| 1 | Truth-free deployment audit | no | none | policies safe to deploy |
| 2 | Hardware server + flight loop | no (fake camera in SITL) | 1 | stack runs off-sim |
| 3 | Jetson image + timing | Jetson | 1, 2 | 20 Hz budget proven |
| 4 | Bridge hardening | no (SITL), then Pixhawk | 2 | stable OFFBOARD, safe arm |
| 5 | Safety layer | Pixhawk + RC | 4 | may spin props |
| 6 | Real-camera perception | camera + target | 3 | detector works outside Gazebo |
| 7 | Decoder shadow mode | Jetson | 3, 6 | decoder data on real footage |
| 8 | Airframe build (F1) | parts | none (parallel) | can bench/tether |
| 9 | Bench test props-off (F3) | Pixhawk + Jetson | 4, 5, 8 | props-on approval |
| 10 | Flight ladder (F6) | full drone | 6, 9 | autonomous find-food |

Task 8 is independent and can run in parallel from day one; it is the long pole if parts must be ordered or printed.

---

### Task 1: Truth-free deployment audit

**Files:**
- Create: `tests/test_deploy_no_truth.py`
- Modify: `eval/policies.py`, `decoder/policy.py` only if the test finds a leak

**Consumes:** `eval/policies.py` `POLICIES`, `sim.client.make_setpoint`
**Produces:** `tests/test_deploy_no_truth.py::test_policy_runs_without_truth` for each deployable policy

Known from the code read: `truth`/`food` are used only by the teacher (`eval/policies.py:13`) and `decoder/train_decoder.py:62` (training). `cv`/`stack_yolo` get range from pixels (`cv_vlm.py:blob_state`), so this task was expected to mostly confirm. Result: `DecoderPolicy.__call__` (used by `decoder`/`stack`/`stack_yolo`) read `truth`/`food` for its shadow-teacher log and crashed without them; fixed in `decoder/policy.py`. `cv` was already clean. DONE 2026-09-23, suite 55/55.

- [x] Write a test that builds each deployable policy (`cv`, `stack`, `stack_yolo`, `decoder`) and feeds it a synthetic frame + a header with `truth` and `food` **removed**; assert it returns a valid setpoint (`config.validate`).
- [ ] Run; any KeyError is a leak. Fix at the shared point (the ctx builder), not per policy.
- [ ] Add a second test that poisons `truth`/`food` with NaN and asserts the setpoint is unchanged (proves they are never read).
- [ ] Commit.

**Deliverables:** passing test; one-line list in STATUS.md of which policies are deployable (teacher is sim-only).
**Done when:** `pytest tests/test_deploy_no_truth.py` green for all four policies.

---

### Task 2: Hardware server + truth-free flight loop

**Status 2026-09-23:** code + unit tests DONE (`hardware/camera.py`, `hardware/fly.py`, `tests/test_hardware_fly.py`, suite 63/63). **Ruling:** no TCP `hardware/server.py`; camera, policy and bridge run in one process on the Jetson (`fly.py`), because a localhost socket only re-serialises frames between two things that share a machine. Cost if wrong: if semantics move to a ground station (F5 alternative), add the TCP wrapper then (~50 lines, wire format in `sim/server.py`). Stale-frame guard, BGR->RGB, no-takeoff abort, camera-lost land and land-on-exception are all tested. **SITL end-to-end DONE 2026-09-23** (`fly.py --bridge mavsdk --policy cv --replay sim/out/replay_blob.npz` in a `sim/sitl.sh` container): arm -> HOLD -> OFFBOARD -> land -> disarmed; 401 log rows over 19.9 s, loop 20.0 Hz median (p5 19.5 Hz), capture-to-command latency median 2.1 ms / max 3.8 ms. **Ruling:** run with the MAVSDK bridge, not `PymavlinkBridge`: pymavlink again failed to arm (10 attempts, "Compass Sensor 0 missing" / EKF preflight flakes, the known open item); this proves the loop, not the pymavlink bridge, which is Task 4/9. Found and fixed on the way: `fly()` never sent land when `bridge.start()` raised after arming (now always tries, never masks the original error); `FakeCamera` burst-replayed frames after a long arm. **Task 4 must add:** `PymavlinkBridge.land()` raises AttributeError (`_task`) if `start()` did not finish, so land-on-failed-start silently does nothing on the real bridge.

**Files:**
- Create: `hardware/server.py` (same wire format as `sim/server.py`: `[4B len][JSON header][RGB]`, header without `truth`/`food`), `hardware/camera.py` (`Camera` with `read() -> (t, rgb160x120)`; `FakeCamera` replays a video/PNG dir), `hardware/fly.py` (policy loop + logging, no metrics), `config/default.yaml` (new `hardware:` block: device, link URL, baud, frame max age)
- Test: `tests/test_hardware_server.py`

**Consumes:** `PymavlinkBridge(cfg)` (`.pos`, `.yaw_deg`, `.mode`, `set_setpoint`, `start`, `land`), `SimClient`, `POLICIES`
**Produces:** `python -m hardware.server` and `python -m hardware.fly --policy stack_yolo`; `Camera.read()` contract above

- [ ] Test: a `FakeCamera` feeding a recorded sim frame sequence through `hardware.server` to a real `SimClient` yields the same `(header, rgb)` shape as the sim (no `truth`).
- [ ] Implement `Camera` (OpenCV/GStreamer; CSI or USB per config), `cv2.cvtColor` BGR->RGB, `INTER_AREA` resize to 160x120. Test asserts channel order using a pure-red image (Review Focus 2).
- [ ] Add a frame-age guard: if newest frame is older than `hardware.frame_max_age_s` (0.2), send a zero-velocity hover setpoint and log (Review Focus 1). Test with a `FakeCamera` that stalls.
- [ ] `fly.py`: loop `next_frame -> policy.step -> send_setpoint`; write a log (JSONL: t, frame_id, pos, setpoint, mode, latency) and MP4; stop on land command or Ctrl-C and always call `land()` in `finally`; abort and log "no takeoff" if `pos` height has not risen 10 s after takeoff (STATUS next-step 3).
- [ ] Run end-to-end in SITL: `FakeCamera` replay + real SITL `PymavlinkBridge` (`sim/sitl.sh`), confirm the loop arms, sends setpoints at 20 Hz, and lands.
- [ ] Commit.

**Deliverables:** hardware server, flight loop, `hardware:` config, fake-camera SITL run with a log file.
**Done when:** `fly.py --policy cv` runs a full arm -> hold -> land in SITL from replayed frames, measured setpoint rate >= 19 Hz, stale-frame test and channel-order test green.

---

### Task 3: Jetson image and timing (needs Jetson)

**Files:**
- Create: `docker/jetson.Dockerfile` (or a venv script if containers are awkward on JetPack), `hardware/bench_timing.py`
- Modify: `pyproject.toml` only if a dependency pin is needed

**Consumes:** `hardware/server.py`, `brain/flyvis_encoder.py` `encode()`, `semantic/yolo_vlm.py`
**Produces:** measured latency table (encoder, YOLO, policy step, full loop) committed to STATUS.md; TensorRT/ONNX YOLO export if needed

- [ ] Record JetPack version, Python version, free disk; confirm Python satisfies `>=3.10,<3.13` (flyvis limit).
- [ ] Install torch (NVIDIA aarch64 wheel), flyvis, ultralytics; run `pytest -q` on the Jetson (encoder test included).
- [ ] `hardware/bench_timing.py`: 500 iterations each of encode (batch 1), YOLO predict, policy step; report p50/p95/max.
- [ ] If YOLO p95 > 20 ms, export to TensorRT/ONNX and re-measure; keep `YoloVLM` interface unchanged. Remember RGB->BGR flip for ultralytics.
- [ ] Run the full loop at the target 20 Hz for 10 minutes; log CPU/GPU temperature and power mode (`nvpmodel`); confirm no thermal throttling.
- [ ] Commit results.

**Deliverables:** Jetson setup script/Dockerfile, timing table, thermal log.
**Done when:** encoder p95 < 50 ms (PLAN A-acceptance), full policy loop holds 20 Hz for 10 min with p95 step latency < 45 ms and no throttling. If the encoder fails the budget, stop and decide: lower rate, smaller retina input, or drop to `cv` + YOLO only for first flights.

---

### Task 4: Bridge hardening (SITL first, then real Pixhawk)

**Status 2026-09-23:** software half DONE (`tests/test_bridge_hardening.py`, 14 tests). In `PymavlinkBridge`: pre-arm gate `preflight_ok()` (fresh telemetry, finite position, EKF flags for attitude/velocity/abs position, GPS 3D fix + `min_gps_sats`, PX4's own SYS_STATUS pre-arm bit) awaited by `start()` before arming, with `prearm_timeout_s`; setpoint watchdog `_stream_once()` (hover after 0.5 s, LAND once after `setpoint_land_after_s` = 3 s, also if none ever arrives); `land()` safe before/after a failed `start()`; serial link via `mavlink_address` + `mavlink_baud`. **Not achieved in SITL:** the pymavlink bridge still cannot complete arm+climb on `gz_x500_mono_cam` even with the gate (PX4 auto-disarms with "vertical velocity unstable"/"Yaw estimate error" after the SYS_STATUS bit already read healthy), so the gate is unit-tested, not proven against the flake; that item stays with the real Pixhawk. **Remaining (hardware):** props-off connection from the Jetson, arm/disarm, OFFBOARD held 5 min, and verifying ESTIMATOR_STATUS/GPS_RAW_INT/SYS_STATUS actually arrive on the real link (the bridge requests them at 5 Hz). Unverified assumption: `MAV_SYS_STATUS_PREARM_CHECK` is set by PX4 v1.15.4 (checked only against constants, not observed on the wire).

**Files:**
- Modify: `control/px4_bridge/pymavlink_bridge.py`, `control/px4_bridge/pymavlink_smoke.py`
- Create: `tests/test_bridge_prearm.py`

**Consumes:** `PymavlinkBridge`
**Produces:** `PymavlinkBridge.preflight_ok() -> (bool, str)`, setpoint-rate watchdog, link config from `hardware:` block

- [ ] Test (mock MAVLink stream): `pos` NaN or no EKF-good flags -> `start()` refuses to arm and reports why (Review Focus 3).
- [ ] Implement pre-arm gate reading `SYS_STATUS`/`EKF_STATUS_REPORT`/`STATUSTEXT`; log every arm-refusal reason.
- [ ] Add setpoint watchdog: if `set_setpoint` not called for 0.5 s, stream zero-velocity hover; if 3 s, request land. Unit test with a fake clock.
- [ ] Support serial link (`/dev/ttyTHS*` at 921600, PX4 `MAV_1_CONFIG`=TELEM2 Onboard) alongside the existing UDP path; both come from config.
- [ ] Open item 4: with the SITL airframe, attempt a clean OFFBOARD hold once more with the gate in place; if compass-less EKF still blocks it, log and defer confirmation to Task 9 (already the plan).
- [ ] On the real Pixhawk (props off): connect from the Jetson, read heartbeat, arm/disarm, stream setpoints, confirm mode reaches OFFBOARD and stays there 5 minutes.
- [ ] Commit.

**Deliverables:** hardened bridge, pre-arm gate, watchdog, serial config, one 5-minute props-off OFFBOARD log from the real Pixhawk.
**Done when:** unit tests green; real Pixhawk holds OFFBOARD 5 min at 20 Hz setpoints with no mode drop; unplugging the stream triggers the watchdog hover then land (verified props-off in QGC).

---

### Task 5: Safety layer (needs Pixhawk + RC)

**Files:**
- Create: `hardware/px4_params.params` (versioned param file), `hardware/bringup/checklist.md`, `hardware/bringup/apply_params.py` (loads params over MAVLink and reads them back)

**Consumes:** QGroundControl, RC transmitter/receiver
**Produces:** a param file plus a written go/no-go checklist

- [ ] Flash PX4 v1.15.4 to the Pixhawk 6X; record firmware hash. Calibrate compass, gyro, accel, radio (QGC).
- [ ] Confirm exact parameter names against the PX4 v1.15 reference before writing the file; expected set: geofence (`GF_*`: hard radius, max altitude, action = return/land), offboard-loss timeout and action (`COM_OF_LOSS_T`, `COM_OBL_RC_ACT` family), RC-loss failsafe (`NAV_RCL_ACT`), low-battery actions (`COM_LOW_BAT_ACT`), mode switch and kill switch mapping (`RC_MAP_*`).
- [ ] `apply_params.py`: set, then read back and diff; fail loudly on any mismatch.
- [ ] Bench-verify each failsafe with props off and QGC open: kill switch stops motor outputs; RC mode switch leaves OFFBOARD instantly; killing the Jetson process triggers the offboard-loss action within the set timeout (Review Focus 5); pulling the RC link triggers RC-loss action.
- [ ] Stack-side: `hardware/fly.py` exits and calls `land()` on frame stall > 1 s, VLM/YOLO exception, or geofence violation from `pos` (defense in depth, not the primary).
- [ ] Write the checklist (pre-flight, props-on, abort criteria, who holds the RC) in `hardware/bringup/checklist.md`.

**Deliverables:** param file with read-back proof, failsafe test log (one line per failsafe: trigger, expected, observed, timestamp), checklist.
**Done when:** every failsafe row passes props-off, twice; checklist reviewed by you. **No prop install before this.**

---

### Task 6: Real-camera perception

**Files:**
- Modify: `semantic/cv_vlm.py` (move `FOOD_RADIUS_M` and colour thresholds to config; add HSV mode), `semantic/yolo_vlm.py`, `config/default.yaml` (`camera_fov_deg`, `food_radius_m`)
- Create: `hardware/calibrate_camera.py`, `semantic/yolo_data_real.py`, `tests/test_calibration.py`

**Consumes:** `Camera`, `blob_state`, `YoloVLM`
**Produces:** measured `camera_fov_deg`, real food dataset with train/val split, fine-tuned `semantic/yolo_weights/food_real.pt`

- [ ] Choose and build the real target (bright, matte, known diameter). Set `food_radius_m` from it (Review Focus 4).
- [ ] Calibrate: measure the real horizontal FOV with a known-width target at a known distance (`calibrate_camera.py`); fix exposure and white balance (no auto) on the capture device; write results to config. Test: a synthetic image at the configured FOV reproduces the expected bearing/range within 5%.
- [ ] Capture >= 500 real frames at the real drone camera height across lighting (indoor, overcast, direct sun, target far/near/absent); label by hand or by an HSV mask with manual spot-checks.
- [ ] Split by session, not by frame (this also closes STATUS open item 2): >= 20% held out.
- [ ] Fine-tune from the sim `food.pt` weights; report held-out precision/recall, and range error on frames with a measured distance.
- [ ] Run `stack_yolo` on a held-out video replay through `FakeCamera` (Task 2) to confirm the loop responds.
- [ ] Commit.

**Deliverables:** calibrated config, dataset + split manifest, weights, metrics report.
**Done when:** held-out recall >= 0.9 at precision >= 0.9 across all lighting sessions; range error within 25% at 1-6 m; false positives per empty-scene minute recorded (target: none).

---

### Task 7: Decoder shadow mode

**Files:**
- Modify: `hardware/fly.py` (add `--shadow round2` option), `eval/compare.py` if needed
- Create: `tests/test_shadow_mode.py`

**Consumes:** `decoder/weights/round2.npz`, `decoder/policy.py`
**Produces:** logs of the decoder's would-be steer/speed next to the driving policy's actual command

- [ ] Test: shadow policy output is logged but never reaches `send_setpoint` (assert on a recording fake sender).
- [ ] Log decoder steer/speed with the driving policy's command each step.
- [ ] Fly recordings (Task 10) or replay real footage; compute agreement (sign match, R2) versus the sim numbers (steer R2 ~0.3, sign ~76%).

**Deliverables:** shadow logs and an agreement report. Decoder stays observe-only until it beats 12/12 `cv` in an outdoor comparison.
**Done when:** test green and one real-footage agreement report exists.

---

### Task 8: Airframe build (F1) - parallel from day one

**Files:** Create `hardware/wiring/`, `hardware/frame/` (STL + notes), `hardware/wiring/bom.md`

- [ ] Bill of materials: frame, 4 motors + ESCs, props (spare set), Pixhawk 6X + GPS/compass, RC receiver + transmitter, telemetry radio, Jetson + power regulator, camera + mount, battery, power distribution, safety switch/kill.
- [ ] Wiring diagram: Pixhawk <-> Jetson (TELEM2 UART, GND, no 5 V back-feed), camera to Jetson, separate clean 5 V for the Jetson, motor/ESC outputs.
- [ ] Print and assemble frame; camera forward-facing, rigid mount (vibration ruins flyvis motion features), vibration-isolate the Pixhawk.
- [ ] Weigh; compute thrust-to-weight >= 2:1 on the bench thrust stand or from motor spec sheet; record CG.
- [ ] Power test: full Jetson stack + Pixhawk on bench power for 30 min, log voltage sag and temperature.

**Deliverables:** BOM, wiring diagram, frame files, weight/CG/thrust sheet, power-test log.
**Done when:** assembled drone passes 30-min bench power test with props OFF.

---

### Task 9: Bench test, props off (F3)

**Files:** Modify `hardware/bringup/checklist.md`; Create `hardware/bringup/bench_log.md`

Note: PLAN F3 says "run the sim against the real Pixhawk (HITL)". PX4 HITL support for Gazebo Harmonic is limited (verify against the v1.15 docs before committing to it). Default here: bench test the real stack on the real Pixhawk with real sensors and no sim; SIH (simulation-in-hardware) as an optional extra. Confirm this substitution before starting.

- [ ] Full stack on the assembled drone, props off: camera -> `stack_yolo` -> setpoints -> Pixhawk. Move the target in front of the camera by hand; confirm `yaw_rate`/`vx` commands and actuator outputs (QGC) respond correctly in sign and magnitude.
- [ ] Run every Task 5 failsafe again on the assembled airframe.
- [ ] Run 30 continuous minutes; log rate, latency, temperature, brown-outs.
- [ ] Review the logs; sign off in `bench_log.md`.

**Deliverables:** bench log with commanded-vs-actuator plots, repeat failsafe table.
**Done when:** commanded direction matches actuator response on all axes; 30-min run with no OFFBOARD drop, no throttle; you sign off props-on.

---

### Task 10: Flight ladder (F6)

**Files:** Create `hardware/bringup/flight_log.md`; use `hardware/fly.py` logs and MP4

Each rung is repeated until clean, and any abort criterion sends you back one rung.

- [ ] **Rung 1:** tethered, props on, manual (RC) hover, no stack.
- [ ] **Rung 2:** manual takeoff, engage OFFBOARD with a **hold-position** stack policy (zero velocity), RC hand on the mode switch; 30 s hovers x 3.
- [ ] **Rung 3:** low and slow: `cv` policy (not `stack_yolo`) with speed cap 0.3 m/s, geofence radius 5 m, altitude 1.5 m, netted or indoor space, target in view.
- [ ] **Rung 4:** target starts out of view (SEARCH scan); geofence widened stepwise.
- [ ] **Rung 5:** 10 logged autonomous find-food flights; fill in success, time to target, path length (a truth-free proxy: the operator marks "reached" from video).
- [ ] After each rung, review the log and MP4 before the next.

**Deliverables:** flight log per rung, 10-run results table, MP4s.
**Done when:** >= 8 of 10 rung-5 flights reach the target with no manual takeover and no geofence trip (PLAN §12 acceptance).

---

## Self-review

- **Spec coverage:** STATUS next-step 3 (no-takeoff flag) -> Task 2 `fly.py`. STATUS item 4 -> Task 4/9. STATUS item 2 -> Task 6. PLAN F1-F6 -> Tasks 8, 9, 4/5, 3/6, 6/3, 10.
- **Open decisions for you:** (a) Task 9 HITL substitution; (b) whether first flights use `cv` (12/12) or `stack_yolo` (9/12 sim); recommendation is `cv` for rung 3 until Task 6 numbers exist; (c) indoor or outdoor first flights (GPS-less indoor needs an optical-flow sensor and changes Task 4/5); (d) what hardware you already own (RC set, GPS, Jetson model, camera).
