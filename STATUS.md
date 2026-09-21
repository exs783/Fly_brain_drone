# Status and next steps

Snapshot: 2026-09-20, git `d5e80f8`. 36 tests pass. Sim is stopped (`docker stop fb-sim`); nothing is running.

## Where we are

Simulation-first stack works end to end. The fly-brain encoder runs on real Gazebo frames, the drone flies in a randomized
find-food task, and a linear decoder was distilled from a PID teacher. **The decoder does not yet fly the task well**: it reaches
the food in 4/10 episodes vs 10/10 for the teacher.

| Milestone (PLAN section 14) | State |
|---|---|
| M1 PX4 SITL hover from a hard-coded setpoint | done (`python -m sim.hover`) |
| M2 flyvis encoder on live sim frames | done (~21 ms/frame on the Mac CPU; food visibility 0.99 acc, food-x R2 0.90 on scripted flights) |
| M3 OpenCV baseline finds food (B5) | **not started** |
| M4 brain -> decoder drives the drone, matching the PID teacher | **run, not met** (4/10 vs 10/10) |
| M5 full brain -> decoder -> VLM -> arbiter beats baseline | not started (mock VLM + arbiter exist) |
| M6 HITL on a real Pixhawk, M7 first flight | not started (needs hardware) |

Ticket status is in the checkboxes of `PLAN.md`. Done: A2-A4, B1-B4, D1-D4, E1-E2. Open: A1 (Jetson), A5/A6 (optional), B5, D5, E3-E5, F1-F6.

## Key numbers

- Decoder, cross-validated over held-out episodes (26 episodes, 6,803 frames): steer R2 0.31, speed 0.58, food-visible acc 0.88 (baseline 0.83).
- Closed loop, same 10 scenarios (`eval/run_episodes.py`): PID teacher 10/10 (mean 9.6 s); camera-only decoder 4/10 (mean 17.1 s); no collisions.
  Decoder in the loop: steer R2 -0.22, sign agreement 62%, visible-accuracy 0.43.
- Why it fails: its confidence does not separate "food visible" (0.68) from "not visible" (0.62), so it never switches to SEARCH; its steer is only
  weakly right when it does see the food; training data was 81% food-visible frames from teacher-driven runs (no search phase, no own mistakes).

## Resume

```
# host Python is 3.12 in .venv312 (pyenv 3.12.11); Docker Desktop must be running: open -a Docker
docker start fb-sim || sim/up.sh                       # PX4 + Gazebo + sim server; wait for "airborne" in `docker logs fb-sim` (the old log lines persist: check the drone with sim.client)
.venv312/bin/python -m sim.hover                       # M1 check
.venv312/bin/python -m eval.run_episodes --policy teacher --n 10 --seed 0
.venv312/bin/python -m eval.run_episodes --policy decoder --n 10 --seed 0
.venv312/bin/python -m decoder.train_decoder collect --n 40 --seed 100   # ~3 min/episode; fit: `... fit` (offline)
.venv312/bin/pytest -q
```

Data that is not in git: `brain/data/` (110 MB pretrained flyvis models, re-download with `flyvis download-pretrained`, see `brain/connectome/README.md`),
`decoder/data/teacher.npz` (raw retina input of the 26 training episodes, regenerate with `collect`), `eval/runs/`.
The trained weights ARE committed: `decoder/weights/reflex_decoder.npz`.

## Gotchas learned the hard way

- Keep the host CPU quiet while the sim runs: heavy torch/sklearn work starves Gazebo and episodes skip with "no frame".
- Never subscribe to the 250 Hz gz IMU in the sim server (pure-python protobuf stalls everything). Truth position comes from the navsat sensor.
- PX4's local `down` estimate has a 1-2 m origin offset in SITL: use `relative_altitude_m` (the bridge does).
- Velocity-only offboard does not hold height or position: the bridge latches altitude when vz = 0; xy still drifts ~1 m/min in hover.
- The sim runs at ~0.6x real time (software rendering, 320x240 @ 20 Hz camera). All timing is in sim time from frame stamps. Yaw response lags the command by ~0.5 s.
- flyvis output cells are motion-driven and colour-blind: food needs luminance contrast (the world uses bright yellow). Its connectome is FlyEM fib25-fib19, not FlyWire.
- Disk was 97% full; on 2026-09-20 other Docker containers/images were removed with Ethan's OK. Docker volumes (Postgres data) were deliberately kept.

## Deviations from PLAN.md

Brain-leads hierarchy instead of the fast/slow default (Ethan's override of 3.1). MAVSDK-Python + a TCP link instead of ROS 2 (B1, B3). Encoder runs on the
Mac, not the Jetson. Collisions are a geometric proxy. Obstacles are fixed; only food position and start heading are randomized.

## Next steps (recommended order)

1. **Offline readout experiments (no sim, about an hour).** Using the stored hexal data: class-balanced confidence, other pooling/feature sets, and the PLAN
   fallback of widening the readout cell set (the 65 flyvis types, not just the 34 output types), scored by held-out-episode CV. Cheap way to find out whether
   the flyvis readout can carry the signal at all before spending sim hours.
2. **DAgger round (about 1.5-2 h of sim).** Roll out the decoder, label every frame with the teacher's reflex, refit on old + new data, rerun the 10-episode
   comparison. Directly targets the missing search phase and off-distribution states.
3. **B5 OpenCV baseline** (fly toward the yellow blob from the camera alone). Gives the non-brain reference that M3 and the E5 claim ("the brain/VLM earns its place") need.
4. **D5 ablations** (raw vs reservoir vs teacher; more/less readout), once the decoder can complete the task.
5. **E3-E5:** `HostedVLM` with prompt + goal-JSON validation, async scheduling with stale-goal fallback, then the end-to-end eval. The VLM can also supply SEARCH/APPROACH mode,
   which would sidestep the confidence problem.
6. **Cleanups worth doing before hardware:** horizontal geofence in the arbiter/bridge, steadier hover (position hold), randomize obstacles, measure the encoder on the Jetson (A1),
   decide ROS 2 vs MAVSDK for the Jetson bridge.
7. **Phase F hardware** only after the sim stack works: needs a Pixhawk/airframe decision (F2) and the safety checklist (F6).

## Decisions needed from Ethan

- If steps 1-2 do not get the decoder near the teacher: keep the connectome-constrained network as the visual front end but add a small trained head, or accept
  it as a research negative and lean on the VLM + OpenCV path for control?
- On-board vs ground-station VLM (F5) and whether the Pixhawk is approved (F2).
