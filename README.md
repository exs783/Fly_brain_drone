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
