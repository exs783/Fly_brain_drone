# Fly-Brain-Guided Autonomous Drone — Implementation Plan

> **Handoff document for Claude Code.** This is the authoritative plan for the project. Read it top to bottom before writing code. Treat Section 3 (Design Decisions) and Section 9 (Interface Contracts) as the contract everything else must respect. When a phase begins, re-read that phase's section and its acceptance criteria, then work ticket by ticket. Update the "Status" checkboxes as you go.
>
> **Author:** Ethan · **Date:** 2026-09-20 · **Scope:** research + implementation · **Brain approach:** connectome-constrained network

---

## 1. What we are building (one paragraph)

An autonomous flight-control *policy* for a small drone, built from two cooperating systems layered on top of a conventional flight controller (Pixhawk running PX4). A **connectome-constrained neural network inspired by the FlyWire fly-brain connectome** consumes the camera feed and produces fast, reflexive visuomotor signals (a "goal heading" / steer-and-speed intent). A **vision-language model (VLM)** consumes the same imagery plus the network's intent and makes slow, semantic decisions ("that green blob is the food — approach it"; "no target visible — search"). Their combined output is translated into standard PX4 offboard setpoints. The Pixhawk keeps the aircraft physically stable; our stack only *guides* it. Development is simulation-first in **Gazebo + PX4 SITL** on a **Jetson**, and only after the sim task (find a piece of "food") works end-to-end do we move to physical hardware, most of which will be 3D-printed.

---

## 2. How this maps to the six stated project phases

| # | Your phase (verbatim intent) | Where it lives in this plan |
|---|------------------------------|-----------------------------|
| 1 | Gather data + train the network based on the scanned fly brain | **Phase A** (§7) |
| 2 | Gazebo sim with a basic task (identify food) | **Phase B** (§8) |
| 3 | Encode camera frames as activity → run network → read out descending-neuron activity | **Phase C** (§9-plan, folds into A+B) |
| 4 | Train a linear decoder to imitate a PID (reservoir computing mimicking a fly brain) | **Phase D** (§10) |
| 5 | Convert decoded JSON into a goal-heading input for the VLM | **Phase E** (§11) |
| 6 | Move the working stack onto a physical drone | **Phase F** (§12) |

Priority order you specified — **training and the communication layer first, physical control last** — is preserved: Phases A–E are all software/sim; Phase F is hardware.

---

## 3. Design decisions to lock before coding (READ THIS)

These are the choices that, if left ambiguous, will cause rework. Each has a **recommended default** so Claude Code can proceed; flag in a PR comment if reality forces a change.

### 3.1 Who leads — the network or the VLM? (Resolve the control-hierarchy inversion)
Your brief contains two statements that point in opposite directions:
- *"The neural network will give high-level commands to guide the VLM."*
- *"The network handles fast reflexive controls while the VLM handles slow semantic decisions."*

These conflict: a *fast reflexive* system does not normally issue *high-level commands* to a *slow semantic* one. The coherent, defensible architecture (and the one supported by the literature in §4) is the **fast/slow reflex-arbitration model**:

- **VLM = slow, semantic, low-frequency (~0.5–2 Hz).** Decides *what the mission is right now*: pick/confirm a target, choose a behavior mode (SEARCH, APPROACH, INSPECT, ABORT), emit a coarse desired heading/altitude and a speed cap.
- **Fly-brain network = fast, reflexive, high-frequency (~20–50 Hz).** Turns raw optic flow / visual motion into immediate corrections: obstacle avoidance, looming escape, visual stabilization, fixation on a salient object. It does **not** reason about "food"; it reacts.
- **Arbiter/fusion layer** combines them: the VLM sets the *goal*; the network's reflexes *modulate* it (e.g., veto a heading that flies into an obstacle). Output → PX4 setpoints.

> **Recommended default:** implement the fast/slow model above. Keep your original "network emits a goal heading that seeds the VLM" idea as a **secondary data path** (Phase E), i.e. the network's decoded intent is *one input* to the VLM's prompt, not the master controller. This satisfies both of your sentences without an incoherent hierarchy. **Ethan: confirm or override.**

### 3.2 What "run the scanned fly brain" concretely means
The full FlyWire connectome (~140k neurons) is a *wiring diagram*, not a runnable dynamical model out of the box. Two tractable interpretations (you chose connectome-constrained):

- **Recommended — connectome-constrained network (flyvis path).** Use the FlyWire/optic-lobe connectivity as *fixed structure* and learn the dynamics/weights. The **`TuragaLab/flyvis`** PyTorch package is exactly this: a connectome-constrained deep mechanistic network of the fly *visual system*, trained on video, that predicts single-neuron activity. It is our visual front end.
- **Important gap to design around:** `flyvis` models the **optic lobe / visual system only** — it does **not** include descending neurons (DNs). The "read out descending-neuron activity" step therefore cannot come straight from stock flyvis. See §3.3.

### 3.3 Where "descending-neuron activity" comes from
Descending neurons (~1,300+ cells that carry brain commands to the ventral nerve cord/motor system) are the biological analog of "motor intent." Options, cheapest first:

- **D-lite (recommended for Phases A–E):** treat a chosen set of *late-stage flyvis output cells* (e.g. lobula/lobula-plate projection neurons and optic-flow-sensitive tangential cells) as **proxy descending signals**. Train the decoder (Phase D) to map their activity → control. This is honest reservoir computing on connectome-constrained dynamics and is fully achievable now.
- **D-full (stretch / research-grade):** build a whole-brain connectome-constrained recurrent network from the FlyWire graph (via **Codex**/`flybrain`-style LIF sims) that *includes* real DNs, then read out the actual DN population. Much heavier; keep as a Phase-C research spike, not a blocker.

> **Recommended default:** ship **D-lite**. Document the proxy explicitly so the biology claim stays accurate ("descending-neuron-*inspired* readout").

### 3.4 Other locked defaults
| Decision | Default | Note |
|---|---|---|
| Sim | **PX4 SITL + Gazebo (Harmonic/`gz`)** | matches Jetson + Pixhawk target; ArduPilot is the fallback if you end up on the simpler flight controller |
| Middleware | **ROS 2 (Humble/Jazzy)** + `px4_ros_com`/`micro-XRCE-DDS`; MAVSDK-Python as the simpler alternative | |
| Control interface to PX4 | **OFFBOARD mode, setpoints streamed ≥ 2 Hz (target 20 Hz)** | PX4 disarms if the stream stalls |
| DL framework | **PyTorch** | flyvis is PyTorch |
| VLM | **pluggable behind an interface** (§9.4): a hosted API for sim dev, a small local VLM for on-board | decide the on-board model in Phase F |
| Language | **Python** for brain/VLM/decoder; ROS 2 nodes in Python (rclpy) first, C++ only if latency forces it | |
| "JSON goal" | canonical schema in **§9** | every module speaks this schema |

---

## 4. Research grounding (why this is feasible)

**Connectome-constrained modeling.** Lappalainen, Turaga et al., *"Connectome-constrained networks predict neural activity across the fly visual system,"* Nature 2024 — a deep mechanistic network whose connectivity is fixed by the connectome and whose dynamics are trained; it predicts single-neuron responses across the optic lobe. Reference implementation: **`TuragaLab/flyvis`** (PyTorch, pip-installable, tutorials + pretrained models). This is the backbone of Phase A/C.

**The connectome itself.** **FlyWire** (`flywire.ai`, browse via **Codex**) is the complete adult *Drosophila* brain connectome (~140k neurons, whole-brain annotation/cell typing, Nature 2024). This is the wiring source of truth. `snedea/flybrain` (139k-neuron LIF sim of the FAFB/FlyWire connectome) is a useful reference for the D-full spike.

**Descending → motor.** Recent MANC (Male Adult Nerve Cord) connectome work maps how descending input becomes motor output, and comparative work catalogs descending/ascending neurons. Useful if you pursue D-full; for D-lite it just justifies the "descending readout" framing.

**VLM-guided flight.** Active area: *GRaD-Nav++*, *UAV-VLN*, and *Grounded Vision-Language Navigation for UAVs with Open-Vocabulary Goal Understanding* (2025) all show VLMs turning language/goals + imagery into UAV navigation intent. Confirms the VLM-as-semantic-layer design and gives baselines to compare against.

**Drone stack.** PX4 SITL + Gazebo + ROS 2 offboard control with a Jetson companion computer is a standard, well-documented pattern (PX4 docs; many open reference repos). No novel infrastructure required.

*(Full URLs in §14.)*

---

## 5. System architecture

```
                 ┌──────────────────────────────────────────────────────┐
   Camera ──────►│  PERCEPTION FRONT END                                 │
  (sim: Gazebo   │  frame grabber → resize/normalize → flyvis encoder    │
   cam topic;    │  (connectome-constrained network, ~20-50 Hz)          │
   real: CSI)    │      └─ emits: neural_activity[t]  (late-stage cells) │
                 └───────────────┬──────────────────────────────────────┘
                                 │ neural_activity
              ┌──────────────────┴───────────────────┐
              ▼ (fast path, 20-50 Hz)                 ▼ (also to VLM, §3.1 secondary path)
   ┌─────────────────────────┐          ┌───────────────────────────────────┐
   │ REFLEX DECODER (Phase D)│          │ VLM SEMANTIC LAYER (~0.5-2 Hz)     │
   │ linear/reservoir readout│          │ input: frame + neural_activity     │
   │ activity → reflex JSON   │         │        + mission prompt            │
   │ (steer, speed, avoid)   │          │ output: goal JSON                  │
   └───────────┬─────────────┘          │ (mode, target, desired_heading,   │
               │ reflex JSON            │  altitude, speed_cap)              │
               │                        └───────────────┬───────────────────┘
               │                                        │ goal JSON
               ▼                                        ▼
          ┌──────────────────────────────────────────────────┐
          │ ARBITER / FUSION (fast loop)                      │
          │ combine goal (slow) + reflex (fast) → setpoint    │
          │ safety: geofence, obstacle veto, speed clamp      │
          └───────────────────────┬──────────────────────────┘
                                  │ setpoint JSON
                                  ▼
          ┌──────────────────────────────────────────────────┐
          │ PX4 BRIDGE (ROS2/px4_ros_com or MAVSDK)           │
          │ OFFBOARD setpoints @ 20 Hz  ◄──────── telemetry   │
          └───────────────────────┬──────────────────────────┘
                                  ▼
                         Pixhawk / PX4  →  motors (stabilization)
```

**Timing budget (target).** Perception+decoder inner loop ≤ 50 ms (≥20 Hz). VLM outer loop 0.5–2 Hz (async; its last goal is cached and reused between updates). PX4 setpoint stream fixed at 20 Hz regardless of VLM cadence — the arbiter always has a fresh reflex + a cached goal.

---

## 6. Repository layout

```
flybrain-drone/
├── README.md
├── PLAN.md                      # this file
├── pyproject.toml / environment.yml
├── docker/                      # reproducible sim + Jetson images
│   ├── sim.Dockerfile
│   └── jetson.Dockerfile
├── config/
│   ├── default.yaml             # all tunables (loop rates, topics, thresholds)
│   └── schemas/                 # JSON Schema files for every interface in §9
├── brain/                       # Phase A + C
│   ├── flyvis_encoder.py        # frame -> neural activity
│   ├── connectome/              # FlyWire data loaders, cell-type maps, D-full spike
│   └── train/                   # training scripts, configs, checkpoints/
├── decoder/                     # Phase D
│   ├── reservoir.py             # reservoir + linear readout
│   ├── train_decoder.py         # imitate PID; ridge/least-squares fit
│   └── pid_reference.py         # the PID teacher we distill
├── semantic/                    # Phase E
│   ├── vlm_client.py            # pluggable VLM interface (§9.4)
│   ├── prompt.py                # prompt templates, goal-JSON parser/validator
│   └── mock_vlm.py              # deterministic stub for CI
├── control/
│   ├── arbiter.py               # fuse goal + reflex, safety clamps
│   └── px4_bridge/              # ROS2 nodes or MAVSDK wrappers
├── sim/                         # Phase B
│   ├── worlds/                  # Gazebo worlds incl. the "food" object
│   ├── launch/                  # PX4 SITL + Gazebo + stack bringup
│   └── scenarios/               # scripted eval episodes
├── eval/
│   ├── metrics.py               # success rate, time-to-food, path length...
│   └── record.py                # rosbag/telemetry logging, video capture
├── hardware/                    # Phase F
│   ├── cad/                     # 3D-print STLs / source
│   ├── wiring/                  # Pixhawk <-> Jetson <-> camera pinouts
│   └── bringup/                 # HITL, first-flight checklists
└── tests/                       # unit + integration + sim smoke tests
```

---

## 7. Phase A — Data + connectome-constrained network

**Goal:** a runnable `flyvis_encoder` that turns a camera frame (or short clip) into a vector of neural activity, using connectome-constrained structure, with a reproducible training/eval story.

**Tickets**
- [ ] A1. Stand up the Python env; `pip install flyvis` (or from source); run its optic-flow tutorial notebook headless to confirm the toolchain works on the Jetson. **[Mac only: encoder runs, flyvis installed on Python 3.12; Jetson not yet tested]**
- [x] A2. Download/cache the connectome data flyvis needs; document provenance (FlyWire/optic-lobe). Add a `brain/connectome/README.md` with dataset versions and licenses. **[done: see `brain/connectome/README.md`; note the flyvis connectome is FlyEM fib25-fib19, not FlyWire]**
- [x] A3. Load a **pretrained** flyvis model; write `flyvis_encoder.encode(frame) -> activity` wrapping it (input preprocessing = grayscale/hex-lattice mapping per flyvis conventions; keep it a documented function). **[done: `brain/flyvis_encoder.py`, ~21 ms/frame on Mac CPU]**
- [x] A4. Decide and document the **readout cell set** (§3.3 D-lite): which late-stage cell types constitute `neural_activity`. Emit as a named, ordered vector. **[done: model's 34 output cell types x 3x3 grid = 306 values; verified on real sim frames]**
- [ ] A5. (Optional research spike, timeboxed) A "D-full" notebook: load a FlyWire subgraph via Codex export / `flybrain`, run a small LIF sim, confirm you can identify DN populations. Do **not** block on this.
- [ ] A6. Training path: if pretrained weights suffice for sim, skip retraining; otherwise fine-tune flyvis on task-relevant stimuli (moving colored objects on cluttered backgrounds resembling the Gazebo world). Save checkpoints under `brain/train/checkpoints/`.

**Interfaces produced:** `neural_activity` vector (§9.1).

**Acceptance criteria**
- `flyvis_encoder.encode()` runs on a Gazebo frame in < 50 ms on the Jetson (batch=1) and returns a fixed-length, documented vector.
- A notebook shows the readout cells responding differently to "food present / centered" vs "absent" — i.e. the signal the decoder will need actually exists.

**Risks:** flyvis input assumptions (hexagonal ommatidial lattice, luminance) differ from a raw RGB drone camera → A3 must include an honest image→retina mapping, not a hand-wave. Jetson inference speed → measure early (A1).

---

## 8. Phase B — Gazebo simulation + the "find food" task

**Goal:** a launchable sim where a PX4-SITL quad flies in a Gazebo world containing a "food" object, with the camera streaming to our stack and setpoints flowing back.

**Tickets**
- [x] B1. PX4 SITL + Gazebo bringup via a single launch file; confirm arm + OFFBOARD takeoff + hover using a *hard-coded* setpoint publisher (no brain yet). This is the "hello world" that proves the control loop. **[done via MAVSDK-Python, not ROS 2: `sim/up.sh` then `python -m sim.hover`]**
- [x] B2. Build a Gazebo world: ground plane, a few obstacles, and a distinct **"food" object** (e.g. a brightly colored sphere) placed at randomizable positions. **[done: `sim/worlds/food.sdf` + `sim/scenarios.py`; per-episode random food position (annulus, obstacle-clear) and start heading; obstacles are fixed]**
- [x] B3. Wire the sim camera to a ROS 2 topic; verify `flyvis_encoder` consumes it live. **[done over a TCP link (`sim/server.py`/`sim/client.py`) instead of a ROS 2 topic]**
- [x] B4. Implement `eval/scenarios`: scripted episodes (random food/drone start) + `eval/metrics.py` (success = drone within R of food within T seconds; also time-to-food, path length, collisions). **[done: `eval/metrics.py`, `eval/run_episodes.py`, `eval/record.py`; collisions are a geometric proxy; 5/5 for a ground-truth pursuit reference, 0/1 for hover]**
- [ ] B5. Baseline controller: a simple "fly toward the reddest blob" OpenCV policy → gives a non-brain baseline to beat and validates the whole loop before the brain is plugged in.

**Interfaces produced:** camera topic, `setpoint` consumer (§9.5), episode/metrics format.

**Acceptance criteria**
- One command launches sim + stack; the baseline policy reaches the food in ≥ X% of N randomized episodes (set X in `config`).
- Telemetry + video of an episode are recorded to `eval/`.

**Risks:** PX4 OFFBOARD stalls/disarms if setpoint rate drops → the bridge must stream at fixed 20 Hz from day one (B1).

---

## 9. Interface contracts (the "communication layer" — your priority)

Every module speaks these JSON schemas. Put JSON Schema files in `config/schemas/` and validate at every boundary. **Do not let modules invent their own formats.**

### 9.1 `neural_activity` (brain → decoder, brain → VLM)
```json
{
  "t": 1234.567,                       // sim/wall time, seconds
  "cell_order": ["T4a","T4b","LPLC2"], // documented, fixed ordering
  "activity": [0.12, -0.03, 0.88],     // same length/order as cell_order
  "frame_id": 5821
}
```

### 9.2 `reflex` (decoder → arbiter) — the "decoded JSON"
```json
{
  "t": 1234.567,
  "steer": 0.34,          // [-1,1] yaw-rate intent, + = right
  "speed": 0.6,           // [0,1] forward-speed intent
  "climb": 0.0,           // [-1,1] vertical intent
  "avoid": {"active": false, "vector": [0,0,0]},
  "confidence": 0.7
}
```

### 9.3 `goal` (VLM → arbiter; the "goal heading given to the VLM" is 9.3 fed back as input)
```json
{
  "t": 1230.0,
  "mode": "APPROACH",              // SEARCH | APPROACH | INSPECT | HOLD | ABORT
  "target": {"label": "food", "bearing_deg": 15.0, "seen": true},
  "desired_heading_deg": 30.0,
  "desired_altitude_m": 2.0,
  "speed_cap": 0.5,
  "rationale": "green sphere lower-left; turning toward it"
}
```

### 9.4 VLM client interface (pluggable)
```python
class VLMClient(Protocol):
    def decide(self, frame: Image, neural_activity: dict,
               mission: str, last_goal: dict) -> dict:  # returns a `goal` (9.3)
        ...
```
Implementations: `HostedVLM` (API, for sim dev), `LocalVLM` (on-board, Phase F), `MockVLM` (deterministic, for CI). The **decoded reflex/goal-heading is passed in via `neural_activity`/`last_goal`** — this is your Phase-E "convert decoded JSON into a goal-heading input to the VLM."

### 9.5 `setpoint` (arbiter → PX4 bridge)
```json
{
  "t": 1234.567,
  "type": "velocity",             // velocity | position | attitude
  "vx": 0.8, "vy": 0.0, "vz": 0.0,
  "yaw_rate_dps": 20.0,
  "frame": "body"
}
```

**Rule:** the PX4 bridge is the *only* module that knows MAVLink/PX4 specifics. Everything upstream is sim-agnostic and hardware-agnostic. This is what makes Phase F a swap, not a rewrite.

---

## 10. Phase D — Reflex decoder (linear readout imitating a PID; reservoir computing)

**Goal:** map `neural_activity` → `reflex` JSON by **distilling a PID controller** into a linear readout over a reservoir — "reservoir computing that mimics a fly brain."

**Tickets**
- [x] D1. `pid_reference.py`: a hand-tuned PID (or simple pursuit controller) that, given ground-truth target bearing/range from the sim, outputs good `reflex` commands. This is the *teacher*. **[done: `decoder/pid_reference.py`, PD on bearing error; drives the drone to the food in every episode it ran]**
- [x] D2. `reservoir.py`: feed `neural_activity` (optionally through a fixed random recurrent reservoir to add temporal memory) → features. **[done: `decoder/reservoir.py`, 500-unit echo-state reservoir, leak 0.3, radius 0.9]**
- [x] D3. `train_decoder.py`: collect (neural_activity → PID reflex) pairs by flying the PID teacher in sim while recording brain activity; fit a **linear readout** (ridge regression / least squares) from reservoir features to reflex outputs. Save weights. **[done, but weak: held-out-episode CV steer R2 0.31, speed 0.58 (26 episodes); see README]**
- [x] D4. Evaluate: the decoder-driven drone should approach food using only camera→brain→decoder (no ground-truth bearing), matching the PID teacher within tolerance. **[done, not met: camera-only decoder reaches the food in 4/10 episodes vs 10/10 for the PID teacher; see README]**
- [ ] D5. Ablations: linear-on-raw-activity vs reservoir vs teacher. Record numbers in `eval/`.

**Acceptance criteria**
- Decoder reflex correlates with PID teacher (report R²/tracking error).
- Closed-loop success rate approaches the PID baseline on held-out episodes.

**Why this design:** a linear readout keeps the biological-plausibility story (reservoir computing: fixed nonlinear dynamics + trained linear output) and is cheap enough to run at 20–50 Hz on the Jetson.

**Risks:** if readout cells (§3.3) don't carry enough target information, the decoder can't match the PID → this is the key scientific risk; A4/A6 exist to de-risk it. Have a fallback of expanding the readout cell set.

---

## 11. Phase E — VLM semantic layer + goal handoff

**Goal:** the VLM sets mission-level goals; the decoded brain signal feeds it as context; the arbiter fuses fast reflex + slow goal into setpoints.

**Tickets**
- [x] E1. `mock_vlm.py` first — deterministic goals from ground truth — so the fusion/arbiter can be built and CI-tested without a real model. **[done early: `semantic/mock_vlm.py`]**
- [x] E2. `arbiter.py`: fuse `goal` (slow, cached) + `reflex` (fast) → `setpoint`; apply safety clamps (geofence, speed cap, obstacle veto). Fixed 20 Hz output. **[done early: `control/arbiter.py`, brain-leads variant; horizontal geofence not implemented]**
- [ ] E3. `HostedVLM`: real VLM over an API; prompt template in `prompt.py` that takes the frame + a compact summary of `neural_activity`/decoded heading + mission string, and returns valid `goal` JSON (validate; retry/repair on malformed output).
- [ ] E4. Async scheduling: VLM runs off the hot loop; last goal cached; stale-goal timeout → safe default (HOLD/SEARCH).
- [ ] E5. End-to-end sim eval: full stack (brain → decoder → VLM → arbiter → PX4) on the find-food task; compare to the Phase-B baseline and the PID-only Phase-D result.

**Acceptance criteria**
- Full autonomous stack completes the find-food task at ≥ target success rate with no ground-truth inputs (camera only).
- Malformed VLM output never crashes the loop (validated + safe fallback).
- Removing the VLM (SEARCH-only) measurably hurts task success — proving the semantic layer earns its place.

**Risks:** VLM latency/variability; cost of hosted calls during long sim runs (cache aggressively, subsample frames).

---

## 12. Phase F — Physical drone

**Goal:** move the *unchanged* upstream stack onto hardware; only the PX4 bridge and camera source change.

**Tickets**
- [ ] F1. Airframe: 3D-print frame; mount Jetson, camera, Pixhawk; power/ESC/motor wiring; document in `hardware/`.
- [ ] F2. Flight controller: **Pixhawk + PX4** (primary). If the Pixhawk isn't approved, target the simpler flight controller you already have — keep the PX4 bridge behind the §9.5 interface so this is a bridge swap, not a stack rewrite (ArduPilot/MAVLink fallback noted in `config`).
- [ ] F3. **HITL** (hardware-in-the-loop): run the sim against the real Pixhawk before any propellers spin.
- [ ] F4. Camera bringup on Jetson (CSI/USB) → same ROS topic contract as sim.
- [ ] F5. On-board VLM decision: benchmark a small local VLM on the Jetson vs keeping semantics on a ground station over telemetry; pick per latency/power budget.
- [ ] F6. First-flight protocol: tethered/props-off → manual-override-ready hover → low-and-slow autonomy, with a hard kill switch and geofence. Checklist in `hardware/bringup/`.

**Acceptance criteria**
- HITL reproduces sim behavior.
- Manual override + geofence + kill switch verified *before* autonomous flight.
- A logged autonomous find-food (or analog) flight outdoors/in a netted space.

**Risks (highest of the project):** real optics vs flyvis retina mapping; Jetson thermal/power under full stack; safety. Treat every first-flight step as reversible and supervised.

---

## 13. Testing & verification strategy

- **Unit:** schema validation for §9 at every boundary; decoder math; arbiter clamps.
- **Integration (headless CI):** brain → `MockVLM` → arbiter → fake PX4; assert setpoints stay in-bounds and the loop holds 20 Hz.
- **Sim smoke test:** one scripted episode must pass on every commit (fast, deterministic seed).
- **Sim regression:** N randomized episodes nightly; track success rate / time-to-food / collisions over time in `eval/`.
- **Scientific verification (do not skip):** for each of A4, D4 — a notebook showing the *signal actually exists* (readout cells discriminate the target; decoder tracks PID). If these fail, the biology story is decorative; surface it rather than papering over.
- **Safety verification (Phase F):** HITL, override, geofence, kill switch — all checked and logged before autonomous flight.

---

## 14. Milestones, sequencing, references

**Suggested milestone order** (each is a demo-able checkpoint):
1. **M1** PX4 SITL hover from a hard-coded setpoint (B1).
2. **M2** flyvis encoder runs on live sim frames (A3 + B3).
3. **M3** OpenCV baseline finds food in sim (B4/B5).
4. **M4** brain → decoder drives the drone to food, matching a PID teacher (D4).
5. **M5** full brain → decoder → VLM → arbiter autonomy beats baseline (E5).
6. **M6** HITL parity on real Pixhawk (F3).
7. **M7** first supervised autonomous flight (F6).

**Parallelizable:** brain (Phase A) and sim/bridge (Phase B) can proceed at once; they meet at M2. Keep the §9 contracts frozen so parallel work integrates cleanly.

### References
- Connectome-constrained network (Nature 2024): https://www.nature.com/articles/s41586-024-07939-3 · PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC11525180/ · Janelia: https://www.janelia.org/publication/connectome-constrained-networks-predict-neural-activity-across-the-fly-visual-system
- **flyvis** code: https://github.com/TuragaLab/flyvis
- FlyWire / Codex connectome: https://flywire.ai/ · https://codex.flywire.ai/ · whole-brain annotation (Nature 2024): https://www.nature.com/articles/s41586-024-07686-5
- LIF sim of the FlyWire connectome (reference): https://github.com/snedea/flybrain
- Descending→motor (MANC): https://www.nature.com/articles/s41586-026-10735-w · comparative DN/AN: https://www.nature.com/articles/s41586-025-08925-z
- VLM UAV navigation: https://arxiv.org/abs/2506.10756 · GRaD-Nav++: https://arxiv.org/html/2506.14009v2 · UAV-VLN: https://arxiv.org/html/2504.21432v1
- PX4 simulation & ROS 2: https://docs.px4.io/main/en/simulation/ · https://docs.px4.io/main/en/ros2/user_guide

### Glossary
- **Connectome** — wiring diagram of a nervous system. **FlyWire** — the complete adult fruit-fly brain connectome.
- **Connectome-constrained network** — an ANN whose connectivity is fixed by the connectome; only dynamics/weights are learned.
- **Descending neurons (DNs)** — cells carrying brain commands to the motor system; our biological analog of "control intent."
- **Reservoir computing** — fixed nonlinear recurrent dynamics + a trained linear readout.
- **OFFBOARD / SITL / HITL** — PX4 external-setpoint mode / software-in-the-loop sim / hardware-in-the-loop sim.

---

## 15. First actions for Claude Code
1. Confirm the §3.1 control hierarchy with Ethan (or proceed on the recommended default and note it).
2. Scaffold the repo per §6; commit the §9 JSON Schemas first.
3. Do **M1** (PX4 SITL hover) and **M2** (flyvis on live frames) in parallel — these de-risk the two hardest unknowns (control loop + retina mapping) before any brain/VLM logic is written.
