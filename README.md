# cuas-sim

Modular role-based swarm autonomy, comms-gated airborne C2, and a truth-isolated 50 Hz counter-UAS arena.

Most multi-drone sims quietly cheat: policies read ground-truth enemy coordinates out of the simulator's state array, radio links never drop behind terrain ridges, and every drone runs a big handwritten `if/else` waypoint script. I built `cuas-sim` to test what happens when you strip all of those shortcuts out and force a heterogeneous swarm (`STRIKE`, `DECOY`, `ISR`) to coordinate through actual sensor and radio physics.

Each drone runs a small neural network loaded dynamically for its role/payload. No drone knows where Blue's radars or bunkers actually are — pre-mission intelligence starts with `±160 m` of position error. To hit a `4–8 m` target behind a `320 m` mountain ridge defended by Pulse-Doppler radar and 22G ProNav interceptors, the airborne ISR drone has to climb into EO/IR line-of-sight, refine the target fix (`±8–10 m`), and broadcast a `SwarmOrder` over an unjammed Friis RF link while RF-loud Decoys bait the interceptor magazine empty. **All results below are simulated under stated notional parameters.**

<p align="center">
  <img src="docs/assets/split-screen-studio.gif" width="880" alt="Decoupled Three.js Split-Screen Replay Studio: Engineering C2 view on the left, Cinematic 3D view on the right"><br>
  <em>Decoupled Three.js Replay Studio in Split-Screen mode — NATO MIL-STD-2525 C2 symbology, radar viewshed blind zones, EKF covariance ellipsoids, and ESM bearing rays (left) synchronized with 3D terrain, contrails, and terminal engagements (right).</em>
</p>

<p align="center">
  <img src="docs/assets/marl-killchain-replay.gif" width="460" alt="Animated kill-chain reconstruction of held-out seed 1001">
  <img src="docs/assets/baseline-split.gif" width="400" alt="Baseline split-screen replay"><br>
  <em>Left: Held-out seed 1001 reconstruction — ISR locks bunker_hq at t = 21 s (green dotted sightline), broadcasts SwarmOrder aimpoint &amp; FLANK → ATTACK transition (amber dashed vector), Decoys soak 5 Blue ProNav interceptors, and strike_1 detonates on bunker_hq at t = 54.1 s (40% DAL destroyed). Right: Early baseline engagement in the 3D studio.</em>
</p>

<p align="center">
  <img src="docs/assets/stack.png" width="900" alt="Onboard perception to 50 Hz physics and replay studio pipeline">
</p>

---

## Why I built this (and what broke first)

I started with scripted doctrinal policies (`red.waypoint_strike`, `red.high_dive`, `red.noe`, `red.bait_and_split`) over a 50 Hz 3-DOF physics engine. On paper they looked reasonable, but inspecting individual drones exposed three huge problems:

1. **Hardcoded scripts don't survive realistic target error or EW.** When pre-mission target coordinates are off by `±160 m`, a scripted waypoint striker flies a clean valley profile and dives straight into empty dirt 150 m away from a 4 m radar truck. And as soon as I tried writing heuristic rules to handle RWR locks, GNSS drift, decoy timing, and live ISR updates, the scripts ballooned into thousands of lines of brittle special cases.
2. **Drones were stacking on top of each other and clipping through.** Every drone in a group was steering toward the exact same `(x, y, z)` waypoint with zero mutual awareness, and the 3D viewer's procedural meshes were scaled ~10× larger than their physical `0.8 m` radius so they could be seen across an 8 km valley. I added truth-isolated pairwise formation separation (`deconflict.py`, using only ownship `nav_pos`), continuous swept-segment CPA mid-air collision physics (`MIDAIR_COLLISION` in `endgame.py`), and a `1x / 3x / 10x` 3D scale toggle + Single-Drone Inspector in the studio.
3. **An EMCON loophole made ISR and Relays "free."** Early scenarios set `emitting_rf: false` on `Role.ISR` and `Role.RELAY` drones so Blue's passive RF ESM receivers couldn't triangulate them — yet the simulator still let them forward multi-hop comms and downlink live EO/IR target fixes. I closed that in `comms_ew.py`: a relay can only forward packets and an ISR drone can only hold `comms_linked = True` while `emitting_rf = True`, which immediately exposes the emitter to Blue passive ESM.

That set up the real engineering question: **if you build clean, truth-isolated perception and C2 abstractions first, can small per-role MLPs learn to coordinate an ISR-guided strike without hardcoding the flight paths?**

---

## How the architecture works

**Truth isolation enforced at lint time.**  
Ground truth lives in a contiguous 64-slot NumPy Struct-of-Arrays ([`src/cuas_sim/core/state.py`](src/cuas_sim/core/state.py)). Policies and Blue fire control are forbidden from importing it (`import-linter` fails CI if anything in `cuas_sim.policies` or `cuas_sim.command` imports `WorldState`). Instead, the engine builds a truth-isolated [`OwnshipObs`](src/cuas_sim/command/picture.py) table at 10 Hz containing only what that airframe can actually sense onboard: its GNSS/INS navigation estimate (`nav_pos`, `nav_vel`, which drifts as a $\sqrt{\Delta t}$ random walk inside GNSS jammer cones), remaining energy, RWR lock state and bearing, radar altimeter `agl_m`, two forward terrain elevation probes (`+150 m` and `+350 m` along the nose), role ID, and `comms_linked`.

**One modular MLP per role, dynamically routed by payload.**  
Instead of monolithic scripts, [`RolePolicyRouter`](src/cuas_sim/policies/mlp_policy.py) (`red.modular_mlp`) dispatches each drone by its payload/role (`STRIKE`, `DECOY`, `ISR`, `RELAY`) to a compact 2-hidden-layer `tanh` MLP (`22 → 32 → 32 → 3` for Strike/Decoy; `22 → 32 → 32 → 6` for the ISR Commander). All roles share the exact same 22-dim heading-relative observation encoder ([`encoding.py`](src/cuas_sim/command/encoding.py)) during both training and `sim run` inference. At runtime the forward pass is pure NumPy (`W @ x + b`), so `sim run` runs at ~140× real-time on a single CPU core with zero PyTorch overhead.

**ISR as a comms-gated localized commander.**  
When the ISR drone has optical line-of-sight (`<= 3.5 km`, checked against terrain viewsheds/raycasts) and `comms_linked == True`, [`passive_sensors.py`](src/cuas_sim/systems/passive_sensors.py) logs an `ISR_FIX` and refines the noisy target coordinates in `red_intel`. On the same 10 Hz tick, the ISR MLP's 3-output command head emits a [`SwarmOrder`](src/cuas_sim/command/picture.py) (`target_xy`, lateral `flank_offset_m ∈ [-450 m, +450 m]`, and `posture ∈ {HOLD, FLANK, ATTACK}`).
- While both the ISR and a Strike/Decoy drone are `comms_linked`, `resolve_order_aimpoint` in [`encoding.py`](src/cuas_sim/command/encoding.py) makes the ISR's commanded flank corridor and refined target coordinates the drone's primary navigation reference, tapering the lateral flank offset to zero inside `380 m` for terminal run-in.
- If Blue jams the link or shoots down the ISR, the order expires after `3.0 s` and Strike drones degrade gracefully to autonomous local flight on last-known intel.

---

## Reconstructing the bugs that blocked terminal kills

When I ran the first short training passes, the trained Strike MLPs achieved ~93–100% survival and closed to within `11–30 m` of the Blue sites, yet scored **`0.0%` Blue DAL destroyed**. Reconstructing the telemetry with `sim trace` uncovered two bugs in how the policies talked to the 50 Hz flight controller:

<p align="center">
  <img src="docs/assets/killchain-reconstruction.png" width="940" alt="3-panel engineering reconstruction: Top-down trajectories, strike_1 AGL to ASL dive handoff, and ISR target uncertainty collapse"><br>
  <em>Three-panel telemetry reconstruction from held-out seed 1001 (<code>runs/m4_modular_marl_seed1001</code>).</em>
</p>

1. **Why Stage-1 Strikers ignored the ISR Commander (Panel 1 & 3):**  
   Initially, the ISR's `SwarmOrder` was only appended as 5 passive floats (`v[17..21]`) at the tail of the 22-dim observation vector, while `v[10..13]` still pointed at the unrefined pre-mission target. Because Stage 1 of the curriculum trained `strike_mlp` while `isr_commander_mlp` was still outputting random noise in `v[17..21]`, the Strike network learned to zero out its weights on `v[17..21]`. Routing the active `SwarmOrder` directly through `resolve_order_aimpoint` into `v[10..13]` gave the ISR genuine command authority whenever `comms_linked` is live.
2. **Why the 50 Hz autopilot refused to dive into ground targets (Panel 2):**  
   In [`fixed_wing.py`](src/cuas_sim/platforms/fixed_wing.py), whenever `alt_mode == AltMode.AGL (1)`, the 50 Hz autopilot runs a 5-second forward terrain-avoidance clamp (`lookahead_times_s = (1.0, 2.5, 5.0)`): it samples terrain up to `350 m` *behind* the target and takes `max(gamma_cmd, gamma_req)`. Even when the Strike MLP commanded `0 m` AGL right over `bunker_hq`, the autopilot saw the rising valley floor 350 m ahead and forced the nose up into a shallow flyover. Switching `decode_red_action` from `AltMode.AGL` to **`AltMode.ASL (0)`** inside terminal dive range (`dist <= 360 m`, purple vertical line in Panel 2) disabled the terrain pull-up on final attack and let `strike_1` pitch down at `-45°` directly into `bunker_hq` at `t = 54.1 s`.
3. **Why the fitness function rewarded flyovers:**  
   The initial fitness included `+0.2 * striker_alive` at episode end. Because a kamikaze striker destroys itself on warhead detonation (`alive = 0`), Evolution Strategies preferred flying safely over the bunker roof at `25 m` AGL where `alive = 1`. Removing the post-detonation survival bonus on kamikaze strikers fixed the incentive immediately.

---

## What worked (2.4M-step / 14.4M-agent-step evaluation)

I trained the three role networks (`strike_mlp`, `decoy_mlp`, `isr_commander_mlp`) with a 2-stage OpenAI-ES curriculum in [`train_marl.py`](src/cuas_sim/rl/train_marl.py) (`--gens1 10 --gens2 10 --pop 16`, 640 episodes = **2,400,000 raw 50 Hz environment steps / 14,400,000 drone-agent steps** across 8 CPU cores) and evaluated a 4-way ablation across 5 held-out seeds (`1001..1005`) on [`scenarios/m4_modular_marl.yaml`](scenarios/m4_modular_marl.yaml):

<p align="center">
  <img src="docs/assets/results-now.png" width="900" alt="4-way modular MARL ablation across 5 held-out seeds">
</p>

| Arm | Mean DAL destroyed | DAL per held-out seed | P(penetrate) | Min dist to site (m) | Shaped fitness |
|---|---|---|---|---|---|
| (a) Untrained random MLP (`raw_decode`) | `0.0000` | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.00` | `1482.2` | `0.51` |
| (b) Doctrinal baseline `red.waypoint_strike` | `0.0357` | `[0.0, 0.135, 0.043, 0.0, 0.0]` | `0.13` | `290.3` | `1.59` |
| (c) Trained Role MLPs (ISR C2 jammed) | `0.0000` | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.00` | `118.1` | `0.96` |
| (d) **Trained Role MLPs + Live ISR `SwarmOrder`** | **`0.1600`** | **`[0.4, 0.4, 0.0, 0.0, 0.0]`** | **`0.13`** | **`22.6`** | **`2.93`** |

- **Live ISR C2 vs. Jammed ISR (`(d)` vs. `(c)`):** When the ISR link is jammed (`(c)`), the trained Strike MLPs still navigate the valley ridge on their own, but dive onto the unrefined `±160 m` coordinates (`118.1 m` mean miss, `0%` DAL destroyed). With live ISR EO/IR fixes and `SwarmOrder` C2 (`(d)`), mean miss distance drops **5.2×** (`118.1 m → 22.6 m`).
- **Learned Modular Swarm vs. Doctrinal Baseline (`(d)` vs. `(b)`):** Mean Blue DAL destroyed increases **4.5×** (`16.0%` vs. `3.57%`), completely destroying the hardened `bunker_hq` (`40.0%` of total Blue DAL, Cost-Exchange Ratio `CER = 17.31`) on held-out seeds `1001` and `1002` while the two RF-loud Decoys absorb all 5 launched Blue ProNav interceptors (`0` strikers killed by interceptors on `seed=1001`).

Released checkpoints: [`models/marl/strike_mlp.npz`](models/marl/strike_mlp.npz), [`models/marl/decoy_mlp.npz`](models/marl/decoy_mlp.npz), [`models/marl/isr_commander_mlp.npz`](models/marl/isr_commander_mlp.npz), and [`models/marl/ablation.json`](models/marl/ablation.json).

---

## Quick start

All Python commands run through the project virtual environment (`.venv`):

```sh
# 1. Replay held-out seed 1001 with the trained role MLPs & record telemetry + plots
.venv/bin/sim run scenarios/m4_modular_marl.yaml --seed 1001 --record --plot

# 2. Trace the full entity roster or inspect the ISR commander's live fix & order stream
.venv/bin/sim trace runs/m4_modular_marl_seed1001
.venv/bin/sim trace runs/m4_modular_marl_seed1001 --name isr_commander_0 --step-s 15

# 3. Launch the Three.js Engineering / Cinematic / Split-Screen studio (click any drone or press I)
cd viewer && npm install && npm run dev
```

To re-run the 2.4M-step curriculum training pass or run the contract and physics V&V suites:

```sh
.venv/bin/python -m cuas_sim.rl.train_marl --gens1 10 --gens2 10 --pop 16
.venv/bin/pytest tests/contracts tests/vv tests/rl -q
.venv/bin/lint-imports
.venv/bin/ruff check src tests
```

---

## Layout

| Path | What |
|---|---|
| `src/cuas_sim/core/` | 50 Hz lockstep `Engine`, 64-slot `WorldState` SoA, deterministic `RngStreams`, ENU↔Three.js $SO(3)$ transform |
| `src/cuas_sim/command/` | Truth-isolated `OwnshipObs`, `TacticalPicture`, `SwarmOrder`, and 22-d ego-centric `encoding.py` |
| `src/cuas_sim/systems/` | Swerling-1 radar + $1/R^3$ clutter, passive ESM & EO/IR, 6-state CV-EKF tracker, Friis comms/jammers, 3D ProNav, swept-CPA endgame |
| `src/cuas_sim/platforms/` | 3-DOF fixed-wing, quadcopter, interceptor, and A*-routed UGV kinematics |
| `src/cuas_sim/policies/` | `RolePolicyRouter` (`red.modular_mlp`), formation deconfliction (`deconflict.py`), and doctrinal baselines |
| `src/cuas_sim/rl/` | PettingZoo `CuasParallelEnv` (`obs_mode="ego"`) and 2.4M-step `train_marl.py` curriculum trainer |
| `src/cuas_sim/io/` | Parquet/JSONL telemetry recorder and `sim trace` single-entity behavioral inspector (`trace.py`) |
| `models/marl/` | Released `.npz` role weights (`strike_mlp`, `decoy_mlp`, `isr_commander_mlp`) and `ablation.json` |
| `viewer/` | Decoupled Three.js + TypeScript C2/Cinematic studio, Single-Drone Inspector, follow-cam, scale toggle, ISR lock & command beams |
| `tests/` | Foundation & milestone contracts (`tests/contracts/`), analytical physics V&V (`tests/vv/`), and PettingZoo API tests (`tests/rl/`) |

---

## Model boundaries

Simulated engagement outcomes here are comparative evidence conditioned on stated `# notional` physical parameters, not real-world system proof:
1. **3-DOF point-mass + actuator lag**: Fixed-wing, quadcopter, and interceptor models enforce bank/load limits and first-order roll/pitch/throttle lag rather than full 6-DOF aerodynamics or stall/spin dynamics.
2. **Analytical $1/R^3$ clutter + grazing factor**: Radar detection uses closed-form Swerling-1 $P_d$, terrain viewsheds, and pulse-limited $1/R^3$ ground clutter rather than pulse-level IQ or ray-traced multipath.
3. **Analytical EO/IR & passive RF ESM**: Optical and RF emission sensors use analytical range/FOV/LOS/CEP models with no pixel rendering or computer vision in the loop.
4. **Discrete-time 50 Hz swept CPA**: Warhead fuzing, Hopkinson-Cranz blast damage, and mid-air collisions evaluate exact continuous swept-segment Closest Point of Approach across 20 ms steps.
5. **DEM resolution vs. low-AGL flight**: 25–30 m terrain grids smooth micro-terrain obstacles relative to 20–80 m AGL nap-of-the-earth flight.

## Licence

Licensed under [Apache-2.0](LICENSE).
