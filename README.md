# cuas-sim

Modular role-based swarm autonomy and a truth-isolated 50 Hz counter-UAS arena.

The idea is simple: each drone in a mixed swarm runs a small neural network loaded for its payload (`STRIKE`, `DECOY`, `ISR`), and an airborne ISR drone acts as a localized commander over a real radio link. No drone sees ground-truth enemy coordinates. A striker only knows its own drifted navigation state, radar warning receiver (RWR) bearing, local terrain clearance ahead, and whatever target fix and flank order the ISR commander can get through over an unjammed Friis RF link.

This repo is the 50 Hz constructive physics engine, the truth-isolation contract, the modular per-role MLP router, the 2.4M-step curriculum trainer, and a decoupled Three.js C2/cinematic replay studio. **All numbers below are simulated under stated notional parameters.**

<p align="center">
  <img src="docs/assets/engagement-topdown.png" width="420" alt="Top-down mountain valley engagement: ISR orbit, decoy screen, and strike wave penetrating to bunker_hq">
  <img src="docs/assets/engagement-elevation.png" width="420" alt="Elevation profile showing terrain-masked approach and ASL terminal dive"><br>
  <em>Held-out seed 1001 replay — ISR refines bunker_hq from ±160 m to ±10.1 m, Decoys draw 5 ProNav interceptors, and Strike detonates on bunker_hq (40% DAL destroyed, CER = 17.31).</em>
</p>

<p align="center">
  <img src="docs/assets/stack.png" width="900" alt="Onboard stack: OwnshipObs (10 Hz) → ISR Commander MLP → RolePolicyRouter → 50 Hz 3-DOF Kernel → Replay Studio">
</p>

## Why this exists

I first built scripted red-team tactics (`red.waypoint_strike`, `red.high_dive`, `red.noe`, `red.bait_and_split`). With clean target coordinates they looked fine on paper, and early versions had quiet simulation loopholes: friendly waves stacked onto the exact same point without colliding, and ISR or relay drones could downlink live target fixes while claiming `emitting_rf: false` (invisible to Blue passive ESM).

Under realistic pre-mission target uncertainty (`±160 m`), mid-air collision physics, and closed EMCON rules, hardcoded waypoint scripts fell apart. If a scripted wave flies to stale coordinates, it dives into empty dirt 150 m from a 4 m radar truck. If the ISR turns on its transmitter to send corrected coordinates, Blue passive ESM triangulates it. And if every drone runs a separate monolithic script, you end up maintaining thousands of lines of brittle `if/else` heuristics.

So I moved to clean perception/command seams (`OwnshipObs`, `SwarmOrder`, and a shared 22-d ego-centric encoder) and replaced the hardcoded tactics with small per-role MLPs coordinated by the ISR drone. The old doctrinal baselines stay in [`src/cuas_sim/policies/baselines/`](src/cuas_sim/policies/baselines/) as the benchmark to beat.

## How I approach it

**Truth isolation enforced at lint time.**  
The 50 Hz kernel steps a contiguous 64-slot NumPy Struct-of-Arrays ([`src/cuas_sim/core/state.py`](src/cuas_sim/core/state.py)). Policies and fire control never touch it. They only receive `OwnshipObs` (drifted `nav_pos`/`nav_vel`, energy, RWR state/bearing, `agl_m`, forward terrain probes at `+150 m` and `+350 m`, and `comms_linked`) or the 1-tick-delayed `TacticalPicture` from Blue's 6-state CV-EKF tracker. `import-linter` fails the build if anything under `cuas_sim.policies` or `cuas_sim.command` imports `WorldState`.

**One small MLP per role, routed by payload.**  
[`RolePolicyRouter`](src/cuas_sim/policies/mlp_policy.py) (`red.modular_mlp`) dynamically loads a pure-NumPy 2-layer `tanh` MLP (`22 → 32 → 32 → 3` for `STRIKE`/`DECOY`, `22 → 32 → 32 → 6` for `ISR`) based on each drone's role. Every role reads the same 22-dim heading-relative observation vector from [`encoding.py`](src/cuas_sim/command/encoding.py) — relative bearing and range to the active aimpoint, RWR threat bearing, nearest teammate vector, forward ridge height, and comms status.

**ISR as a comms-gated localized commander.**  
When the ISR drone has EO/IR line-of-sight to Blue sites and `emitting_rf: true`, it refines Blue site coordinates (`ISR_FIX`) and its MLP command head emits a `SwarmOrder(target_xy, flank_offset_m, posture)`. That order only reaches Strike and Decoy drones while both ends hold an unjammed Friis radio link (`comms_linked == True`), and expires 3 s after the ISR is jammed or destroyed. When the order is live, it drives the swarm's primary flank and target aimpoint; when jammed, strikers fall back autonomously to local pre-mission intel.

**2-stage curriculum over 2.4M simulation steps.**  
Training (`src/cuas_sim/rl/train_marl.py`) runs a 2-stage OpenAI-ES curriculum across 8 CPU worker processes (640 episodes, **2,400,000 raw 50 Hz environment steps / 14,400,000 agent-steps**): Stage 1 trains the `STRIKE` network on ingress and terminal delivery; Stage 2 jointly refines `STRIKE`, `DECOY`, and the `ISR` commander against Blue's Pulse-Doppler radar, 6-rail ProNav interceptor launcher, and hardened command bunker.

**What I fixed along the way.**  
Fixed-wing drones in `AltMode.AGL` have a 5-second forward terrain-avoidance clamp (`lookahead_times_s = (1.0, 2.5, 5.0)` in [`fixed_wing.py`](src/cuas_sim/platforms/fixed_wing.py)) that looks up to 350 m *past* the target and pulls the nose up so the aircraft refuses to hit the ground. Switching terminal attack (`dist <= 360 m`) from `AGL` to `AltMode.ASL` unlocked steep `-45°` terminal dives into the ISR-refined target elevation. I also added pairwise formation separation ([`deconflict.py`](src/cuas_sim/policies/deconflict.py)) and swept-segment CPA mid-air collisions ([`endgame.py`](src/cuas_sim/systems/endgame.py)) so waves cannot stack onto a single point.

## What worked

Giving the ISR policy real C2 authority over the swarm's reference aimpoint — paired with the `AGL → ASL` terminal dive handoff — was the decisive win. With `±160 m` initial target error, a jammed swarm (`(c)`) still survives ingress using its terrain-masking MLP (`118.1 m` closest approach) but misses the `4–8 m` Blue sites (`0%` DAL destroyed). Turning the live ISR commander back on (`(d)`) shrinks mean terminal miss distance **5.2×** (`118.1 m → 22.6 m`) and reaches **`16.0%` mean Blue DAL destroyed** (**4.5×** higher than the doctrinal baseline's `3.57%`), completely destroying the hardened `bunker_hq` (`40%` DAL, `CER = 17.31`) on held-out seeds `1001` and `1002`.

Current simulated 4-way ablation across 5 held-out seeds (`1001..1005`) on [`scenarios/m4_modular_marl.yaml`](scenarios/m4_modular_marl.yaml):

<p align="center">
  <img src="docs/assets/results-now.png" width="900" alt="4-way modular MARL ablation: Blue DAL destroyed and closest approach distance">
</p>

| Arm | Mean DAL destroyed | DAL per held-out seed | P(penetrate) | Min dist to site (m) | Shaped fitness |
|---|---|---|---|---|---|
| (a) Untrained random MLP (`raw_decode`) | `0.0000` | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.00` | `1482.2` | `0.51` |
| (b) Doctrine `red.waypoint_strike` | `0.0357` | `[0.0, 0.135, 0.043, 0.0, 0.0]` | `0.13` | `290.3` | `1.59` |
| (c) Trained MLPs, ISR C2 jammed | `0.0000` | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.00` | `118.1` | `0.96` |
| (d) **Trained MLPs + live ISR `SwarmOrder`** | **`0.1600`** | **`[0.4, 0.4, 0.0, 0.0, 0.0]`** | **`0.13`** | **`22.6`** | **`2.93`** |

Released weights: [`models/marl/strike_mlp.npz`](models/marl/strike_mlp.npz), [`models/marl/decoy_mlp.npz`](models/marl/decoy_mlp.npz), [`models/marl/isr_commander_mlp.npz`](models/marl/isr_commander_mlp.npz), and raw metrics in [`models/marl/ablation.json`](models/marl/ablation.json).

## Quick start

All Python commands run through the project virtual environment (`.venv`):

```sh
# 1. Run a recorded engagement with the trained modular MLPs + ISR commander
.venv/bin/sim run scenarios/m4_modular_marl.yaml --seed 1001 --record --plot

# 2. Inspect the full roster or trace a single drone's 10 Hz controller & kill chain
.venv/bin/sim trace runs/m4_modular_marl_seed1001
.venv/bin/sim trace runs/m4_modular_marl_seed1001 --name isr_commander_0 --step-s 15

# 3. Launch the Three.js Engineering / Cinematic / Split-Screen replay studio
cd viewer && npm install && npm run dev
```

To re-run the 2.4M-step curriculum trainer and 4-way held-out evaluation or run the verification suite:

```sh
.venv/bin/python -m cuas_sim.rl.train_marl --gens1 10 --gens2 10 --pop 16
.venv/bin/pytest tests/contracts tests/vv tests/rl -q
.venv/bin/lint-imports
```

## Layout

| Path | What |
|---|---|
| `src/cuas_sim/core/` | 50 Hz lockstep `Engine`, 64-slot `WorldState` SoA, deterministic `RngStreams`, ENU↔Three.js $SO(3)$ transform |
| `src/cuas_sim/command/` | Truth-isolated `OwnshipObs`, `TacticalPicture`, `SwarmOrder`, and 22-d ego-centric `encoding.py` |
| `src/cuas_sim/systems/` | Swerling-1 radar + clutter, passive ESM & EO/IR, 6-state CV-EKF tracker, Friis comms/jammers, 3D ProNav, swept-CPA endgame |
| `src/cuas_sim/platforms/` | 3-DOF fixed-wing, quadcopter, interceptor, and A*-routed UGV kinematics |
| `src/cuas_sim/policies/` | `RolePolicyRouter` (`red.modular_mlp`), formation deconfliction, and doctrinal baselines |
| `src/cuas_sim/rl/` | PettingZoo `CuasParallelEnv` (`obs_mode="ego"`) and 2.4M-step `train_marl.py` curriculum trainer |
| `models/marl/` | Released `.npz` weights (`strike_mlp`, `decoy_mlp`, `isr_commander_mlp`) and `ablation.json` |
| `viewer/` | Decoupled Three.js + TypeScript C2/Cinematic studio, Single-Drone Inspector, follow-cam, ISR lock & command beams |
| `tests/` | Architecture contracts (`test_foundation_seams.py`, `P0–M2`), textbook physics V&V (`tests/vv/`), and PettingZoo API tests |

## Model boundaries

Simulated outcomes here are comparative evidence conditioned on stated `# notional` parameters, not real-world system proof: (1) airframes use 3-DOF point-mass kinematics with first-order roll/pitch/throttle lag rather than 6-DOF aerodynamics; (2) radar clutter uses closed-form Swerling-1 $P_d$ and $1/R^3$ pulse-limited clutter rather than ray-traced multipath; (3) EO/IR and passive ESM use analytical range/FOV/LOS/CEP equations rather than pixel rendering in the loop; (4) intersections use 50 Hz (`dt = 0.02 s`) continuous swept-segment CPA; and (5) 25–30 m DEM grids smooth micro-terrain relative to low-AGL flight.

## Licence

Licensed under [Apache-2.0](LICENSE).
