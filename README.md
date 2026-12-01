# cuas-sim

A drone-swarm-versus-air-defense simulator, built to find out what happens when a heterogeneous swarm has to coordinate through a degradable radio link against a multi-layer air defense.

Red flies three Shahed-class strike drones (`strike_0..2`), two radar-reflecting decoys (`decoy_0..1`) and an airborne ISR command drone (`isr_commander_0`) down a mountain valley toward a defended forward operating base. Blue guards the base with a 3D surveillance radar, passive ESM/RF direction finders, an EO/IR turret, a directional RF jammer, a 35 mm AHEAD airburst gun and Coyote-class proportional-navigation interceptors. Everything steps at 50 Hz in a headless Python kernel, and a Three.js viewer replays the recorded telemetry in 3D or split-screen C2.

**All numbers below are simulated. They are comparative evidence under stated assumptions, not proof of how a real engagement would go.** Every report prints the Model Validity Envelope so the limits travel with the results.

<p align="center">
  <img src="docs/assets/drones-chase-3d.gif" width="860" alt="3D chase camera following a Coyote-class interceptor and diving strike drones over mountain terrain with live entity inspector"><br>
  <em>Close-up 3D chase camera from <code>m4_modular_marl_seed1001</code> (t = 39s..55s): a Blue Coyote-class ProNav interceptor climbs under rocket plume while <code>strike_0..2</code> pitch into their terminal dive on the HQ bunker below.</em>
</p>

<p align="center">
  <img src="docs/assets/marl-killchain-replay.gif" width="860" alt="Animated kill-chain replay showing ISR фиксации, SwarmOrder broadcasts, decoy saturation, and strike_1 destroying bunker_hq"><br>
  <em>Full episode telemetry replay (seed 1001): emerald beams show <code>isr_commander_0</code> passively fixing Blue emitters, amber dashed vectors show comms-gated <code>SwarmOrder</code> broadcasts retargeting the swarm, and <code>strike_1</code> destroys <code>bunker_hq</code> at t = 54.10s.</em>
</p>

## Why this exists

Most conversations about drone swarms and counter-UAS defense fall into one of two traps: either they treat a swarm as a single magic super-organism that shares telepathic ground truth, or they judge a tactic from a single cherry-picked video. I wanted an environment where you can change one architectural piece—a radio link, a terminal dive controller, an ISR sensor, or a learned role policy—rerun the exact same engagements on common random numbers, and measure whether the change actually survived contact with the physics.

In `version-2`, I specifically wanted to test whether a **modular multi-agent swarm** (separate policies for the ISR commander, the decoys and the strikers) could learn to break a layered defense that a static doctrinal attack plan barely scratches—without cheating on truth isolation or radio line-of-sight.

## How I approach it

**Strict truth isolation.**
No policy ever touches ground-truth world state. Blue only sees noisy radar plots, passive bearings and EKF tracks; Red only sees its own INS/GNSS state, local terrain clearance (`agl_m`, `terrain_ahead_m`), and whatever target coordinates arrive over the radio. Import-linter contracts fail the test suite if anything in `policies/` imports `core/state.py`.

**Communication is a physical channel, not a shared global variable.**
When `isr_commander_0` triangulates a Blue site with its passive ESM and EO/IR gimbal (`ISR_EOIR`), it cannot just write the coordinates into a shared Python list. It emits a `SwarmOrder(target_pos_m, priority_role, urgency)` onto an airborne RF command bus (`engine.py`). Each follower only receives that order if `isr_commander_0` is actively transmitting (`emitting_rf=True`, which exposes it to Blue passive ESM) **and** the follower's link survives Friis path-loss and Blue's directional jammer (`SINR >= 3 dB`, `comms_available=True`).

**Physics that push back on bad policies.**
Early on, policies exploited simplified kinematics—stacking three drones into the exact same airspace or flying through ridge lines. I closed those loopholes:
- **Continuous swept-CPA mid-air collisions (`endgame.py`)**: we solve exact closest-point-of-approach $t^* = \mathrm{clamp}(-\Delta\mathbf{p}\cdot\Delta\mathbf{v}/\|\Delta\mathbf{v}\|^2, 0, \Delta t)$ across every 50 Hz substep so colliding drones destroy each other even at 120 m/s closing speed.
- **Truth-isolated local formation repulsion (`deconflict.py`)**: drones keep a 25 m hard bubble and 80 m soft repulsion ring using only local peer range/bearing within 500 m.
- **Nap-of-the-earth vs. terminal dive handoff (`encoding.py`)**: the 6-DOF fixed-wing controller (`fixed_wing.py`) projects terrain 5 seconds ahead in `AltMode.AGL` so cruise drones don't clip ridges—and automatically hands off to absolute altitude (`AltMode.ASL`) inside 360 m slant range so diving strikers actually hit the ground target instead of pulling up over it.

<p align="center">
  <img src="docs/assets/stack.png" width="840" alt="Architecture of the 50 Hz physics kernel, truth-isolated observation boundary, comms-gated SwarmOrder bus, and modular role MLPs">
</p>

**Full single-drone observability.**
Whenever a policy did something unexpected, I needed to see what that specific drone believed at that millisecond. Both the 3D viewer's **Single-Drone Inspector** and the `sim trace <run_dir> --drone <id>` CLI reconstruct any airframe's 50 Hz flight state, active policy, live `SwarmOrder` command vector, radar/EOIR detections against it, and weapon engagements.

## What worked

**A two-stage curriculum taught the swarm a coordinated decoy-and-strike kill chain.**
Training three separate role networks (`StrikeMLP`, `DecoyMLP`, `ISRCommanderMLP`—2,148 parameters total across the swarm) from scratch with joint reward failed at first because strikers hadn't yet learned to dive while decoys were still wandering. Splitting training into a **2.4M-step (14.4M agent-step) two-stage OpenAI-ES curriculum** (`src/cuas_sim/rl/train_marl.py`) solved it:
1. **Stage 1 (solo role mastery, 320 episodes / 7.2M agent-steps)**: strikers train against fixed site coordinates to master low-altitude valley ingress and the 360 m `AltMode.ASL` terminal dive while decoys and ISR fly doctrine.
2. **Stage 2 (joint co-evolution, 320 episodes / 7.2M agent-steps)**: all three MLPs co-evolve together over the live `SwarmOrder` radio bus.

On the held-out evaluation seeds, the modular MARL swarm destroys **16.0% of Blue's Defended Asset List (DAL) on average**—more than **4.4× the doctrinal scripted swarm (3.57%)**—and takes out the highest-value `bunker_hq` (`value = 4.0`, **40.0% of total Blue DAL**) with a **17.31× cost-exchange ratio** on held-out seeds `1001` and `1002`.

<p align="center">
  <img src="docs/assets/killchain-reconstruction.png" width="860" alt="Three-panel telemetry reconstruction of seed 1001 showing 2D trajectories, altitude profile, and event timeline"><br>
  <em>Three-panel telemetry reconstruction of held-out seed <code>1001</code>: (a) 2D valley trajectories and <code>ISR_FIX</code> locks, (b) altitude vs. time showing <code>decoy_0/1</code> climbing to draw all five Coyote interceptors while <code>strike_1</code> drops into its terminal ASL dive, and (c) the 50 Hz event timeline.</em>
</p>

**Cutting the ISR command link collapses the learned advantage—proving the C2 channel is causal.**
To verify that the strikers and decoys were genuinely using `isr_commander_0`'s live `SwarmOrder` broadcasts rather than memorizing a fixed trajectory, I ran a paired ablation (`models/marl/ablation.json`) on the exact same held-out seeds with the ISR radio link severed (`marl_no_isr`). Without the ISR broadcasts, Blue DAL destroyed drops from **16.0% down to 0.0%**, and cost-exchange drops from **7.25× to 0.72×**.

<p align="center">
  <img src="docs/assets/results-now.png" width="860" alt="Held-out ablation comparison between Doctrinal Baseline, Modular MARL without ISR C2, and Full Modular MARL">
</p>

**At larger raid scales (30 / 60 / 120 drones), the defense still runs out of magazine before it runs out of sensors.**
Across the calibrated saturation benchmarks (`runs/m5_scale/REPORT.md`), both 35 mm guns empty their ready magazines and all four interceptor rails fire at every raid size. Attrition falls from 36% at 30 drones to 10% at 120 drones, and base damage climbs from 14.2% to 34.5%.

## What didn't

**Joint MARL from scratch without a curriculum stalls.**
When `ISRCommanderMLP`, `DecoyMLP`, and `StrikeMLP` are all initialized randomly and optimized simultaneously from episode 0, the ISR commander changes its broadcast aimpoint every step before strikers ever discover that diving inside 360 m produces terminal impact reward. Stage 1 solo mastery is essential before turning on Stage 2 co-evolution.

**Single-agent PPO evasion and static red-team champions remain brittle.**
From the earlier baseline milestones (`runs/m4/REPORT.md`, `runs/m5_fob_eval/REPORT.md`):
- A PPO residual evasion policy trained on top of a fixed waypoint plan scored **−0.321 [−0.393, −0.249]** worse than scripted ingress because it learned to avoid radar coverage by aborting the strike run.
- A static waypoint champion evolved by the automated strategist (+0.122 held-out gain over Gen-1) lost its entire lead (**−0.101 [−0.159, −0.043]**) once Blue re-sited its weapons and tuned its fire-control thresholds.

**What I know is still simplified.**
Even on the seeds where the modular MARL swarm destroys `bunker_hq`, all 6 Red airframes are eventually expended or intercepted by the end of the 75-second window (`red_attrition = 1.0`). EKF track covariance is rendered as circles rather than full oriented ellipses in the 3D viewer, and gun reload times and airframe g-limits are engineering assumptions documented in [docs/CALIBRATION.md](docs/CALIBRATION.md).

## The replay studio

The `version-2` kernel, scenarios, and MARL training loop are the simulation core. The main-branch Three.js visualization was merged on top rather than replacing it: **Engineering** (tactical/C2 symbology, tracks, viewsheds), **Cinematic** (terrain, GLB airframes, installation), and **Split** (both renderers, frame-locked to the same 50 Hz telemetry) all run in one studio.

<table>
<tr>
<td width="50%">
<img src="docs/assets/fob-strike.gif" width="100%" alt="A strike detonates on the POL tank farm of a forward operating base; the camera cuts to the burning tank and persistent smoke"><br>
<em>A strike crosses the fence and detonates on the POL tank farm. The camera director cuts to the burning structure; fire and smoke persist for their simulated duration.</em>
</td>
<td width="50%">
<img src="docs/assets/fob-base-orbit.gif" width="100%" alt="Slow cinematic orbit over a 56-structure forward operating base with runways, cantonment, and fuel farm"><br>
<em>A 56-structure forward operating base rebuilt from the replay bundle: runways, cantonment, POL farm, revetments, and roads are data, not set dressing.</em>
</td>
</tr>
</table>

- **Dual-format run loader** — v2 `meta.json` bundles and main-branch `viewer.json` sidecar bundles (terrain, entities, viewsheds, installation, 6-column tracks) load through the same path.
- **Installation layer** — structure damage states (scorch → collapse → rubble), persistent fire/smoke columns, and a base camera director that cuts to the latest hit or fire.
- **Assets and terrain** — CC0 Poly Haven aerial textures, GLB airframes/radars/launchers, and a heightmap-driven terrain material, with procedural fallbacks.
- **Strike anchoring** — `DIRECT_IMPACT`, `PROX_DETONATE`, and `BLAST` VFX resolve to the target or victim, not the attacker's last sample.
- **Static embed** — `CUAS_DEMO=1 CUAS_BASE=./ VITE_DEFAULT_RUN=m5_base/replay_fob npx vite build` produces a relocatable build that can be dropped into any static host and embedded in an iframe.

```sh
cd viewer
npm install
npm run dev
```

Open `http://127.0.0.1:5173/?run=m5_base/replay_fob&mode=split&camera=overwatch`. Camera modes are **Overwatch**, **Chase**, **Orbit**, and **Base**; the entity inspector follows any drone and exposes its live telemetry and policy state.

## Headline numbers

| Result | Value | Source / Artifact |
|---|---|---|
| Modular MARL vs. Doctrinal Baseline (mean Blue DAL destroyed, held-out) | **16.00%** vs. **3.57%** (**4.48×**) | [`models/marl/ablation.json`](models/marl/ablation.json) |
| Modular MARL with ISR C2 severed (`marl_no_isr`, held-out DAL destroyed) | **0.00%** (down from **16.00%**) | [`models/marl/ablation.json`](models/marl/ablation.json) |
| Modular MARL peak held-out raid (seeds `1001`, `1002` — `bunker_hq` destroyed) | **40.00% DAL destroyed**, **CER 17.31×** | `runs/m4_modular_marl_seed1001` |
| MARL training budget (2-stage OpenAI-ES curriculum, 50 Hz kernel) | **2.4M env steps** (**14.4M agent-steps**, 640 eps) | [`src/cuas_sim/rl/train_marl.py`](src/cuas_sim/rl/train_marl.py) |
| Saturation raids, 30 / 60 / 120 drones (base value destroyed) | **14.2% / 24.2% / 34.5%** | `runs/m5_scale/REPORT.md` |
| Passive defense, primary command loss reduction (decapitation raid) | **−0.35 [−0.47, −0.23]** | `runs/m5_fob_eval/REPORT.md` |
| Automated red-team gauntlet, Gen-1 → Gen-6 champion (static defense) | **0.570 → 0.692 [0.649, 0.734]** | `runs/m2_gauntlet/REPORT.md` |
| Adaptive Blue commander vs. static Gen-6 champion | **−0.101 [−0.159, −0.043]** | `runs/m4/REPORT.md` |
| Single-agent PPO evasion vs. scripted ingress (negative result) | **−0.321 [−0.393, −0.249]** | `runs/m4/REPORT.md` |
| 50 Hz kernel speed, 64 / 128 / 256 entities | **8.3× / 4.9× / 2.7× real time** (1 core) | `runs/m5_scale/REPORT.md` |

## Running it

Needs Python 3.11+ and (for the 3D viewer) Node 20+.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Run the test suite (unit tests, physics V&V proofs, import-linter truth-isolation contracts, and foundation seam tests):

```bash
.venv/bin/pytest
.venv/bin/lint-imports
```

Run or reproduce the 2-stage Modular MARL training and held-out C2 ablation:

```bash
# Fast smoke verification or full 2.4M-step curriculum training
.venv/bin/python -m cuas_sim.rl.train_marl --generations 20 --pop-size 16 --eval-seeds 14 --out-dir models/marl
```

Inspect a single drone's millisecond-by-millisecond sensor, C2, and kill-chain timeline from any recorded run:

```bash
.venv/bin/sim trace runs/m4_modular_marl_seed1001 --drone strike_1
.venv/bin/sim trace runs/m4_modular_marl_seed1001 --drone isr_commander_0
```

Open the 3D replay studio (with Single-Drone Inspector, `1x/3x/10x` airframe scale toggle, `ISR_FIX` lock beams, and `SwarmOrder` command vectors):

```bash
cd viewer
npm install
npm run dev
```

Or export a deterministic MP4 clip headlessly from any run in `runs/`:

```bash
cd viewer
node scripts/export_video.mjs \
  --run m4_modular_marl_seed1001 \
  --mode cinematic --camera chase --entity 10 --scale 3 \
  --start 39 --duration 16 --fps 15 --hud 1 \
  --out ../runs/exports/marl_chase_3d.mp4
```

## Layout

| Path | What's in it |
|---|---|
| [`src/cuas_sim/core/`](src/cuas_sim/core/) | 50 Hz simulation loop (`engine.py`), fixed-slot SoA state (`state.py`), seeded RNG manager (`rng.py`), comms-gated `SwarmOrder` C2 bus |
| [`src/cuas_sim/command/`](src/cuas_sim/command/) | Truth-isolated `Observation` & `SwarmOrder` contracts (`picture.py`, `observation.py`), 22-dim ego-centric encoder & terminal ASL dive handoff (`encoding.py`) |
| [`src/cuas_sim/physics/`](src/cuas_sim/physics/) | 6-DOF bank-to-turn fixed-wing, quadrotor, ProNav interceptor, terrain DEM & viewshed LOS |
| [`src/cuas_sim/systems/`](src/cuas_sim/systems/) | Radar, passive ESM, EO/IR & Red `ISR_EOIR` triangulation (`sensors.py`), EKF tracker, Friis RF/EW jamming (`comms_ew.py`), weapons, swept-CPA collisions (`endgame.py`) |
| [`src/cuas_sim/policies/`](src/cuas_sim/policies/) | Pure-NumPy modular role MLPs (`mlp_policy.py`), truth-isolated local deconfliction (`deconflict.py`), Blue WTP & doctrine, Gym wrapper |
| [`src/cuas_sim/rl/`](src/cuas_sim/rl/) | 2-stage OpenAI-ES Modular MARL curriculum trainer & C2 ablation suite (`train_marl.py`) |
| [`src/cuas_sim/io/`](src/cuas_sim/io/) | Parquet/JSONL recorder, single-drone kill-chain trace CLI (`trace.py`), paired bootstrap CI statistics |
| [`models/marl/`](models/marl/) | Trained `strike_mlp.npz`, `decoy_mlp.npz`, `isr_commander_mlp.npz` weights and held-out `ablation.json` |
| [`viewer/`](viewer/) | Three.js 3D & split-screen C2 replay studio, Single-Drone Inspector (`src/ui/inspector.ts`), headless MP4 exporter (`scripts/export_video.mjs`) |
| [`tests/`](tests/) | Unit tests, physics V&V proofs (`tests/vv/`), truth-isolation & foundation seam contracts (`tests/contracts/`) |
| [`docs/CALIBRATION.md`](docs/CALIBRATION.md) | Open-source parameter table with citations, assumptions, and the Model Validity Envelope |
