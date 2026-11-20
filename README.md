# cuas-sim

Open-source, engagement-level counter-UAS (C-UAS) simulator for mountain terrain: a truth-isolated 50 Hz NumPy engine, a modular role-based red-swarm MARL stack with a comms-gated ISR commander, and a decoupled Three.js tactical/cinematic replay studio.

Licensed under [Apache-2.0](LICENSE).

## Architecture

```mermaid
flowchart LR
    Y["YAML scenario"] --> E["50 Hz NumPy SoA Engine (Truth-Isolated)"]
    E --> P["Modular Role MLPs + Comms-Gated ISR Commander"]
    P -->|"intent + SwarmOrder"| E
    E --> L["Parquet / JSONL replay"]
    L --> V["Three.js C2 and Cinematic Studio"]
```

Policies see only `OwnshipObs` (nav estimate, receivers, terrain-relative AGL, role) and the tactical picture, never ground truth. `import-linter` enforces that `command/` and `policies/` never import `cuas_sim.core.state`.

## Physics and V&V Highlights

- 50 Hz lockstep engine, ~140x real-time on a single core.
- Swerling-1 radar with viewsheds and pulse-limited 1/R^3 clutter.
- 6-state CV-EKF tracker with ESM and EO/IR fusion.
- 3D ProNav midcourse plus terminal seeker.
- Friis multi-hop relay comms with jamming.
- Swept-segment CPA, Hopkinson-Cranz blast, mid-air collisions.
- Truth isolation checked in CI via `import-linter`; contract and V&V suites under `tests/`.

## Hierarchical Modular MARL

- `RolePolicyRouter` (`red.modular_mlp`) dispatches each drone to a per-role pure-NumPy MLP (STRIKE, DECOY, ISR).
- Ego-centric 22-dim observation encoder (`command/encoding.py`) with terrain-ahead and AGL features; 3-dim action decoder (heading, altitude AGL, speed).
- The ISR commander also emits a `SwarmOrder` (target, flank offset, posture HOLD/FLANK/ATTACK). It reaches the swarm only while the issuer is alive and `comms_linked`, and expires 3 s after the issuer dies or is jammed.
- Trained with a 2-stage NumPy OpenAI-ES curriculum (`python -m cuas_sim.rl.train_marl`); weights in `models/marl/`.

4-way ablation across 5 held-out seeds (`1001..1005`) on `scenarios/m4_modular_marl.yaml` after **2,400,000 raw 50 Hz environment steps** (**14,400,000 agent-steps**, 640 training episodes, from `models/marl/ablation.json`):

| Arm | DAL destroyed (mean) | DAL per held-out seed | P(penetrate) | Min dist to site (m) | Shaped fitness |
|---|---|---|---|---|---|
| (a) Untrained random MLP (`raw_decode`) | 0.0000 | `[0.0, 0.0, 0.0, 0.0, 0.0]` | 0.00 | 1482.2 | 0.51 |
| (b) Doctrine `red.waypoint_strike` | 0.0357 | `[0.0, 0.135, 0.043, 0.0, 0.0]` | 0.13 | 290.3 | 1.59 |
| (c) Trained MLPs, ISR C2 jammed | 0.0000 | `[0.0, 0.0, 0.0, 0.0, 0.0]` | 0.00 | 118.1 | 0.96 |
| (d) **Trained MLPs + live ISR `SwarmOrder`** | **0.1600** | **`[0.4, 0.4, 0.0, 0.0, 0.0]`** | **0.13** | **22.6** | **2.93** |

> [!NOTE]
> With noisy pre-mission target coordinates (`intel_sigma_m = 160 m`), jamming the ISR link (`(c)`) leaves strikers diving on stale coordinates (`118.1 m` mean miss, `0%` DAL destroyed). With live ISR EO/IR refinement and `SwarmOrder` C2 (`(d)`), terminal miss distance drops **5.2x** (`118.1 m -> 22.6 m`) and mean Blue DAL destroyed reaches **`16.0%`** (**4.5x** higher than the doctrinal baseline's `3.57%`), destroying the hardened `bunker_hq` (`40%` DAL, `CER = 17.31`) on held-out seeds `1001` and `1002`.

## Quickstart

```bash
.venv/bin/sim run scenarios/m4_modular_marl.yaml --seed 1001 --record --plot
.venv/bin/sim trace runs/m4_modular_marl_seed1001
cd viewer && npm install && npm run dev   # load the replay bundle in the studio
```

## Environment (`.venv` Only)

All Python commands MUST run strictly through the project virtual environment:

```bash
.venv/bin/sim --help
.venv/bin/pytest tests/contracts -q
.venv/bin/lint-imports
.venv/bin/ruff check src tests
```

To install or update dependencies inside `.venv`:

```bash
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Scientific Validity Framing (SPEC §1.2)

Simulated engagement outcomes in `cuas-sim` are **not** unqualified proof of real-world system performance, nor do scripted tactics "emerge purely from physics." All reports, DOE sweeps, plots, and conclusions are **comparative evidence** conditioned on explicitly stated notional physical parameters (`# notional`), sensor models, kinematic envelopes, and doctrinal assumptions.

## Model Validity Envelope (SPEC §8.4)

Every simulation report and CLI sweep automatically states the governing modeling simplifications:

1. **3-DOF point-mass + actuator lag**: Fixed-wing, quadcopter, and interceptor models omit full 6-DOF aerodynamics, stall/spin dynamics, and inner PID loops.
2. **Analytical $1/R^3$ clutter + bounded grazing factor**: Radar propagation uses closed-form Swerling-1 $P_d$, pulse-limited $1/R^3$ ground clutter, and a bounded grazing factor rather than pulse-level IQ or coherent two-ray rough-surface multipath.
3. **Analytical EO/IR & passive ESM**: Optical and RF emission sensors use analytical range/FOV/LOS/CEP models with zero computer vision or pixel rendering in the loop.
4. **Discrete-time 50 Hz swept CPA**: Endgame intersections evaluate continuous swept-segment Closest Point of Approach across 20 ms steps.
5. **DEM resolution vs. flight AGL caveat**: Coarse DEM tiles (e.g., 30 m DSM) simplify micro-terrain features relative to 20–80 m AGL nap-of-the-earth flight.
