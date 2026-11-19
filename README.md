# cuas-sim

An open-source engagement-level constructive simulator, 3-Tier AI red-teaming gauntlet, and decoupled Three.js tactical/cinematic replay studio for counter-UAS (C-UAS) operations in mountain terrain.

Licensed under [Apache-2.0](LICENSE).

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
