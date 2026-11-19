# AGENTS.md — cuas-sim workspace standards

Read `SPEC.md` first. It is the master living specification; milestones (Section 12) are executed strictly in order.

## Environment
- All commands run inside the project-local `.venv` (Python 3.12+). Create/refresh with `uv venv .venv --python 3.13 && uv pip install --python .venv -e ".[dev]"`.
- Never `pip install` into global/system Python. See `.agents/rules/venv-only.md`.

## Commands
- Tests: `.venv/bin/pytest -q` (V&V: `tests/vv`, contracts: `tests/contracts`)
- Lint: `.venv/bin/ruff check src tests` ; truth isolation: `.venv/bin/lint-imports`
- Run: `.venv/bin/sim run scenarios/baseline_m0.yaml --seed 1 --record`
- Bench: `.venv/bin/sim bench`

## Architectural invariants (SPEC §2)
- We own the 8-stage 50 Hz loop (`core/engine.py`); only leaf libraries are imported.
- Truth isolation: `cuas_sim.policies.*` and `cuas_sim.command.blue_fire_control` never import `cuas_sim.core.state` (enforced by import-linter). See `.agents/rules/truth-isolation.md`.
- `can_engage` in `systems/guidance.py` is the single engagement gate for observation builders, fire control and metrics.
- ENU frame, yaw = 0 at +East, CCW positive. Body +X fwd, +Y left, +Z up.
- Every random draw comes from a named subsystem stream in `core/rng.py`.
- Reports frame results as comparative evidence under stated assumptions and print the Model Validity Envelope (`io/metrics.py::VALIDITY_ENVELOPE`).

## Coding standards
- Vectorized NumPy over the 64-slot arrays; no per-entity Python loops on the 50 Hz hot path unless N is tiny and documented.
- Preallocate; no per-tick allocation of large arrays. `reset()` must zero all episode state deterministically.
- New tests for any new physics; keep `tests/contracts` under 3 s total.
