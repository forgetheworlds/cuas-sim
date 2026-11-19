# cuas-sim

Engagement-level constructive simulator: Red UAS swarm vs Blue layered C-UAS defense in mountain terrain.

See [`SPEC.md`](SPEC.md) for the full scientific scope, contracts, and milestone gates.
**Results are comparative evidence under the Model Validity Envelope (SPEC §8.4), not unqualified proof.**

## Milestone 0 status

Headless kernel, analytic V&V suite, contract tests, baseline scenario, `sim run` / `sim bench`.

## Setup

```bash
uv venv .venv --python 3.13
uv pip install --python .venv -e ".[dev]"
```

## Commands (always via `.venv`)

```bash
.venv/bin/pytest -q
.venv/bin/lint-imports
.venv/bin/sim run scenarios/baseline_m0.yaml --seed 1 --record
.venv/bin/sim bench
```
