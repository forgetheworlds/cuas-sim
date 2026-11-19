---
name: read-only-gauntlet
description: During AI red-teaming, kernel, Blue fire control, gauntlet YAMLs and scoring are read-only.
alwaysApply: true
---
- Writable during red-teaming: `src/cuas_sim/policies/red_candidates/` and `scenarios/candidates/` only.
- Read-only: `src/cuas_sim/core`, `terrain`, `platforms`, `systems`, `command`, `io/metrics.py`, `red_team/`, `scenarios/gauntlet/`.
- Candidates must pass the pre-run contract gate (import-linter, schema, Red budget cap, physics invariants) before any sweep.
