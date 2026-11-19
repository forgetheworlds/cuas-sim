---
name: truth-isolation
description: Policies and Blue fire control must never read ground truth WorldState.
alwaysApply: true
---
- `cuas_sim.policies.*` and `cuas_sim.command.blue_fire_control` must not import `cuas_sim.core.state` (import-linter contract in `pyproject.toml`; run `.venv/bin/lint-imports`).
- Red local policies consume only ownship `nav_pos`/`nav_vel` and perceived observation tables built by `command/observation.py`.
- Blue fire control consumes only the buffered (previous-tick) EKF tactical picture.
- Interceptor terminal guidance uses seeker measurements + gated association, never target truth.
- All engagement legality goes through `systems.guidance.can_engage`.
