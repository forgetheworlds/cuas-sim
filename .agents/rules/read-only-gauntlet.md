---
trigger: always_on
description: Protect core simulator, gauntlet, and scoring paths from modification during red-teaming
---

# Read-Only Gauntlet Rule

- During AI red-teaming and strategy discovery, `src/cuas_sim/core/`, `src/cuas_sim/platforms/`, `src/cuas_sim/systems/`, `src/cuas_sim/command/blue_fire_control.py`, `src/cuas_sim/red_team/`, `src/cuas_sim/io/`, and `scenarios/gauntlet/` are strictly read-only.
- Candidate strategies may write ONLY under `src/cuas_sim/policies/red_candidates/` and `scenarios/candidates/`.
- Never alter sealed held-out gauntlet scenarios, seeds, or scoring logic.
