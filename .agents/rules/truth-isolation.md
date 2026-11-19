---
trigger: always_on
description: Enforce architectural truth isolation between WorldState and perception/policy/metric modules
---

# Truth Isolation Rule

- `cuas_sim.policies.*`, `cuas_sim.command.blue_fire_control`, `cuas_sim.command.observation`, `cuas_sim.io.metrics`, `cuas_sim.command.picture`, and `cuas_sim.systems.guidance` MUST NEVER import `cuas_sim.core.state` (`WorldState`).
- Policies and fire control may consume only `TacticalPicture` (`picture_visible`), `OwnshipObs` (`nav_pos`/`nav_vel`), `EffectorView`, and `can_engage(...)`.
- Verify compliance before finishing any change by running `.venv/bin/lint-imports`.
