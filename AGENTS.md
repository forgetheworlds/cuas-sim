# AGENTS.md — Persistent Workspace & Coding Standards

1. **Virtual Environment Only (`.venv`)**
   - Execute all Python commands via `/Users/muadhsambul/.gemini/antigravity/scratch/cuas-sim/.venv/bin/...`.
   - Never install packages into global/system Python. Use `uv pip install --python .venv/bin/python ...`.

2. **Truth Isolation & Double-Buffered Perception**
   - `cuas_sim.policies.*`, `cuas_sim.command.blue_fire_control`, `cuas_sim.command.observation`, `cuas_sim.io.metrics`, `cuas_sim.command.picture`, and `cuas_sim.systems.guidance` MUST NEVER import `cuas_sim.core.state` (`WorldState`).
   - Enforced continuously by `import-linter` (`[tool.importlinter]` in `pyproject.toml`).
   - `tracker` writes `picture_pending`; `Engine` swaps `picture_visible` at the end of each tick. Consumers read only `picture_visible` and ownship `nav_state`.
   - `can_engage` in `cuas_sim.systems.guidance` is the single engagement gate across observation, fire control, and metrics.

3. **Read-Only Gauntlet & Kernel During Red-Teaming**
   - During AI red-teaming / strategy discovery, `src/cuas_sim/core/`, `src/cuas_sim/platforms/`, `src/cuas_sim/systems/`, `src/cuas_sim/command/blue_fire_control.py`, `src/cuas_sim/red_team/`, `src/cuas_sim/io/`, and `scenarios/gauntlet/` are strictly read-only.
   - Candidate strategies may write ONLY under `src/cuas_sim/policies/red_candidates/` and `scenarios/candidates/`.

4. **Notional Physical Parameters**
   - All sensor, RCS, warhead, aerodynamic, and cost parameters in YAML/defaults are generic, textbook-derived order-of-magnitude values tagged `# notional`. Never incorporate classified or real-system performance data.

5. **Scientific Validity Framing & Validity Envelope**
   - Frame all results as comparative evidence under stated assumptions (SPEC §1.2).
   - Every report and CLI sweep output MUST print the §8.4 Model Validity Envelope (`MODEL_VALIDITY_ENVELOPE`).

6. **Coordinate, RNG, & Determinism Conventions**
   - ENU world frame (`+X` East, `+Y` North, `+Z` Up), body FLU (`+X` Forward, `+Y` Left, `+Z` Up), `psi=0` points `+East` CCW toward `+North`.
   - `R_body->ENU = Rz(psi) @ Ry(-theta) @ Rx(phi)`.
   - All randomness must draw from `RngStreams` (`SeedSequence(master_seed).spawn(...)` -> `PCG64`).
   - License for all files: Apache-2.0.
