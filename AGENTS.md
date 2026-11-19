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
- M1 DOE: `.venv/bin/sim doe --out runs/m1_doe` (report: `runs/m1_doe/REPORT.md`)
- M2 gauntlet loop: `.venv/bin/sim redteam --generations 8 --tier 3` then `.venv/bin/python scripts/m2_report.py`
  (the loop refuses to run if any read-only path is dirty — commit kernel changes first)

- M3 viewer: `cd viewer && npm run dev` (dev server :5173), `npm test` (vitest), `npm run typecheck`;
  sidecar per replay: `.venv/bin/python scripts/export_viewer_bundle.py <replay_dir>`;
  video: `npm run build && node scripts/export_video.mjs --query "run=...&mode=split|cine|eng|compare" --t0 --t1 --out`.
  Frame conversions live ONLY in `viewer/src/loaders/coords.ts`. Node deps stay in `viewer/node_modules` (never global).
  Long renders: `viewer/scripts/export_loop.sh <log> <export args> --chunk 300 --frames-dir <dir> --console-log <log>`
  (`--speed 2` renders a 2x time-lapse: fixed sim step speed/fps per frame. Raid replays: `scripts/m5_scale_record.py`,
  viewer `?cam=raid&wide=<t>`; >40 air entities switch to compact Red markers, short trails, nearest-mate comms links.
  Raid replays are >100 MB, so they stay out of git; regenerate them with the record script.)
  (resumable: frames on disk, deterministic fast-forward; rerun the same command after an interruption).

- M4 (needs `uv pip install --python .venv -e ".[rl]"`): PettingZoo env `cuas_sim.rl.pettingzoo_env.EvasionParallelEnv`;
  PPO `scripts/m4_train_ppo.py --minutes 20`; eval `scripts/m4_eval_evasion.py`; adaptive Blue
  `scripts/m4_adaptive_blue.py --trials 60`; report `scripts/m4_report.py` -> `runs/m4/REPORT.md` (needs `runs/m4/pytest_m4.xml` from `pytest tests/m4 --junitxml runs/m4/pytest_m4.xml`).
  UGVs: `platform: GROUND_WHEELED|GROUND_TRACKED` + `policy: ugv_route` (A* over `terrain/traversability.cost_grid`).
  Blue CommandByNegation: `ScenarioConfig.negation_orders` (empty by default = M0-M3 behaviour, bit-identical).
  RL truth isolation: `cuas_sim.rl.evasion` never imports WorldState/engine/systems (import-linter); only
  `rl/sensors.py` (sensor-model layer) reads truth to synthesise noisy MAWS / under-fire reports.

- M5 base realism / evaluation: scenario `installation:` = layout name (`fob_valley`), inline dict, or
  `{base: fob_valley, posture: passive_defense, occlusion: true|false}` (postures in `scenarios/bases/postures/`).
  Siting: `scripts/m5_siting.py` -> `scenarios/m5/siting_overrides.yaml`; DOE `scripts/m5_fob_eval.py doe --seeds 160`
  (`--raid decap`), champion re-eval `scripts/m5_fob_eval.py gauntlet --seeds 50`; report `scripts/m5_report.py` ->
  `runs/m5_fob_eval/REPORT.md`.  Bit-identity guard for pre-M5 scenarios: `scripts/m5_regress_snapshot.py`.
  Compare bases on `dal_sites_destroyed` / `leaker_rate_sites` / `cer_sites` (the installation enlarges the DAL).
- M5 base: installation YAML in `scenarios/bases/` (loaded by `terrain/installation.py`, static map data only), runtime
  state in `systems/installation.py` (hp / fire / sympathetic detonation / power-C2-comms service machines).
  Opt-in via `ScenarioConfig.installation` (None = bit-identical M0-M4; check with `scripts/m5_regress_snapshot.py` and
  diff against `runs/m5_base/regress_before.json`). Scenario `scenarios/fob_m5.yaml`; sweep/record `scripts/m5_fob_run.py`;
  paired with/without `scripts/m5_compare.py`; viewer reads `viewer.json["installation"]` (`viewer/src/world/base.ts`,
  `baseMeshes.ts`), `?cam=base[&focus=<structure>]`. Structures live outside the 64 slots (vectorised arrays); the
  `installation` RNG stream is appended last in `core/rng.py` so earlier streams are unchanged.
  `terrain.installation` must not import state/engine/systems/io/command (import-linter contract).

## M2 sandbox (SPEC §6.4)
- Writable by the Red strategy agent: `src/cuas_sim/policies/red_candidates/` and `scenarios/candidates/` only.
- Read-only: everything in `red_team/contract_gate.py::READ_ONLY_PATHS`, incl. `scenarios/gauntlet/*.yaml` (sha256
  `MANIFEST.sha256`, regenerate only via `scripts/build_gauntlet.py`).
- Candidates name targets by class (`target: radar|launcher|bunker|...`, resolved from noisy intel); explicit
  `target_xy` is rejected. Tunables are `$name` placeholders with declared `param_ranges`.
- Held-Out seeds are sealed inside `red_team/runner.py`; the agent sees only the Dev `aar.json` + scalar result.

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
- M5-scale: open-source class profiles in `platforms/profiles.py` (cited in `docs/CALIBRATION.md`; keep values inside
  the documented ranges -- `tests/m5_scale/test_calibration.py` enforces it).  Opt-in only (`airframe:`,
  `calibration:`, `capacity:`, `kernel:`); the legacy scalar paths must stay bit-identical (scripts/m5_regress_snapshot.py).
  Vectorised kernels: `platforms/vector_kinematics.py`, `_update_vec` in the tracker, `_scan_vec` in radar, vector
  broad phases in comms/EW, endgame, red terminal, FC picture.  Eval `scripts/m5_scale_eval.py` (CRN, resumable JSONL),
  report `scripts/m5_scale_report.py`, bench `scripts/m5_scale_bench.py`.
- Defence sizing: `ScenarioConfig.defense_scaling` (`command/defense_scaling.py`). `mode: fixed` / absent = the order
  as written (bit-identical); `mode: ratio` sizes interceptors / launchers (+ reloads) / guns / jammers to the raid
  (defaults + sources: docs/CALIBRATION.md "Defence sizing ratios"). Override any scenario key with
  `--set key.path=value` (`sim run|sweep|bench|inventory`, `scripts/m5_scale_eval.py --arm ratio|fixed|ipt<x>`);
  `sim inventory <scenario>` prints the resolved laydown. Tests: `tests/m5_scale/test_defense_scaling.py`.
