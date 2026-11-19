# cuas-sim

Engagement-level constructive simulator: Red UAS swarm vs Blue layered C-UAS defense in mountain terrain.

See [`SPEC.md`](SPEC.md) for the full scientific scope, contracts, and milestone gates.
**Results are comparative evidence under the Model Validity Envelope (SPEC §8.4), not unqualified proof.**

## Status by milestone

| Milestone | Status | Evidence |
|---|---|---|
| M0 Headless kernel, V&V, bench | Gate passed | `tests/vv`, `tests/contracts`, `sim bench`: ~71x real time single-core, 200-seed sweep 39.7 s on 8 cores |
| M1 Layered defense, multi-airframe, DOE | Gate passed | `runs/m1_doe/REPORT.md`: Bait+Split red_score 0.636 [0.611, 0.662] vs High-Dive 0.577, NOE 0.571 |
| M2 3-Tier gauntlet, AI red-teaming | Gate passed | `runs/m2_gauntlet/REPORT.md`: held-out Boss score 0.570 -> 0.692 [0.649, 0.734] over 7 generations, read-only proof |
| M3 Three.js studio, 60 FPS export | Gate passed | `runs/m3_viewer/REPORT.md`: three 1080p60 clips (26-28 s), 0 console errors; `viewer/` vitest |
| M4 RL evasion, UGVs, adaptive Blue | Implemented; see report | `runs/m4/REPORT.md`: `parallel_api_test` passes, UGV tests pass; PPO evasion is a **negative result** (Held-Out red_score PPO − scripted −0.321 [−0.393, −0.249]); adaptive Blue lowers the champion's held-out score 0.675 → 0.574, paired −0.101 [−0.159, −0.043] |
| M5 Base realism (FOB installation layer) | Implemented; see report | `runs/m5_base/REPORT.md`: FOB Valley (56 structures, berms/HESCO/T-walls, fences, roads) with hardness-class blast, LOS occlusion, fires/sympathetic detonation, power/C2/comms dependencies; opt-in scenario `scenarios/fob_m5.yaml`, M0-M4 outputs bit-identical; 1080p60 base clip + stills |
| M5 Eval (V&V, passive defences, FOB DOE) | Implemented; see report | `runs/m5_fob_eval/REPORT.md`: 8 M5 bug fixes + 20 V&V tests; camouflage, decoys, dispersal, hardened shelters, recovery timelines, masking-aware sensor siting (`scenarios/bases/postures/passive_defense.yaml`, `scripts/m5_siting.py`); CRN-paired DOE simple vs FOB (mixed + decap raids, 95 % CIs) and M2 champion vs Gen-1 on a FOB variant (sealed gauntlet untouched) |
| M5-scale Open-source calibration + saturation raids | Implemented; see report | `docs/CALIBRATION.md` (sourced parameter table), `runs/m5_scale/REPORT.md`: CRN raid-size sweep 30/60/120 on the FOB with 95% CIs; opt-in `airframe:` / `calibration: osint_2026`, legacy outputs bit-identical |

All numbers are comparative evidence under the Model Validity Envelope (SPEC §8.4), with 95% CIs in each report.
Large binaries (MP4s, PPO zip, frames) live under the git-ignored `runs/`; the reports, JSON summaries and replays
needed by the viewer are force-added.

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
.venv/bin/ruff check src tests

# M1 DOE / M2 gauntlet
.venv/bin/sim doe --out runs/m1_doe
.venv/bin/sim redteam --generations 8 --tier 3 && .venv/bin/python scripts/m2_report.py
```

## Milestone 3 — Tactical & Cinematic Studio (`viewer/`)

```bash
.venv/bin/python scripts/export_viewer_bundle.py runs/m2_gauntlet/replays/gen01 runs/m2_gauntlet/replays/champion
cd viewer && npm install && npm run dev
# open http://127.0.0.1:5173/?run=m2_gauntlet/replays/gen01&b=m2_gauntlet/replays/champion   (V / S / C keys)
npm test                                   # vitest (coords basis, yaw, replay decode, orientation)
npm run build && node scripts/export_video.mjs --query "run=m2_gauntlet/replays/gen01&mode=split" --t0 44 --t1 70 --out ../runs/m3_viewer/x.mp4
```

Outputs, stills, console logs and the gate summary are in `runs/m3_viewer/` (see `runs/m3_viewer/REPORT.md`).
The replays are single illustrative episodes and are not representative of mean performance.

Long renders are resumable (rerun the same command after an interruption):
`viewer/scripts/export_loop.sh <log> <export args> --chunk 300 --frames-dir <dir> --console-log <log>`.

## Milestone 4: RL evasion, UGVs, adaptive Blue

```bash
uv pip install --python .venv -e ".[rl]"
.venv/bin/pytest -q tests/m4                                   # parallel_api_test, UGV, CommandByNegation
.venv/bin/python scripts/m4_train_ppo.py --minutes 20 --workers 8 --out runs/m4/ppo
.venv/bin/python scripts/m4_eval_evasion.py --kind heldout --seeds 20 --out runs/m4/ppo   # CRN: none / scripted / PPO
.venv/bin/python scripts/m4_eval_evasion.py --kind dev --seeds 14 --out runs/m4/ppo
.venv/bin/python scripts/m4_adaptive_blue.py --trials 60 --search-seeds 3 --eval-seeds 20 --out runs/m4/adaptive_blue
.venv/bin/python scripts/m4_report.py                          # -> runs/m4/REPORT.md + charts
```

UGVs: `platform: GROUND_WHEELED|GROUND_TRACKED` with `policy: ugv_route` (A* over the DEM traversability cost grid).
Blue CommandByNegation: `ScenarioConfig.negation_orders` (empty by default, so M0-M3 runs are bit-identical).

## Milestone 5: base realism (FOB installation layer)

```bash
.venv/bin/pytest -q tests/m5                                    # inventory, Q-D, occlusion, blast, fire, services, determinism
.venv/bin/sim run scenarios/fob_m5.yaml --seed 8 --record
.venv/bin/python scripts/m5_fob_run.py --seeds 24               # sweep + record median-DAL seed -> runs/m5_base/replay_fob
.venv/bin/python scripts/m5_compare.py --seeds 24               # paired with/without installation
.venv/bin/python scripts/m5_regress_snapshot.py runs/m5_base/regress_after.json   # M0-M2 bit-identity hashes
.venv/bin/sim bench --scenario scenarios/fob_m5.yaml --seeds 40
cd viewer && npm test && npm run build
# open http://127.0.0.1:5173/?run=m5_base/replay_fob&mode=cine&cam=base   (C cycles auto / overwatch / base; &focus=<structure>)
# C2 overhead: ?run=m5_base/replay_fob&mode=eng&cam=base
```

Installations are YAML under `scenarios/bases/` (structures with footprint, height, hardness class, DAL weight, role;
walls; fences; roads; graded pads; service dependencies) and are referenced by `ScenarioConfig.installation`
(default `None`, so every earlier scenario, including the sealed gauntlet, is unchanged).

## M5-scale: open-source calibration and saturation raids

```bash
.venv/bin/pytest -q tests/m5_scale                              # parameters inside the documented ranges + behaviours
.venv/bin/python scripts/m5_scale_build.py                      # regenerate saturation_{30,60,120} / bench_{64,128,256}
.venv/bin/sim run scenarios/saturation_60.yaml --seed 1
.venv/bin/python scripts/m5_scale_eval.py --seeds 30 --workers 8 # CRN raid-size sweep -> runs/m5_scale/eval.jsonl
.venv/bin/python scripts/m5_scale_report.py                     # -> runs/m5_scale/REPORT.md + charts
.venv/bin/python scripts/m5_scale_bench.py --seeds 3            # RTF at 64/128/256 entities (wall + CPU time)
```

Red platforms opt into open-source class profiles with `airframe:` (`owa_shahed136`, `decoy_gerbera`, `lm_lancet3`,
`fpv_rf`, `fpv_fiber`, `isr_orlan10`; `platforms/profiles.py`) and staggered `launch_t`; a scenario opts Blue/EW into
`calibration: osint_2026` (35 mm revolver-gun bursts, Coyote-class interceptors, link-budget jamming with INS drift
and FPV failsafe, polar-covariance tracker).  `ScenarioConfig.capacity` sizes WorldState (auto: next multiple of 64);
`kernel: auto|legacy|vector` picks the vectorised scale kernel.  Without these keys every earlier scenario runs the
exact legacy code path (check with `scripts/m5_regress_snapshot.py`).
