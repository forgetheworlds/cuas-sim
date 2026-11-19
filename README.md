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
