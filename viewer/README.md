# cuas-sim Tactical & Cinematic Studio (`viewer/`, Milestone 3)

Vanilla **Three.js `WebGLRenderer` + TypeScript + Vite** replay studio with a plain HTML/CSS HUD. The render loop is
our own (`requestAnimationFrame` interactively, `window.__advanceFrame(dt)` for export) — no framework owns it.

> **Framing (SPEC §1.2).** A replay is *one* episode. The M2 Gen-1 and Champion replays are the same sealed Held-Out Boss
> order (`t3_ho_a`) and seed (9100777); in *that* episode the champion scored **0.41** vs Gen-1 **0.47**, while across
> the sealed Held-Out grid the champion's mean was higher (0.692 vs 0.570, `runs/m2_gauntlet/REPORT.md`). The overlay
> says this on every frame. Everything shown is comparative evidence under the Model Validity Envelope (SPEC §8.4,
> press **E** in the viewer to show it).

## Run

```bash
cd viewer
npm install
npm run dev            # http://127.0.0.1:5173/?run=m2_gauntlet/replays/gen01&b=m2_gauntlet/replays/champion
npm test               # vitest: coords basis + yaw tests, replay decode, nose-vs-velocity, quad correction (20 tests)
npm run typecheck
npm run build && npm run preview   # production build on :4173
```

Replay bundles are served from `../runs` under `/runs/...` by a small Vite middleware (dev and preview).
Before opening a new replay, write its sidecar once (uses the sim `.venv`):

```bash
.venv/bin/python scripts/export_viewer_bundle.py runs/m2_gauntlet/replays/gen01 runs/m2_gauntlet/replays/champion
```

### URL parameters
| param | meaning |
|---|---|
| `run=` | primary replay dir under `runs/` (default `m2_gauntlet/replays/gen01`) |
| `b=` | second replay for Compare (e.g. `m2_gauntlet/replays/champion`) |
| `mode=eng\|cine\|split\|compare` | initial layout; `sub=eng\|cine` = pane mode inside compare |
| `t=`, `rate=`, `paused=1` | start time (s), playback speed, start paused |
| `focus=<name>`, `chase=<k>` | force the cinematic chase target (e.g. `q1`) / scale chase distance |
| `quadfix=0` | show the raw logged quadcopter attitude (see *Known kernel issue*) |
| `export=1`, `seed=` | deterministic export mode (no RAF; seeded VFX PRNG) |

### Keys
**V** Engineering ⇄ Cinematic · **S** split (C2 left + Cinematic right) · **C** compare Gen-1 | Champion ·
**Space** play/pause · **- / +** speed 0.1x–4x · **[ / ]** previous/next event · **R** cycle viewshed sensor ·
**O** cinematic chase ⇄ overwatch · **E** validity envelope · drag = orbit (Engineering). Timeline ticks are event
jump markers (click → 2 s before the event).

## Data path
| file | loader | notes |
|---|---|---|
| `frames.parquet` (50 Hz) | `hyparquet` in-browser (`src/loaders/replay.ts`) | dense (t, entity) grid → typed arrays; positions lerped, quaternions slerped |
| `tracks.parquet` | `hyparquet` | `t, track_id, est_xyz, cov_r=trace(P_pos)` |
| `events.jsonl`, `meta.json` | fetch + JSON | drive VFX, markers, event feed, scores |
| `heightmap.bin` | `Float32Array` [nx, ny] | exact sim DEM (80 m grid) |
| `viewer.json` | sidecar from `scripts/export_viewer_bundle.py` | terrain grid geometry, static viewshed grids (`min_visible_alt`), entity manifest (team/type/role/name, MIL-STD-2525C SIDC, .glb key), jammer beam, track confirmation/assignment joined from events. The M2 `meta.json` lacks these, so the script rebuilds the identical ScenarioConfig, spawns at t=0 (no stepping) and **asserts** the heightmap and every t=0 position match the recorded bundle. |

## Frames (`src/loaders/coords.ts`)
`B = [[1,0,0],[0,0,1],[0,-1,0]]`, `p_3js = B p_ENU = (east, up, −north)`,
`R_3js = B R_ENU Bᵀ R_gltf_align` with `R_gltf_align` = +90° about +Y (asset +Z fwd / +Y up / +X left → body fwd/up/left).
The hot path uses the equivalent quaternion form; `tests/coords.test.ts` proves det(B)=+1, East→+X, North→−Z, Up→+Y,
yaw 0 → +East, CCW toward North, pitch-up → +Y, roll sign, and quaternion == matrix reference. `tests/replay.test.ts`
checks on both M2 replays that the glTF nose (through the full chain) lies along the velocity vector
(gen01 median 1.0°, p95 4.8°; champion median 0.3°, p95 3.6°) and that no aircraft is ever inverted.

## Modes
**Engineering / C2** — exact displaced heightmap with hypsometric tint, 50 m / 250 m contours, sun shadow map ("dark
mountain shadows") and darkened radar-masked ground; translucent red **viewshed coverage-floor volume** for the selected
sensor (R cycles radar / SHORAD / jammer / ESM / EO-IR; a target above the surface is in that sensor's static LOS);
**milsymbol** MIL-STD-2525C billboards with names (greyed + red X when destroyed); 25 s trails and altitude stalks;
Blue EKF tracks as **2σ uncertainty circles** (yellow confirmed, grey tentative, cyan assigned to an interceptor);
interceptor→target seeker lines; comms links (solid green / **dashed red when jammed**); jammer beam wedge; RWR rings
(yellow search / red lock); SHORAD tracer lines + burst stars, detonation / CFIT / launch markers; orbit controls.

**Cinematic** — terrain upsampled 3× with Catmull-Rom (exact at the sim nodes, no invented relief) and splatted from CC0
Poly Haven PBR scans (grass-rock / rock by slope / snow by height, rock normal map), per-vertex baked terrain
self-shadow for the fixed sun + a camera-following shadow map for models; **custom analytic sky (Rayleigh-phase sky
gradient + Henyey-Greenstein Mie sun glow + sun disk) and height-dependent aerial-perspective fog** — *not*
three-geospatial (its LUT atmosphere targets ECEF globes + post-processing; poor fit for a flat ENU map under software
GL); Poly Haven HDRI image-based lighting; `.glb` models; three.quarks VFX: velocity-aligned interceptor trails
(`RenderMode.Trail`) + smoke, faint Red UAV trails, SHORAD tracer rounds (stretched billboards, muzzle→burst over the
logged `t_tof`) and airburst puffs + sparks, explosions = flash billboard + fireball + smoke + debris whose particles
spawn smoke wisps via `EmitSubParticleSystem` sub-emitters + PointLight flash, persistent smoke over destroyed sites;
deterministic chase / kill-point overwatch / overwatch director. Models are scaled ×6 (air) / ×2.5 (sites) for
readability and the HUD says so.

**Split** (S) renders C2 left + Cinematic right; **Compare** (C) renders Gen-1 | Champion side by side (either mode).

## Assets (see `public/assets/LICENSES.md`)
* **Real meshes (BSD-3, PX4/PX4-gazebo-models):** Red fixed-wing = `rc_cessna` (rescaled to 1.6 m), Red quad = `x500`.
* **Procedural low-poly stand-ins:** interceptor, radar (spinning antenna), launcher, SHORAD (turret slews to nearest
  Red), bunker, jammer, ESM, EO/IR — built in `tools/build_assets.py` (trimesh) and exported as `.glb`.
* **Real CC0 textures:** Poly Haven `aerial_grass_rock`, `aerial_rocks_02`, `snow_02` (1k), HDRI
  `kloofendal_48d_partly_cloudy_puresky` (1k).
All meshes are converted once at ingest from FLU to glTF +Z-forward with A=[[0,1,0],[0,0,1],[1,0,0]] (det +1).

## Deterministic export (`scripts/export_video.mjs`)
```bash
npm run build
node scripts/export_video.mjs --query "run=m2_gauntlet/replays/gen01&mode=split" --t0 44 --t1 70 \
     --out ../runs/m3_viewer/gen01_split_c2_cinematic.mp4 --stills 50,66      # starts vite preview itself
```
Headless system Chrome via Playwright with **SwiftShader** (`--use-angle=swiftshader`); pre-rolls `--pre` seconds with
the same 1/fps steps (state + particles advance, nothing drawn), then per frame calls `__advanceFrame(1/60)`, takes a
composited JPEG screenshot (canvas + HUD) and pipes it to `ffmpeg -c:v libx264 -crf 18 -pix_fmt yuv420p -r 60`.
`Math.random` (used inside three.quarks) is replaced by a seeded PRNG, so identical inputs give identical frames.
Writes `<out>.json` (ffprobe resolution / fps / duration / frame count, timings, GL renderer, console error count) and
`<out>.console.json` (every browser console message).

## Known kernel issue (reported, not fixed here — kernel is read-only after the M2 gate)
`src/cuas_sim/platforms/quadcopter.py` logs quad attitude as `theta = atan2(a_east, g+a_z)`,
`phi = atan2(-a_north, g+a_z)`: world-frame axes and a nose-**up** sign for forward acceleration, so cruising quads are
logged ≈40° nose-up. The viewer recovers the commanded tilt exactly from the logged angles, rotates it into the body
frame with the logged yaw and applies the sim convention (forward accel ⇒ nose down) — `quadDisplayRpy` in
`coords.ts`, unit-tested; `?quadfix=0` shows the raw data. Fixed-wing and interceptor attitudes are used as logged.

## Honest gaps
* EKF "ellipses" are **circles**: `tracks.parquet` logs only `trace(P_pos)`, not the full covariance.
  False-track flags and per-row confirmation are not logged; confirmation/assignment are joined from events.
* **ESM bearing rays and RWR rings are implemented but never appear in the M2 replays**: Red flew EMCON-silent (no
  `ESM_BEARING` events) and `rwr_state` is 0 throughout.
* Comms links are drawn as a Red team-mate mesh + interceptor↔launcher datalink; the per-pair Friis link matrix is not
  logged, so "jammed" = either end GNSS-jammed or `comms_linked == False`.
* SHORAD burst points are reconstructed (events carry `t, t_tof, track_id` but no burst xyz): the burst is placed on the
  nearest Red truth position at `t + t_tof`.
* Video export is software-rendered (~0.4–1.3 s per 1080p frame), so the gate clips are 26–28 s windows of the climax.
