# CUAS-SIM — interactive web demo

A self-contained static build of the replay studio. No backend, no build step on the host.

## Deploy

Upload the **contents of this folder** to any static host, at the domain root or any sub-path:

- Netlify / Vercel / Cloudflare Pages: drag the folder in, or point the publish directory at it.
- S3 + CloudFront, GitHub Pages, nginx: copy `index.html`, `assets/`, `runs/`, `runs.json`.

The build uses relative paths (`CUAS_BASE=./`), so `https://example.com/cuas-demo/` works without changes.

## Local check

```sh
cd cuas-sim-portfolio/web-demo
python3 -m http.server 8100
# open http://127.0.0.1:8100/
```

## Scene URLs

```
/?run=m5_base/replay_fob&mode=split&camera=overwatch
/?run=m5_base/replay_fob&mode=cinematic&camera=base&t=140
/?run=m4_modular_marl_seed1001&mode=split&camera=chase
/?run=m4_modular_marl_seed1001&mode=engineering&camera=overwatch
```

Query parameters:

| Param | Values | Meaning |
| --- | --- | --- |
| `run` | `m5_base/replay_fob`, `m4_modular_marl_seed1001` | run bundle under `runs/` |
| `mode` | `engineering`, `cinematic`, `split` | which renderer(s) to show |
| `camera` | `overwatch`, `chase`, `orbit`, `base` | camera director |
| `t` | seconds | start time |
| `entity` | entity id | preselect a drone |
| `paused` | `1` | start paused |
| `hud` | `0` | hide the interface (clean capture mode) |

## Embed

```html
<div style="position: relative; width: 100%; aspect-ratio: 16 / 9; background: #0d1110;">
  <iframe
    src="https://YOUR-SITE.example/cuas-demo/?run=m5_base/replay_fob&mode=split&camera=overwatch"
    title="CUAS-SIM interactive replay"
    loading="lazy"
    allow="fullscreen"
    style="position: absolute; inset: 0; width: 100%; height: 100%; border: 0;"
  ></iframe>
</div>
```

Use at least **960 × 600** for the split view; the inspector and camera controls need the width.
The iframe is 29 MB of static files on first load, so keep `loading="lazy"` and place it below
the fold unless the demo is the hero.

## Controls

- Timeline scrubber, play/pause, speed (0.1×–4×), previous/next key event.
- Camera: Overwatch, Chase, Orbit, Base (base appears on installation runs).
- Entity inspector: click a drone or a roster row, then chase/orbit it.
- Mode: Engineering (tactical/C2), Cinematic (Three.js), Split (both).

## Adding a run

Copy a run bundle with `meta.json`, `heightmap.bin`, `frames.parquet`, `tracks.parquet`, and
`events.jsonl` into `runs/<scenario>/<name>/`, then append `"<scenario>/<name>"` to `runs.json`.
`viewer.json` is optional and enables the main-branch FOB installation layer.
