# CUAS-SIM — portfolio media

High-resolution motion clips from the merged CUAS-SIM replay studio.

- Simulation core: version-2 CUAS kernel (scenario → 50 Hz telemetry → MARL training).
- Visualization: main-branch Three.js cinematic layer, kept alongside the v2 engineering/C2 renderer.
- Capture: **1920×1080, 30 fps, H.264 CRF 17**. Cinematic clips are HUD-free; the studio clip keeps the full interface.
- GIFs: **960 px wide, 12 fps**, palette-optimised for web previews. MP4s are the high-quality versions.

## Preview

<p align="center">
  <a href="media/cuas-fob-strike.mp4"><img src="media/cuas-fob-strike.gif" width="900" alt="Strike impact on the POL tank farm with persistent fire and smoke"></a><br>
  <em>Strike impact on the POL tank farm. Click for the 1080p MP4.</em>
</p>

<table>
<tr>
<td width="50%">
<a href="media/cuas-fob-base-orbit.mp4"><img src="media/cuas-fob-base-orbit.gif" width="100%" alt="Cinematic orbit over a 56-structure forward operating base"></a><br>
<em>Forward operating base, cinematic orbit.</em>
</td>
<td width="50%">
<a href="media/cuas-marl-split.mp4"><img src="media/cuas-marl-split.gif" width="100%" alt="Split view of the tactical C2 picture and the Three.js replay"></a><br>
<em>MARL engagement, split C2 / cinematic view.</em>
</td>
</tr>
<tr>
<td width="50%">
<a href="media/cuas-marl-bunker-strike.mp4"><img src="media/cuas-marl-bunker-strike.gif" width="100%" alt="MARL strike impacting the command bunker"></a><br>
<em>MARL strike on the command bunker; blast anchored to the target.</em>
</td>
<td width="50%">
<a href="media/cuas-studio-ui.mp4"><img src="media/cuas-studio-ui-poster.jpg" width="100%" alt="Full replay studio interface with timeline, inspector, and camera modes"></a><br>
<em>Full studio UI. <a href="media/cuas-studio-ui.mp4">Watch the MP4</a>.</em>
</td>
</tr>
</table>

<p align="center">
  <a href="media/cuas-fob-fire-orbit.mp4"><img src="media/cuas-fob-fire-orbit-poster.jpg" width="44%" alt="Burning fuel tanks with a smoke column"></a>
  <a href="media/cuas-marl-engineering.mp4"><img src="media/cuas-marl-engineering-poster.jpg" width="44%" alt="Engineering C2 view with tracks and interceptor launches"></a>
</p>

## Clips

| File | What it shows | Suggested caption |
| --- | --- | --- |
| `media/cuas-fob-base-orbit.mp4` | Slow cinematic orbit over a 56-structure forward operating base. Runways, cantonment, POL farm, radar pad. | "A full forward operating base, rebuilt from a 50 Hz replay bundle. Every structure, road, and revetment is data, not set dressing." |
| `media/cuas-fob-strike.mp4` | A strike crosses the fence and detonates on the POL tank farm. Camera cuts to the burning structure; fire and smoke persist. | "Strike impact on the fuel farm. The blast, fire, and structural damage all come from the same event timeline as the simulation." |
| `media/cuas-fob-fire-orbit.mp4` | Post-strike orbit over a burning tank, with persistent fire and a smoke column. | "The replay does not stop at the explosion. Fires burn for their simulated duration and the camera director follows the latest damage event." |
| `media/cuas-marl-split.mp4` | Split view: engineering/C2 picture on the left, Three.js scene on the right, same telemetry. | "Two views of one battle: the tactical picture and the physical replay, frame-locked." |
| `media/cuas-marl-bunker-strike.mp4` | MARL-trained strike package impacts the command bunker; blast anchored on the target. | "A learned strike package reaches the command bunker. The warhead VFX is anchored to the structure that was hit, not to the shooter's last sample." |
| `media/cuas-marl-engineering.mp4` | Tactical picture: tracks, interceptor launch, engagement geometry, viewsheds. | "The engineering view: tracks, interceptor launches, and engagement geometry without leaving the replay." |
| `media/cuas-studio-ui.mp4` | Full studio UI: run picker, scrubber, key events, inspector, camera modes. | "The replay studio. Scrub the timeline, jump key events, inspect a drone, switch between C2 and cinematic cameras." |

Older main-branch raid captures are kept in `media/archive/` at their original 860 px / 6–10 fps quality:

| File | What it shows | Suggested caption |
| --- | --- | --- |
| `media/archive/cuas-fob-base-raid.gif` | Main-branch FOB raid sequence (pre-rendered). | "Base defence at raid scale." |
| `media/archive/cuas-champion-split-raid.gif` | Champion policy, split tactical/3D raid (pre-rendered). | "A trained defender versus a full raid, tactical and physical views." |
| `media/archive/cuas-raid-120.gif` | 120-drone saturation raid (pre-rendered). | "Saturation: 120 drones against the full defensive stack." |

Poster frames (`media/*-poster.jpg`) are extracted from the first frame of each clip for video thumbnails.

## Interactive web demo

`web-demo/` is a static, deployable build of the full studio (scrubbing, chase/orbit cameras,
entity inspector, engineering/cinematic/split modes). Upload the folder to any static host and
embed it:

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

- `web-demo/README.md` lists scene URLs, query parameters, controls, and deployment notes.
- `cuas-sim-web-demo.zip` is the same folder zipped for drag-and-drop hosting.
- No backend: `runs.json` provides the run list; the MP4s above are separate media assets.

## Embedding the video clips on a site

`embed-example.html` is a working, responsive example. The short version:

```html
<video autoplay muted loop playsinline preload="metadata"
       poster="media/cuas-fob-strike-poster.jpg">
  <source src="media/cuas-fob-strike.mp4" type="video/mp4" />
</video>
```

- Copy `embed-example.html` and `media/` into the site, or point `src`/`poster` at a CDN.
- Keep `muted` and `playsinline`; without them browsers block autoplay (especially iOS).
- `preload="metadata"` loads the poster and duration first. For very heavy pages use
  `preload="none"` plus the poster and start playback with an IntersectionObserver.
- The MP4s are silent H.264, so they play in every current browser without a plugin.
- `media-manifest.json` maps each clip to its poster, dimensions, duration, and caption.

## How the clips were captured

`capture_clips.cjs` connects to the running studio over CDP and advances the replay with the
deterministic `window.__advanceFrame(1/30)` hook, taking one 2× screenshot per frame. The same
hook is used by the export path, so the motion is exactly the telemetry timeline, not a
real-time screen recording.

The viewer is at `http://127.0.0.1:5175/` while the dev server runs. Example scene URLs:

```
/?run=m5_base/replay_fob&mode=cinematic&camera=base&t=133.4&paused=1&hud=0
/?run=m4_modular_marl_seed1001&mode=split&camera=overwatch&t=50&paused=1&hud=0
```

## What changed to make these shots possible

- Dual-format loader: v2 `meta.json` bundles and main-branch `viewer.json` sidecar bundles.
- Main-branch installation renderer: structures, roads, revetments, damage states, rubble,
  persistent structure fires, and the base camera director.
- Main-branch terrain textures and GLB assets layered onto the v2 cinematic mode.
- Both renderers preserved: **Engineering** (v2 tactical/C2), **Cinematic** (Three.js), **Split**.
- Strike/blast anchoring fixed so `DIRECT_IMPACT`, `PROX_DETONATE`, and `BLAST` events resolve
  to the target (or victim) rather than the attacker's last sample.
