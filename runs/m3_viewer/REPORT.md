# Milestone 3 gate summary: Three.js Tactical & Cinematic Studio

Replays: `runs/m2_gauntlet/replays/{gen01,champion}` (single illustrative Tier-3 episodes, **not** representative of
mean performance; in this particular episode Gen-1 scored better than the champion). Rendered headless with Playwright +
SwiftShader (software GL), deterministic `__advanceFrame` stepping, frames on disk, encoded with ffmpeg (libx264,
limited-range yuv420p). Resumable driver: `viewer/scripts/export_loop.sh`.

| clip | mode | window (sim s) | ffprobe | console errors |
|---|---|---|---|---|
| `gen01_split_c2_cinematic.mp4` | split Engineering/C2 + Cinematic | 44–70 | h264 1920x1080 yuv420p 60/1, 1560 frames, 26.00 s | 0 |
| `champion_split_c2_cinematic.mp4` | split Engineering/C2 + Cinematic | 44–72 | h264 1920x1080 yuv420p 60/1, 1680 frames, 28.00 s | 0 |
| `compare_gen01_vs_champion_cinematic.mp4` | side-by-side compare, Cinematic | 44–72 | h264 1920x1080 yuv420p 60/1, 1680 frames, 28.00 s | 0 |

Per-clip details (URL, GL renderer, ffprobe block, stills) are in the matching `*.json`; full browser console captures
in `*.console.json` / `console_*.log` (only the milsymbol and three.quarks banner messages, `info`/`log` level).
Orientation (nose vs velocity) and the ENU→glTF basis are covered by `viewer` vitest. MP4s are not committed (size);
regenerate with the commands in `AGENTS.md`. Known rendering gaps: see `viewer/README.md` § Honest gaps.
