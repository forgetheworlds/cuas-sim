#!/usr/bin/env node
/**
 * Deterministic 60 FPS video export (SPEC §9): headless Chromium (SwiftShader software GL when there is no GPU) drives
 * window.__advanceFrame(1/fps) and every composited frame (WebGL canvas + HTML HUD) is piped into ffmpeg (libx264).
 *
 *   npm run build && node scripts/export_video.mjs --query "run=m2_gauntlet/replays/gen01&mode=split" \
 *       --t0 44 --t1 70 --out ../runs/m3_viewer/gen01_split.mp4 [--fps 60 --w 1920 --h 1080 --pre 3 --stills 52,66]
 *
 * Starts `vite preview` on :4173 unless --base is given. Writes <out>.console.json (all browser console messages) and
 * <out>.json (ffprobe duration / resolution / fps, frame count, timings, GL renderer, console error count).
 */
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { launch, openViewer, errorsOf } from './browser.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => (a.startsWith('--') ? [...acc, [a.slice(2), arr[i + 1]?.startsWith('--') || arr[i + 1] === undefined ? '1' : arr[i + 1]]] : acc), []));
const fps = Number(args.fps ?? 60), W = Number(args.w ?? 1920), H = Number(args.h ?? 1080);
const t0 = Number(args.t0 ?? 0), t1 = Number(args.t1 ?? t0 + 20), pre = Number(args.pre ?? 3);
const out = path.resolve(args.out ?? 'out.mp4');
const quality = Number(args.jpeg ?? 92);
fs.mkdirSync(path.dirname(out), { recursive: true });

let server = null;
let base = args.base;
if (!base) {
  base = 'http://127.0.0.1:4173';
  server = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], { cwd: path.resolve(import.meta.dirname, '..'), stdio: 'ignore' });
  for (let i = 0; i < 60; i++) { try { const r = await fetch(base); if (r.ok) break; } catch { /* starting */ } await new Promise((r) => setTimeout(r, 250)); }
}

const started = Date.now();
const { browser, page, logs } = await launch({ width: W, height: H });
const url = `${base}/?export=1&t=${t0 - pre}&t0=${t0}&t1=${t1}&${args.query ?? ''}`;
const { gl } = await openViewer(page, url);
console.log(`[export] ${url}\n[export] GL renderer: ${gl}`);

// Pre-roll (state + VFX advance with the same 1/fps steps, nothing drawn) so trails/smoke already exist at t0
await page.evaluate((x) => window.__seek(x), t0 - pre);
const preFrames = Math.round(pre * fps);
for (let i = 0; i < preFrames; i++) await page.evaluate((d) => window.__advanceFrame(d, false), 1 / fps);

const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-',
  '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(fps), '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
const ffDone = new Promise((res, rej) => ff.on('close', (c) => (c === 0 ? res() : rej(new Error(`ffmpeg exit ${c}`)))));

const stills = (args.stills ? String(args.stills).split(',').map(Number) : []).sort((a, b) => a - b);
const nFrames = Math.round((t1 - t0) * fps);
const stillPaths = [];
const tRender = Date.now();
for (let f = 0; f < nFrames; f++) {
  const { t } = await page.evaluate((d) => window.__advanceFrame(d, true), 1 / fps);
  const buf = await page.screenshot({ type: 'jpeg', quality });
  if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
  while (stills.length && t >= stills[0] - 0.5 / fps) {
    const p = out.replace(/\.mp4$/, `_t${stills.shift().toFixed(1)}.png`);
    await page.screenshot({ path: p, type: 'png' });
    stillPaths.push(p);
  }
  if (f % 60 === 0 || f === nFrames - 1) {
    const el = (Date.now() - tRender) / 1000, per = el / (f + 1);
    console.log(`[export] frame ${f + 1}/${nFrames} t=${t.toFixed(2)} ${(per * 1000).toFixed(0)} ms/frame ETA ${((nFrames - f - 1) * per / 60).toFixed(1)} min`);
  }
}
ff.stdin.end();
await ffDone;
await browser.close();
server?.kill();

const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt:format=duration,size', '-of', 'json', out]).toString());
const errs = errorsOf(logs);
fs.writeFileSync(out.replace(/\.mp4$/, '.console.json'), JSON.stringify(logs, null, 1));
const report = {
  video: out, url, gl_renderer: gl, t0, t1, fps, frames_rendered: nFrames, preroll_s: pre,
  ffprobe: { ...probe.streams[0], duration_s: Number(probe.format.duration), size_bytes: Number(probe.format.size) },
  wall_s: (Date.now() - started) / 1000, ms_per_frame: (Date.now() - tRender) / nFrames,
  console_messages: logs.length, console_errors: errs.length, errors: errs, stills: stillPaths,
};
fs.writeFileSync(out.replace(/\.mp4$/, '.json'), JSON.stringify(report, null, 2));
console.log(`[export] done ${out}: ${report.ffprobe.width}x${report.ffprobe.height} ${report.ffprobe.r_frame_rate} fps ${report.ffprobe.duration_s.toFixed(2)} s, ${report.ffprobe.nb_read_frames} frames, console errors: ${errs.length}`);
if (errs.length) process.exitCode = 2;
