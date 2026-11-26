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
 *
 * Resumable: frames are written as JPEGs to <out>.frames/ (override with --frames-dir). On restart the script counts the
 * contiguous frames already on disk, replays pre-roll + those frames with draw=false (state/VFX advance only, same 1/fps
 * steps => same deterministic state) and continues. --chunk N renders at most N new frames then exits with code 3
 * ("more to do"), so a shell loop can run it in bounded pieces. All Playwright per-call timeouts are disabled (software
 * GL frames can take >30 s under load). Encoding to MP4 happens once all frames exist. --console-log appends every
 * browser console message (all chunks) to a plain-text log. A failed frame/page crash relaunches the browser (and the
 * preview server if it died) and resumes from disk, up to --retries N (default 8) consecutive no-progress failures.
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
const chunk = args.chunk ? Number(args.chunk) : Infinity;
// --speed k: sim seconds per video second (time-lapse, e.g. 2 = 2x). Passed to the viewer as rate=k, so each
// __advanceFrame(1/fps) moves sim time by k/fps and the HUD shows "kx". Do not also put rate= in --query.
const speed = Number(args.speed ?? 1), step = speed / fps;
const framesDir = path.resolve(args['frames-dir'] ?? out.replace(/\.mp4$/, '.frames'));
const consoleLog = args['console-log'] ? path.resolve(args['console-log']) : null;
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.mkdirSync(framesDir, { recursive: true });
const framePath = (f) => path.join(framesDir, `f${String(f).padStart(6, '0')}.jpg`);

let server = null;
let base = args.base;
if (!base) {
  base = 'http://127.0.0.1:4173';
  server = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], { cwd: path.resolve(import.meta.dirname, '..'), stdio: 'ignore' });
  for (let i = 0; i < 60; i++) { try { const r = await fetch(base); if (r.ok) break; } catch { /* starting */ } await new Promise((r) => setTimeout(r, 250)); }
}

const started = Date.now();
const nFrames = Math.round(((t1 - t0) / speed) * fps);
let done = 0;
while (done < nFrames && fs.existsSync(framePath(done)) && fs.statSync(framePath(done)).size > 1000) done++;
const stillsDone = (args.stills ? String(args.stills).split(',').map(Number) : []);
const stillName = (x) => out.replace(/\.mp4$/, `_t${x.toFixed(1)}.png`);
const url = `${base}/?export=1&t=${t0 - pre}&t0=${t0}&t1=${t1}${speed !== 1 ? `&rate=${speed}` : ''}&${args.query ?? ''}`;
if (speed !== 1 && /(^|&)rate=/.test(args.query ?? '')) throw new Error('use --speed instead of rate= in --query');
let browser = null, logs = [];
const appendConsole = (from) => {
  if (!consoleLog) return;
  const lines = logs.slice(from).map((l) => `${l.t} [${l.type}] ${l.text}`);
  if (lines.length) fs.appendFileSync(consoleLog, lines.join('\n') + '\n');
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const serverUp = async () => { try { return (await fetch(base)).ok; } catch { return false; } };
/** Make sure the preview server answers; (re)start it when we own it. */
const ensureServer = async () => {
  if (await serverUp()) return;
  if (args.base) throw new Error(`viewer server ${base} is not answering`);
  server?.kill();
  server = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], { cwd: path.resolve(import.meta.dirname, '..'), stdio: 'ignore' });
  for (let i = 0; i < 120 && !(await serverUp()); i++) await sleep(250);
  if (!(await serverUp())) throw new Error('vite preview did not start');
};
const savePrevConsole = () => {
  const f = out.replace(/\.mp4$/, '.console.json');
  const prev = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f)) : [];
  fs.writeFileSync(f, JSON.stringify([...prev, ...logs], null, 1));
};
let logged = 0;
// A session = one browser launch. Any failure (page crash/OOM, closed target, dead server) ends the session; the
// outer loop relaunches the browser, replays frames already on disk with draw=false and carries on (--retries N).
const maxRetries = Number(args.retries ?? 8);
const runSession = async (stop) => {
  await ensureServer();
  const L = await launch({ width: W, height: H });
  browser = L.browser; logs = L.logs; logged = 0;
  const page = L.page;
  page.setDefaultTimeout(0); page.setDefaultNavigationTimeout(0);
  try {
    if (consoleLog) fs.appendFileSync(consoleLog, `# chunk start ${new Date().toISOString()} resume_frame=${done}/${nFrames} url=${url}\n`);
    const { gl } = await openViewer(page, url, 0);
    console.log(`[export] ${url}\n[export] GL renderer: ${gl}\n[export] resuming at frame ${done}/${nFrames}`);
    fs.writeFileSync(path.join(framesDir, 'gl.txt'), gl);
    await page.evaluate((x) => window.__seek(x), t0 - pre);
    // pre-roll (pre sim seconds) + fast-forward over frames already on disk; the viewer applies rate=speed to each 1/fps step
    const skip = Math.round((pre / speed) * fps) + done;
    await page.evaluate(async ([d, n]) => { for (let i = 0; i < n; i++) await window.__advanceFrame(d, false); }, [1 / fps, skip]);
    const tRender = Date.now();
    const first = done;
    for (let f = done; f < stop; f++) {
      const { t } = await page.evaluate((d) => window.__advanceFrame(d, true), 1 / fps);
      let buf = null;
      for (let a = 0; a < 3 && !buf; a++) {
        try { buf = await page.screenshot({ type: 'jpeg', quality, timeout: 0 }); } catch (e) { console.log(`[export] screenshot retry ${a + 1}: ${String(e.message).split('\n')[0]}`); if (page.isClosed()) break; }
      }
      if (!buf) throw new Error(`screenshot failed at frame ${f}`);
      fs.writeFileSync(framePath(f) + '.tmp', buf); fs.renameSync(framePath(f) + '.tmp', framePath(f));
      for (const x of stillsDone) {
        if (Math.abs(t - x) < 0.5 * step + 1e-9 && !fs.existsSync(stillName(x))) await page.screenshot({ path: stillName(x), type: 'png', timeout: 0 });
      }
      done = f + 1;
      if ((f - first) % 60 === 0 || f === stop - 1) {
        const el = (Date.now() - tRender) / 1000, per = el / (f - first + 1);
        console.log(`[export] frame ${f + 1}/${nFrames} t=${t.toFixed(2)} ${(per * 1000).toFixed(0)} ms/frame ETA ${((nFrames - f - 1) * per / 60).toFixed(1)} min`);
        appendConsole(logged); logged = logs.length;
      }
    }
  } finally {
    appendConsole(logged); logged = logs.length;
    savePrevConsole();
    await browser.close().catch(() => {});
  }
};
if (done < nFrames) {
  const stop = Math.min(nFrames, done + chunk);
  let fails = 0;
  while (done < stop) {
    const before = done;
    try { await runSession(stop); }
    catch (e) {
      fails = done > before ? 0 : fails + 1; // only consecutive no-progress failures count
      console.log(`[export] session failed at frame ${done}: ${String(e.message).split('\n')[0]} -- relaunching browser (${fails}/${maxRetries})`);
      if (fails >= maxRetries) { server?.kill(); throw e; }
      await sleep(2000);
    }
  }
  if (done < nFrames) { server?.kill(); console.log(`[export] chunk done, ${done}/${nFrames} frames on disk`); process.exit(3); }
}
const gl = fs.existsSync(path.join(framesDir, 'gl.txt')) ? fs.readFileSync(path.join(framesDir, 'gl.txt'), 'utf8') : 'unknown';
logs = fs.existsSync(out.replace(/\.mp4$/, '.console.json')) ? JSON.parse(fs.readFileSync(out.replace(/\.mp4$/, '.console.json'))) : [];
const stillPaths = stillsDone.map(stillName).filter((p) => fs.existsSync(p));
const tRender = started;
console.log(`[export] encoding ${nFrames} frames from ${framesDir}`);
execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(fps), '-start_number', '0', '-i', path.join(framesDir, 'f%06d.jpg'),
  '-frames:v', String(nFrames), '-vf', 'scale=in_range=full:out_range=limited,format=yuv420p', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(fps), '-movflags', '+faststart', out], { stdio: 'inherit' });
server?.kill();

const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt:format=duration,size', '-of', 'json', out]).toString());
const errs = errorsOf(logs);
fs.writeFileSync(out.replace(/\.mp4$/, '.console.json'), JSON.stringify(logs, null, 1));
const report = {
  video: out, url, gl_renderer: gl, t0, t1, fps, speed, frames_rendered: nFrames, preroll_s: pre,
  ffprobe: { ...probe.streams[0], duration_s: Number(probe.format.duration), size_bytes: Number(probe.format.size) },
  wall_s: (Date.now() - started) / 1000, ms_per_frame: (Date.now() - tRender) / nFrames,
  console_messages: logs.length, console_errors: errs.length, errors: errs, stills: stillPaths,
};
fs.writeFileSync(out.replace(/\.mp4$/, '.json'), JSON.stringify(report, null, 2));
console.log(`[export] done ${out}: ${report.ffprobe.width}x${report.ffprobe.height} ${report.ffprobe.r_frame_rate} fps ${report.ffprobe.duration_s.toFixed(2)} s, ${report.ffprobe.nb_read_frames} frames, console errors: ${errs.length}`);
if (errs.length) process.exitCode = 2;
