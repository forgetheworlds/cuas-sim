#!/usr/bin/env node
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIEWER_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(VIEWER_DIR, "..");

const VALID_MODES = new Set(["engineering", "cinematic", "split"]);
const VALID_CAMERAS = new Set(["overwatch", "chase", "orbit"]);

function printUsage() {
  console.log(`Usage: node scripts/export_video.mjs [options]

Options:
  --run <run_id>        Run ID under runs/ (default: redteam_strategist/redteam_strategist_gen6_gen6)
  --mode <mode>         engineering | cinematic | split (default: split)
  --camera <camera>     overwatch | chase | orbit (default: overwatch)
  --fps <n>             Target FPS (default: 60)
  --width <px>          Output width in pixels (default: 1920)
  --height <px>         Output height in pixels (default: 1080)
  --4k                  Preset 3840x2160 resolution
  --start <sec>         Start simulation time in seconds (default: 0)
  --duration <sec>      Clip duration in seconds (default: full remaining run)
  --hud <0|1>           Show HUD overlay (default: 0)
  --out <mp4_path>      Output MP4 path (default: ../runs/exports/<run_slug>_<mode>.mp4)
  --help                Show this help
`);
}

function parseArgs(argv) {
  const opts = {
    run: "redteam_strategist/redteam_strategist_gen6_gen6",
    mode: "split",
    camera: "overwatch",
    fps: 60,
    width: 1920,
    height: 1080,
    start: 0,
    duration: null,
    hud: 0,
    entity: null,
    scale: null,
    out: null,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      printUsage();
      process.exit(0);
    } else if (arg === "--4k") {
      opts.width = 3840;
      opts.height = 2160;
    } else if (arg === "--run") {
      opts.run = argv[++i];
    } else if (arg === "--mode") {
      opts.mode = argv[++i];
    } else if (arg === "--camera") {
      opts.camera = argv[++i];
    } else if (arg === "--fps") {
      opts.fps = Number(argv[++i]);
    } else if (arg === "--width") {
      opts.width = Number(argv[++i]);
    } else if (arg === "--height") {
      opts.height = Number(argv[++i]);
    } else if (arg === "--start") {
      opts.start = Number(argv[++i]);
    } else if (arg === "--duration") {
      opts.duration = Number(argv[++i]);
    } else if (arg === "--hud") {
      opts.hud = Number(argv[++i]) ? 1 : 0;
    } else if (arg === "--entity") {
      opts.entity = Number(argv[++i]);
    } else if (arg === "--scale") {
      opts.scale = Number(argv[++i]);
    } else if (arg === "--out") {
      opts.out = argv[++i];
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  if (!opts.run) throw new Error("--run must be non-empty");
  if (!VALID_MODES.has(opts.mode)) {
    throw new Error(`Invalid --mode "${opts.mode}" (expected engineering|cinematic|split)`);
  }
  if (!VALID_CAMERAS.has(opts.camera)) {
    throw new Error(`Invalid --camera "${opts.camera}" (expected overwatch|chase|orbit)`);
  }
  if (!Number.isFinite(opts.fps) || opts.fps <= 0) {
    throw new Error(`Invalid --fps: ${opts.fps}`);
  }
  if (!Number.isInteger(opts.width) || opts.width <= 0 || !Number.isInteger(opts.height) || opts.height <= 0) {
    throw new Error(`Invalid dimensions: ${opts.width}x${opts.height}`);
  }
  if (!Number.isFinite(opts.start) || opts.start < 0) {
    throw new Error(`Invalid --start: ${opts.start}`);
  }
  if (opts.duration !== null && (!Number.isFinite(opts.duration) || opts.duration <= 0)) {
    throw new Error(`Invalid --duration: ${opts.duration}`);
  }

  const runSlug = opts.run.replace(/^\/+|\/+$/g, "").replace(/[\\/]+/g, "_");
  const outPath = opts.out
    ? path.resolve(process.cwd(), opts.out)
    : path.resolve(REPO_ROOT, "runs", "exports", `${runSlug}_${opts.mode}.mp4`);

  return { ...opts, outPath };
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 4173;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHttpReady(url, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for preview server at ${url}`);
}

function runCommandSyncStyle(cmd, args, cwd) {
  return new Promise((resolve, reject) => {
    const proc = spawn(cmd, args, { cwd, stdio: "inherit" });
    proc.on("error", reject);
    proc.on("exit", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${cmd} ${args.join(" ")} exited with code ${code}`));
    });
  });
}

async function launchBrowser() {
  const launchArgs = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--no-sandbox",
  ];
  try {
    return await chromium.launch({
      channel: "chrome",
      headless: true,
      args: launchArgs,
    });
  } catch {
    return await chromium.launch({
      headless: true,
      args: launchArgs,
    });
  }
}

function writePipe(stream, chunk) {
  return new Promise((resolve, reject) => {
    const onError = (err) => {
      stream.off("drain", onDrain);
      reject(err);
    };
    const onDrain = () => {
      stream.off("error", onError);
      resolve();
    };
    stream.once("error", onError);
    const ok = stream.write(chunk);
    if (ok) {
      stream.off("error", onError);
      resolve();
    } else {
      stream.once("drain", onDrain);
    }
  });
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));

  if (!fs.existsSync(path.join(VIEWER_DIR, "dist", "index.html"))) {
    console.log("[export] dist/ missing — building viewer first...");
    await runCommandSyncStyle("npm", ["run", "build"], VIEWER_DIR);
  }

  fs.mkdirSync(path.dirname(cfg.outPath), { recursive: true });
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;

  const viteBin = path.join(VIEWER_DIR, "node_modules", ".bin", "vite");
  const previewProc = spawn(
    viteBin,
    ["preview", "--host", "127.0.0.1", "--port", String(port), "--strictPort"],
    { cwd: VIEWER_DIR, stdio: ["ignore", "pipe", "pipe"] },
  );

  let previewStderr = "";
  previewProc.stderr.on("data", (d) => {
    previewStderr += d.toString();
  });

  let browser = null;
  let ffmpegProc = null;

  try {
    await waitForHttpReady(baseUrl, 15000);
    browser = await launchBrowser();

    const context = await browser.newContext({
      viewport: { width: cfg.width, height: cfg.height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    const consoleErrors = [];
    const pageErrors = [];
    const httpErrors = [];
    const failedRequests = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => {
      pageErrors.push(err instanceof Error ? err.stack || err.message : String(err));
    });
    page.on("response", (res) => {
      if (res.status() >= 400) {
        httpErrors.push(`${res.status()} ${res.url()}`);
      }
    });
    page.on("requestfailed", (req) => {
      failedRequests.push(`${req.failure()?.errorText ?? "failed"} ${req.url()}`);
    });

    const targetUrl =
      `${baseUrl}/?run=${encodeURIComponent(cfg.run)}` +
      `&mode=${encodeURIComponent(cfg.mode)}` +
      `&camera=${encodeURIComponent(cfg.camera)}` +
      `&t=${cfg.start}` +
      `&paused=1` +
      `&hud=${cfg.hud}` +
      (cfg.entity !== null && Number.isFinite(cfg.entity) ? `&entity=${cfg.entity}` : "") +
      (cfg.scale !== null && Number.isFinite(cfg.scale) ? `&scale=${cfg.scale}` : "") +
      `&export=1`;

    console.log(`[export] Loading ${targetUrl} (${cfg.width}x${cfg.height} @ ${cfg.fps} FPS)`);
    await page.goto(targetUrl, { waitUntil: "networkidle", timeout: 30000 });
    await page.waitForFunction(() => window.__studioReady === true, null, { timeout: 30000 });

    const studioState = await page.evaluate(() => window.__getStudioState());
    const effectiveDuration =
      cfg.duration !== null
        ? cfg.duration
        : Math.max(1 / cfg.fps, studioState.tMax - cfg.start);
    const totalFrames = Math.max(1, Math.round(effectiveDuration * cfg.fps));
    const dt = 1 / cfg.fps;

    console.log(
      `[export] Studio ready (t=${studioState.t.toFixed(2)}s / tMax=${studioState.tMax.toFixed(2)}s). Stepping ${totalFrames} frames -> ${cfg.outPath}`,
    );

    const ffmpegArgs = [
      "-y",
      "-f",
      "image2pipe",
      "-vcodec",
      "png",
      "-r",
      String(cfg.fps),
      "-i",
      "pipe:0",
      "-c:v",
      "libx264",
      "-preset",
      "medium",
      "-crf",
      "18",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      "-r",
      String(cfg.fps),
      cfg.outPath,
    ];

    ffmpegProc = spawn("ffmpeg", ffmpegArgs, { stdio: ["pipe", "ignore", "pipe"] });
    let ffmpegStderr = "";
    ffmpegProc.stderr.on("data", (d) => {
      ffmpegStderr += d.toString();
    });

    const ffmpegDone = new Promise((resolve, reject) => {
      ffmpegProc.on("error", reject);
      ffmpegProc.on("exit", (code) => {
        if (code === 0) resolve();
        else reject(new Error(`ffmpeg exited with code ${code}:\n${ffmpegStderr}`));
      });
    });

    for (let i = 0; i < totalFrames; i++) {
      const stepDt = i === 0 ? 0 : dt;
      await page.evaluate((d) => window.__advanceFrame(d), stepDt);
      const pngBuffer = await page.screenshot({ type: "png" });
      await writePipe(ffmpegProc.stdin, pngBuffer);
      if ((i + 1) % cfg.fps === 0 || i + 1 === totalFrames) {
        console.log(`[export] Encoded frame ${i + 1}/${totalFrames}`);
      }
    }

    ffmpegProc.stdin.end();
    await ffmpegDone;

    if (
      consoleErrors.length > 0 ||
      pageErrors.length > 0 ||
      httpErrors.length > 0 ||
      failedRequests.length > 0
    ) {
      throw new Error(
        `Browser verification failed:\n` +
          `  consoleErrors: ${JSON.stringify(consoleErrors)}\n` +
          `  pageErrors: ${JSON.stringify(pageErrors)}\n` +
          `  httpErrors: ${JSON.stringify(httpErrors)}\n` +
          `  failedRequests: ${JSON.stringify(failedRequests)}`,
      );
    }

    const stat = fs.statSync(cfg.outPath);
    if (stat.size <= 0) {
      throw new Error(`Exported file is empty: ${cfg.outPath}`);
    }

    const summary = {
      status: "ok",
      run: cfg.run,
      mode: cfg.mode,
      camera: cfg.camera,
      width: cfg.width,
      height: cfg.height,
      fps: cfg.fps,
      start: cfg.start,
      frames: totalFrames,
      duration_s: Number((totalFrames / cfg.fps).toFixed(4)),
      outPath: cfg.outPath,
      bytes: stat.size,
      consoleErrors: 0,
      pageErrors: 0,
      httpErrors: 0,
    };
    console.log(JSON.stringify(summary, null, 2));
  } catch (err) {
    if (previewStderr) {
      console.error("[preview stderr]", previewStderr);
    }
    throw err;
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    if (previewProc && !previewProc.killed) {
      previewProc.kill("SIGTERM");
      setTimeout(() => {
        if (!previewProc.killed) previewProc.kill("SIGKILL");
      }, 1000).unref();
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
