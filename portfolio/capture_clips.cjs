const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const CDP = process.env.CDP_URL || "http://127.0.0.1:52296";
const BASE = "http://127.0.0.1:5175/";
const OUT = "/Users/muadhsambul/Downloads/cuas-sim-portfolio/frames";

const CLIPS = [
  {
    name: "cuas-fob-base-orbit",
    query: "run=m5_base/replay_fob&mode=cinematic&camera=base&t=108&paused=1&hud=0",
    seconds: 6,
  },
  {
    name: "cuas-fob-strike",
    query: "run=m5_base/replay_fob&mode=cinematic&camera=base&t=133.4&paused=1&hud=0",
    seconds: 6,
  },
  {
    name: "cuas-fob-fire-orbit",
    query: "run=m5_base/replay_fob&mode=cinematic&camera=base&t=169.4&paused=1&hud=0",
    seconds: 5,
  },
  {
    name: "cuas-marl-split",
    query: "run=m4_modular_marl_seed1001&mode=split&camera=overwatch&t=50&paused=1&hud=0",
    seconds: 6,
  },
  {
    name: "cuas-marl-bunker-strike",
    query: "run=m4_modular_marl_seed1001&mode=cinematic&camera=orbit&t=53.2&paused=1&hud=0",
    focus: 8,
    seconds: 4,
  },
  {
    name: "cuas-marl-engineering",
    query: "run=m4_modular_marl_seed1001&mode=engineering&camera=overwatch&t=38&paused=1&hud=0",
    seconds: 6,
  },
  {
    name: "cuas-studio-ui",
    query: "run=m5_base/replay_fob&mode=cinematic&camera=base&t=108&paused=1",
    seconds: 4,
  },
];

const FPS = 30;

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.connectOverCDP(CDP);
  const context = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    deviceScaleFactor: 1.5,
  });
  const page = await context.newPage();

  for (const clip of CLIPS) {
    if (process.env.ONLY && clip.name !== process.env.ONLY) continue;
    const seconds = Number(process.env.SECONDS || clip.seconds);
    const dir = path.join(OUT, clip.name);
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir, { recursive: true });

    await page.goto(`${BASE}?${clip.query}`);
    await page.waitForFunction("window.__studioReady === true", null, {
      timeout: 60000,
    });
    await page.waitForTimeout(900);
    if (clip.focus !== undefined) {
      await page.evaluate((id) => window.__focusEntity(id), clip.focus);
      await page.waitForTimeout(400);
    }

    const frames = Math.round(seconds * FPS);
    const dt = 1 / FPS;
    const t0 = Date.now();
    for (let i = 0; i < frames; i++) {
      const file = path.join(dir, `f_${String(i).padStart(4, "0")}.png`);
      await page.screenshot({ path: file });
      await page.evaluate((step) => window.__advanceFrame(step), dt);
    }
    const state = await page.evaluate(() => window.__getStudioState());
    console.log(
      `${clip.name}: ${frames} frames in ${((Date.now() - t0) / 1000).toFixed(1)}s, t=${state.t.toFixed(2)}`,
    );
  }

  await context.close();
  process.exit(0);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
