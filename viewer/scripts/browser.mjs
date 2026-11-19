// Shared headless-Chromium launcher for stills + video export. Uses the system Chrome (or Playwright's bundled
// Chromium if CHROME_PATH is unset and it is installed) with SwiftShader software GL when no GPU is present.
import { chromium } from 'playwright';
import fs from 'node:fs';

export async function launch({ width = 1920, height = 1080 } = {}) {
  const candidates = [process.env.CHROME_PATH, '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'].filter(Boolean);
  const executablePath = candidates.find((p) => fs.existsSync(p));
  const browser = await chromium.launch({
    executablePath, headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
      '--enable-webgl', '--disable-gpu-sandbox', '--no-sandbox', `--window-size=${width},${height}`],
  });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const logs = [];
  page.on('console', (m) => logs.push({ type: m.type(), text: m.text(), t: new Date().toISOString() }));
  page.on('pageerror', (e) => logs.push({ type: 'pageerror', text: String(e?.stack ?? e), t: new Date().toISOString() }));
  page.on('requestfailed', (r) => logs.push({ type: 'requestfailed', text: `${r.url()} ${r.failure()?.errorText}`, t: new Date().toISOString() }));
  page.on('response', (r) => { if (r.status() >= 400) logs.push({ type: 'httperror', text: `${r.status()} ${r.url()}`, t: new Date().toISOString() }); });
  return { browser, page, logs };
}

export async function openViewer(page, url, timeoutMs = 180000) {
  await page.goto(url, { waitUntil: 'load', timeout: timeoutMs });
  await page.waitForFunction(() => window.__viewerReady === true || !!window.__viewerError, null, { timeout: timeoutMs, polling: 250 });
  const err = await page.evaluate(() => window.__viewerError);
  if (err) throw new Error(`viewer failed: ${err}`);
  const gl = await page.evaluate(() => {
    const c = document.createElement('canvas').getContext('webgl2');
    const ext = c?.getExtension('WEBGL_debug_renderer_info');
    return ext ? c.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown';
  });
  return { gl };
}

export const errorsOf = (logs) => logs.filter((l) => l.type === 'error' || l.type === 'pageerror' || l.type === 'requestfailed' || l.type === 'httperror');
