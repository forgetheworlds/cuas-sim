// Steady-state frame timing: node scripts/bench.mjs "<query>" t0 nframes
import { launch, openViewer } from './browser.mjs';
const [query, t0, n] = process.argv.slice(2);
const { browser, page } = await launch();
await openViewer(page, `${process.env.BASE ?? 'http://127.0.0.1:5173'}/?export=1&${query}`);
await page.evaluate((x) => window.__seek(Number(x)), t0);
for (let i = 0; i < 5; i++) await page.evaluate(() => window.__advanceFrame(1 / 60));
let a = Date.now();
for (let i = 0; i < Number(n); i++) await page.evaluate(() => window.__advanceFrame(1 / 60));
const render = (Date.now() - a) / Number(n);
a = Date.now();
for (let i = 0; i < 10; i++) await page.screenshot({ type: 'jpeg', quality: 90 });
console.log(`render ${render.toFixed(0)} ms/frame, jpeg screenshot ${((Date.now() - a) / 10).toFixed(0)} ms`);
await page.screenshot({ path: '/tmp/snaps/bench.png' });
await browser.close();
