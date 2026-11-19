// Quick stills: node scripts/snap.mjs "<query>" out_prefix t1 [t2 ...]   (expects a server on BASE, default dev :5173)
import { launch, openViewer, errorsOf } from './browser.mjs';
import fs from 'node:fs';
const [query, prefix, ...times] = process.argv.slice(2);
const BASE = process.env.BASE ?? 'http://127.0.0.1:5173';
const { browser, page, logs } = await launch();
const t0 = Date.now();
const { gl } = await openViewer(page, `${BASE}/?export=1&${query}`);
console.log('GL:', gl, 'load', Date.now() - t0, 'ms');
for (const t of times.map(Number)) {
  const pre = Number(process.env.PRE ?? 1.0), n = Math.ceil(pre * 20);
  await page.evaluate((x) => { window.__seek(x); }, t - pre);
  for (let i = 0; i < n; i++) await page.evaluate((d) => window.__advanceFrame(d, false), pre / n);
  const a = Date.now();
  await page.evaluate(() => window.__advanceFrame(0));
  const out = `${prefix}_t${t}.png`;
  await page.screenshot({ path: out });
  console.log(out, 'frame+shot', Date.now() - a, 'ms');
}
fs.writeFileSync(`${prefix}_console.json`, JSON.stringify(logs, null, 1));
const errs = errorsOf(logs);
console.log(`console: ${logs.length} msgs, ${errs.length} errors`);
errs.slice(0, 10).forEach((e) => console.log('  ERR', e.type, e.text.slice(0, 400)));
logs.filter((l) => l.type === 'warning').slice(0, 5).forEach((e) => console.log('  WARN', e.text.slice(0, 300)));
await browser.close();
