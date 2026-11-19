import { defineConfig } from 'vitest/config';
import path from 'node:path';

// Replay bundles live in ../runs (outside the viewer); expose them under /runs during dev/preview.
const RUNS = path.resolve(import.meta.dirname, '..', 'runs');

export default defineConfig({
  server: { fs: { allow: [path.resolve(import.meta.dirname, '..')] } },
  plugins: [
    {
      name: 'serve-runs',
      configureServer(server) {
        server.middlewares.use('/runs', (req, res, next) => serveFile(RUNS, req, res, next));
      },
      configurePreviewServer(server) {
        server.middlewares.use('/runs', (req, res, next) => serveFile(RUNS, req, res, next));
      },
    },
  ],
  build: { chunkSizeWarningLimit: 2000 },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] },
});

import fs from 'node:fs';
function serveFile(root: string, req: any, res: any, next: any) {
  const rel = decodeURIComponent((req.url || '/').split('?')[0]);
  const p = path.join(root, rel);
  if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) return next();
  const ext = path.extname(p);
  const type = ext === '.json' ? 'application/json' : ext === '.jsonl' ? 'text/plain' : 'application/octet-stream';
  res.setHeader('Content-Type', type);
  res.setHeader('Content-Length', fs.statSync(p).size);
  fs.createReadStream(p).pipe(res);
}
