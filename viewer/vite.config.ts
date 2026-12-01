import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import { defineConfig, type Plugin } from "vite";

const MIME_TYPES: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".jsonl": "application/x-ndjson; charset=utf-8",
  ".bin": "application/octet-stream",
  ".parquet": "application/octet-stream",
  ".acmi": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".glb": "model/gltf-binary",
};

function createRunsMiddleware(runsRoot: string) {
  const resolvedRoot = path.resolve(runsRoot);

  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? "";
    const pathname = decodeURIComponent(rawUrl.split("?")[0] ?? "");

    if (pathname === "/api/runs") {
      try {
        const discovered: string[] = [];
        const walk = (dir: string, relPrefix: string, depth: number) => {
          if (depth > 3 || !fs.existsSync(dir)) return;
          for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
            if (!entry.isDirectory()) continue;
            const full = path.join(dir, entry.name);
            const rel = relPrefix ? `${relPrefix}/${entry.name}` : entry.name;
            if (fs.existsSync(path.join(full, "meta.json"))) {
              discovered.push(rel);
            } else {
              walk(full, rel, depth + 1);
            }
          }
        };
        walk(resolvedRoot, "", 0);
        discovered.sort();
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.end(JSON.stringify({ runs: discovered }));
      } catch (err) {
        res.statusCode = 500;
        res.end(JSON.stringify({ error: String(err) }));
      }
      return;
    }

    if (!pathname.startsWith("/runs/")) {
      next();
      return;
    }

    const relPath = pathname.slice("/runs/".length);
    const targetPath = path.resolve(resolvedRoot, relPath);
    if (
      targetPath !== resolvedRoot &&
      !targetPath.startsWith(resolvedRoot + path.sep)
    ) {
      res.statusCode = 403;
      res.end("Forbidden");
      return;
    }

    if (!fs.existsSync(targetPath) || !fs.statSync(targetPath).isFile()) {
      res.statusCode = 404;
      res.end(`Not found: ${pathname}`);
      return;
    }

    const ext = path.extname(targetPath).toLowerCase();
    const stat = fs.statSync(targetPath);
    res.statusCode = 200;
    res.setHeader("Content-Type", MIME_TYPES[ext] ?? "application/octet-stream");
    res.setHeader("Content-Length", String(stat.size));
    res.setHeader("Cache-Control", "no-cache");
    fs.createReadStream(targetPath).pipe(res);
  };
}

function serveRunsPlugin(): Plugin {
  const runsDir = path.resolve(__dirname, "../runs");
  return {
    name: "cuas-sim-serve-runs",
    configureServer(server) {
      server.middlewares.use(createRunsMiddleware(runsDir));
    },
    configurePreviewServer(server) {
      server.middlewares.use(createRunsMiddleware(runsDir));
    },
  };
}

export default defineConfig({
  // `CUAS_BASE=./` produces a relocatable static build that can live under any
  // sub-path (portfolio iframe, GitHub Pages project site, etc.).
  base: process.env.CUAS_BASE ?? "/",
  plugins: [serveRunsPlugin()],
  server: {
    port: 5173,
    strictPort: false,
  },
  preview: {
    port: 4173,
    strictPort: false,
  },
  build: {
    outDir: "dist",
    sourcemap: process.env.CUAS_DEMO !== "1",
    chunkSizeWarningLimit: 1500,
  },
});
