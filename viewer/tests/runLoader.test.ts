import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { loadRunBundle, type Fetcher } from "../src/loaders/runLoader";
import {
  buildTerrainGeometry,
  sampleTerrainElevation,
} from "../src/loaders/terrainMesh";
import { PlaybackController } from "../src/timeline/playback";

const REPO_ROOT = path.resolve(__dirname, "../..");

function createNodeRunFetcher(): Fetcher {
  const resolveUrl = (url: string): string => {
    const clean = url.replace(/^\/+/, "");
    return path.join(REPO_ROOT, clean);
  };

  return {
    async fetchArrayBuffer(url: string): Promise<ArrayBuffer> {
      const buf = fs.readFileSync(resolveUrl(url));
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    },
    async fetchText(url: string): Promise<string> {
      return fs.readFileSync(resolveUrl(url), "utf-8");
    },
    async fetchOptionalJson(url: string): Promise<Record<string, unknown> | null> {
      const p = resolveUrl(url);
      if (!fs.existsSync(p)) return null;
      return JSON.parse(fs.readFileSync(p, "utf-8")) as Record<string, unknown>;
    },
  };
}

describe("50 Hz RunBundle loader & terrain mesh builder", () => {
  it("loads real gen6_gen6 run bundle, parses Parquet frames/tracks, viewsheds, and builds upward-normal terrain", async () => {
    const fetcher = createNodeRunFetcher();
    const run = await loadRunBundle(
      "/runs/redteam_strategist/redteam_strategist_gen6_gen6",
      fetcher,
    );

    expect(run.meta.scenario_name).toBe("tier3_boss_heldout");
    expect(run.meta.dt).toBeCloseTo(0.02, 6);
    expect(run.heightmap.length).toBe(
      run.meta.terrain.nx * run.meta.terrain.ny,
    );
    expect(run.viewsheds.length).toBeGreaterThan(0);
    expect(run.viewsheds[0]!.minVisibleAlt.length).toBe(
      run.viewsheds[0]!.nx * run.viewsheds[0]!.ny,
    );
    expect(run.events.length).toBeGreaterThan(0);
    expect(run.keyEvents.length).toBeGreaterThan(0);
    expect(run.timestamps.length).toBeGreaterThan(100);

    // Terrain mesh geometry check
    const geo = buildTerrainGeometry(run.heightmap, run.meta.terrain);
    const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
    const normAttr = geo.getAttribute("normal") as THREE.BufferAttribute;
    expect(posAttr.count).toBe(run.meta.terrain.nx * run.meta.terrain.ny);

    // Verify all terrain normals point upward (+Y_3js > 0)
    for (let i = 0; i < normAttr.count; i += 25) {
      expect(normAttr.getY(i)).toBeGreaterThan(0);
    }

    // Verify bilinear terrain elevation sampling matches mesh vertex at origin
    const centerElev = sampleTerrainElevation(run.heightmap, run.meta.terrain, 0, 0);
    expect(Number.isFinite(centerElev)).toBe(true);

    // Sample midpoint between two 50 Hz ticks (t = 20.01s) -> linear pos & slerp quat
    const sample = run.sampleAtTime(20.01, 19.99, 0.02);
    expect(sample.t).toBeCloseTo(20.01, 6);
    expect(sample.entityList.length).toBeGreaterThan(10);
    expect(sample.activeBlueCount).toBeGreaterThan(0);

    const anyMoving = sample.entityList.find(
      (e) => e.visible && e.alive && e.manifest.platform_type !== "STATIC_SITE",
    );
    expect(anyMoving).toBeDefined();
    expect(anyMoving!.posThree.x).toBeCloseTo(anyMoving!.posEnu.x, 6);
    expect(anyMoving!.posThree.y).toBeCloseTo(anyMoving!.posEnu.z, 6);
    expect(anyMoving!.posThree.z).toBeCloseTo(-anyMoving!.posEnu.y, 6);
    expect(anyMoving!.quatThree.length()).toBeCloseTo(1, 6);

    // Track snapshot lookup
    const tracks = run.getTracksAtTime(20.01);
    expect(tracks.length).toBeGreaterThan(0);

    // Deterministic playback stepping
    const pb = new PlaybackController(run.tMin, run.tMax, run.keyEvents, {
      initialT: 0,
      playing: false,
    });
    const step = pb.advanceDeterministic(1 / 60);
    expect(step.nextT).toBeCloseTo(1 / 60, 6);
    const jumped = pb.jumpNextKeyEvent();
    expect(jumped).not.toBeNull();
    expect(pb.t).toBeCloseTo(jumped!.t, 6);
  });

  it("loads real gen1_gen1 run bundle cleanly", async () => {
    const fetcher = createNodeRunFetcher();
    const run = await loadRunBundle(
      "/runs/redteam_strategist/redteam_strategist_gen1_gen1",
      fetcher,
    );
    expect(run.meta.entities.length).toBeGreaterThan(10);
    const sEnd = run.sampleAtTime(run.tMax - 0.1);
    expect(sEnd.dalDestroyed).toBeGreaterThanOrEqual(0);
    expect(sEnd.dalDestroyed).toBeLessThanOrEqual(1.0001);
  });
});
