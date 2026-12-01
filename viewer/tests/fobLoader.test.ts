import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { loadRunBundle, type Fetcher } from "../src/loaders/runLoader";
import { buildTerrainGeometry } from "../src/loaders/terrainMesh";
import { CinematicMode } from "../src/modes/cinematic";

const REPO_ROOT = path.resolve(__dirname, "../..");

function createNodeRunFetcher(): Fetcher {
  const resolveUrl = (url: string): string =>
    path.join(REPO_ROOT, url.replace(/^\/+/, ""));
  return {
    async fetchArrayBuffer(url: string): Promise<ArrayBuffer> {
      const buf = fs.readFileSync(resolveUrl(url));
      return buf.buffer.slice(
        buf.byteOffset,
        buf.byteOffset + buf.byteLength,
      ) as ArrayBuffer;
    },
    async fetchText(url: string): Promise<string> {
      return fs.readFileSync(resolveUrl(url), "utf-8");
    },
    async fetchOptionalJson(
      url: string,
    ): Promise<Record<string, unknown> | null> {
      const p = resolveUrl(url);
      if (!fs.existsSync(p)) return null;
      return JSON.parse(fs.readFileSync(p, "utf-8")) as Record<
        string,
        unknown
      >;
    },
  };
}

function createMockRenderer(): THREE.WebGLRenderer {
  return {
    shadowMap: { enabled: false, type: THREE.PCFShadowMap },
  } as unknown as THREE.WebGLRenderer;
}

describe("main-branch FOB replay bundle", () => {
  it("loads the viewer.json sidecar dialect (terrain, entities, viewsheds, installation, 6-column tracks)", async () => {
    const run = await loadRunBundle(
      "/runs/m5_base/replay_fob",
      createNodeRunFetcher(),
    );

    // Terrain is normalised from {res_m, x0, y0} into the v2 TerrainMeta shape.
    expect(run.meta.terrain.nx).toBe(161);
    expect(run.meta.terrain.ny).toBe(101);
    expect(run.meta.terrain.xmin).toBe(0);
    expect(run.meta.terrain.dx).toBe(50);
    expect(run.heightmap.length).toBe(161 * 101);

    // Entities come from the sidecar, with sidc/asset mapped onto nato_sidc/glb_asset.
    expect(run.meta.entities.length).toBe(22);
    const radar = run.meta.entities.find((e) => e.role === "RADAR_SITE");
    expect(radar?.platform_type).toBe("STATIC_SITE");
    expect(radar?.glb_asset).toBe("radar.glb");
    expect(radar?.nato_sidc).toBe("SFGPESR--------");

    // Viewsheds and the 56-structure installation survive the sidecar path.
    expect(run.viewsheds.length).toBe(6);
    expect(run.installation?.name).toBe("fob_valley");
    expect(run.installation?.structures.length).toBe(56);
    expect(run.installation?.walls.length).toBeGreaterThan(0);

    // Track parquet has only t, track_id, est_x, est_y, est_z, cov_r.
    const tracks = run.getTracksAtTime(60);
    expect(tracks.length).toBeGreaterThan(0);
    expect(tracks[0]?.confirmed).toBe(false);
    expect(tracks[0]?.assignedEffector).toBe(-1);

    // DAL is scored through destroyed installation structures at t=140.
    const sample = run.sampleAtTime(140);
    expect(sample.dalDestroyed).toBeGreaterThanOrEqual(0.055 - 1e-9);
    expect(sample.entityList.length).toBe(22);
  });

  it("renders the installation through CinematicMode without DOM-only failures", async () => {
    const run = await loadRunBundle(
      "/runs/m5_base/replay_fob",
      createNodeRunFetcher(),
    );
    const geo = buildTerrainGeometry(run.heightmap, run.meta.terrain);
    const cin = new CinematicMode();
    await cin.init(run, geo, createMockRenderer());

    let prevT = 58;
    for (let t = 59; t <= 175; t += 0.5) {
      cin.update(run.sampleAtTime(t, prevT, 0.5));
      prevT = t;
    }
    // Backward seek must not throw (fires/rubble are rebuilt from the event timeline).
    cin.update(run.sampleAtTime(100, 175, 0));
    expect(Number.isFinite(cin.camera.position.x)).toBe(true);

    cin.dispose();
    geo.dispose();
  });
});
