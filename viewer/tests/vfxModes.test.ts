import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import ms from "milsymbol";
import { describe, expect, it } from "vitest";
import { loadRunBundle, type Fetcher } from "../src/loaders/runLoader";
import {
  buildTerrainGeometry,
  sampleTerrainElevation,
} from "../src/loaders/terrainMesh";
import { CinematicMode } from "../src/modes/cinematic";
import { EngineeringMode, normalizeSidc } from "../src/modes/engineering";
import {
  createEntityAssetInstance,
  disposeAssetInstance,
} from "../src/vfx/assets";
import {
  computeTerrainElevationRange,
  createCinematicTerrainMaterial,
  createEngineeringTerrainMaterial,
} from "../src/vfx/terrainShader";
import type { EntityManifestEntry } from "../src/types";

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

function createMockRenderer(): THREE.WebGLRenderer {
  return {
    shadowMap: { enabled: false, type: THREE.PCFShadowMap },
  } as unknown as THREE.WebGLRenderer;
}

describe("3D Assets (+Z forward), Terrain Shaders, Engineering & Cinematic Modes", () => {
  it("builds +Z-forward symmetrical PBR meshes for all airframe & static site types", () => {
    const entries: EntityManifestEntry[] = [
      {
        entity_id: 1,
        slot: 1,
        name: "fw_strike",
        team: "RED",
        platform_type: "AIR_FIXED_WING",
        role: "STRIKE",
        unit_cost: 15000,
        dal_weight: 0,
        owner_slot: -1,
        glb_asset: "fixed_wing_uav.glb",
        nato_sidc: "10060100001103000000",
      },
      {
        entity_id: 2,
        slot: 2,
        name: "quad_isr",
        team: "RED",
        platform_type: "AIR_QUADCOPTER",
        role: "ISR",
        unit_cost: 4000,
        dal_weight: 0,
        owner_slot: -1,
        glb_asset: "quadcopter_uav.glb",
        nato_sidc: "10060100001103010000",
      },
      {
        entity_id: 3,
        slot: 3,
        name: "int_0",
        team: "BLUE",
        platform_type: "AIR_INTERCEPTOR",
        role: "INTERCEPTOR",
        unit_cost: 25000,
        dal_weight: 0,
        owner_slot: 5,
        glb_asset: "interceptor.glb",
        nato_sidc: "10030100001102000000",
      },
      {
        entity_id: 4,
        slot: 4,
        name: "shorad_0",
        team: "BLUE",
        platform_type: "STATIC_SITE",
        role: "SHORAD_SITE",
        unit_cost: 350000,
        dal_weight: 0.25,
        owner_slot: -1,
        glb_asset: "shorad_turret.glb",
        nato_sidc: "10031500001301010000",
      },
      {
        entity_id: 5,
        slot: 5,
        name: "radar_0",
        team: "BLUE",
        platform_type: "STATIC_SITE",
        role: "RADAR_SITE",
        unit_cost: 500000,
        dal_weight: 0.25,
        owner_slot: -1,
        glb_asset: "radar_truck.glb",
        nato_sidc: "10031500001112000000",
      },
    ];

    for (const ent of entries) {
      const inst = createEntityAssetInstance(ent);
      inst.root.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(inst.root);
      expect(box.isEmpty()).toBe(false);
      // Symmetric across X_local = 0
      expect(Math.abs(box.min.x + box.max.x)).toBeLessThan(1.0);
      // Forward nose extends into +Z_local
      expect(box.max.z).toBeGreaterThan(2.0);
      // Static sites rest cleanly on y >= 0 ground plane
      if (ent.platform_type === "STATIC_SITE") {
        expect(box.min.y).toBeGreaterThanOrEqual(-0.5);
      }
      // Every normalized milsymbol SIDC is valid and renders SVG
      const sym = new ms.Symbol(normalizeSidc(ent.nato_sidc), { size: 42 });
      expect(sym.isValid()).toBe(true);
      expect(sym.asSVG().length).toBeGreaterThan(100);
      disposeAssetInstance(inst);
    }
  });

  it("initializes and steps EngineeringMode and CinematicMode cleanly across events, dt=0, and backward seeks", async () => {
    const fetcher = createNodeRunFetcher();
    const run = await loadRunBundle(
      "/runs/redteam_strategist/redteam_strategist_gen6_gen6",
      fetcher,
    );
    const terrainGeo = buildTerrainGeometry(run.heightmap, run.meta.terrain);
    const { minElev, maxElev } = computeTerrainElevationRange(terrainGeo);
    expect(maxElev).toBeGreaterThan(minElev);

    const engMat = createEngineeringTerrainMaterial(minElev, maxElev);
    const cinMat = createCinematicTerrainMaterial(minElev, maxElev);
    expect(engMat.isMeshStandardMaterial).toBe(true);
    expect(cinMat.isMeshStandardMaterial).toBe(true);
    engMat.dispose();
    cinMat.dispose();

    const mockRenderer = createMockRenderer();
    const eng = new EngineeringMode();
    const cin = new CinematicMode();

    eng.init(run, terrainGeo, mockRenderer);
    await cin.init(run, terrainGeo, mockRenderer);

    // Step across a combat-heavy window containing ESM_BEARING, SHORAD_BURST, DIRECT_IMPACT, CFIT
    const stepDt = 0.05;
    let prevT = 17.5;
    for (let t = 17.55; t <= 25.0; t += stepDt) {
      const sample = run.sampleAtTime(t, prevT, stepDt);
      eng.update(sample);
      cin.update(sample);
      prevT = t;
    }

    // Verify dt === 0 pause/scrub and backward seek do not throw or produce NaN camera positions
    const pausedSample = run.sampleAtTime(25.0, 25.0, 0);
    eng.update(pausedSample);
    cin.update(pausedSample);

    const rewoundSample = run.sampleAtTime(5.0, 25.0, 0);
    eng.update(rewoundSample);
    cin.update(rewoundSample);

    // Verify camera terrain floor clamping prevents underground clipping
    cin.camera.position.set(0, -900, 0);
    cin.update(rewoundSample);
    const groundY = sampleTerrainElevation(run.heightmap, run.meta.terrain, 0, 0);
    expect(cin.camera.position.y).toBeGreaterThanOrEqual(groundY + 15 - 1e-6);

    eng.onResize(960, 1080);
    cin.onResize(960, 1080);
    expect(eng.camera.aspect).toBeCloseTo(960 / 1080, 5);
    expect(cin.camera.aspect).toBeCloseTo(960 / 1080, 5);

    eng.dispose();
    cin.dispose();
    terrainGeo.dispose();
  });
});
