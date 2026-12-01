import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { loadRunBundle, type Fetcher } from "../src/loaders/runLoader";
import { enuPosToThree } from "../src/loaders/coords";
import { resolveBlastPosition } from "../src/vfx/explosions";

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

function explicitThree(ev: { pos?: unknown }): THREE.Vector3 | null {
  if (!Array.isArray(ev.pos) || ev.pos.length < 3) return null;
  return enuPosToThree(
    Number(ev.pos[0]),
    Number(ev.pos[1]),
    Number(ev.pos[2]),
  );
}

describe("strike / blast anchoring", () => {
  it("puts a MARL direct impact on the structure that was hit, not on the attacker", async () => {
    const run = await loadRunBundle(
      "/runs/m4_modular_marl_seed1001",
      createNodeRunFetcher(),
    );
    const impact = run.events.find(
      (e) => e.type === "DIRECT_IMPACT" && e.other === 8,
    );
    expect(impact).toBeDefined();

    const sample = run.sampleAtTime(impact!.t);
    const target = sample.entities.get(8);
    const attacker = sample.entities.get(10);
    expect(target).toBeDefined();
    expect(attacker).toBeDefined();

    const pos = resolveBlastPosition(impact!, sample);
    expect(pos).not.toBeNull();
    // The blast is anchored on bunker_hq, not on strike_1's last sample.
    expect(pos!.distanceTo(target!.posThree)).toBeLessThan(1e-3);
    if (attacker!.posThree.distanceTo(target!.posThree) > 1) {
      expect(pos!.distanceTo(attacker!.posThree)).toBeGreaterThan(1);
    }

    // The bunker manifest position (1100, -80) matches the blast location.
    const bunker = run.meta.entities.find((e) => e.entity_id === 8);
    expect(bunker?.name).toBe("bunker_hq");
    const enu = pos!;
    expect(Math.hypot(enu.x - bunker!.pos_xy_m![0], -enu.z - bunker!.pos_xy_m![1])).toBeLessThan(1);
  });

  it("uses the victim slot for BLAST destroys and the logged point for warhead detonations", async () => {
    const marl = await loadRunBundle(
      "/runs/m4_modular_marl_seed1001",
      createNodeRunFetcher(),
    );
    const blast = marl.events.find(
      (e) => e.type === "ENTITY_DESTROYED" && e.cause === "BLAST",
    );
    expect(blast).toBeDefined();
    const blastSample = marl.sampleAtTime(blast!.t);
    const victim = blastSample.entities.get(Number(blast!.slot));
    expect(victim).toBeDefined();
    expect(
      resolveBlastPosition(blast!, blastSample)!.distanceTo(victim!.posThree),
    ).toBeLessThan(1e-3);

    const fob = await loadRunBundle(
      "/runs/m5_base/replay_fob",
      createNodeRunFetcher(),
    );
    const detonation = fob.events.find(
      (e) =>
        e.type === "WARHEAD_DETONATION" &&
        Array.isArray(e.pos) &&
        Math.abs(e.t - 133.98) < 0.01,
    );
    expect(detonation).toBeDefined();
    const detSample = fob.sampleAtTime(detonation!.t);
    const anchored = resolveBlastPosition(detonation!, detSample);
    const logged = explicitThree(detonation as { pos?: unknown });
    expect(anchored).not.toBeNull();
    expect(logged).not.toBeNull();
    expect(anchored!.distanceTo(logged!)).toBeLessThan(1e-6);

    // The detonation is on the POL tank pad (tank 18 at 6305, 2468).
    const tank = fob.installation?.structures[18];
    expect(tank?.name).toBe("pol_tank_5");
    const horizontal = Math.hypot(anchored!.x - tank!.cx, -anchored!.z - tank!.cy);
    expect(horizontal).toBeLessThan(15);
  });
});
