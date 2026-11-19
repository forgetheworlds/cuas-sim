import { describe, it, expect, beforeAll } from 'vitest';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { loadReplay, type Replay } from '../src/loaders/replay';
import { StructureTimeline, footprintCorners, localToEnu, parseInstallation, servicesAt, stationsAlong, latestBaseEvent, type Installation } from '../src/world/base';
import { BaseModel } from '../src/world/baseMeshes';

// M5 FOB replay (fob_m5, median-DAL seed 8 of a 24-seed sweep; recorded by scripts/m5_fob_run.py)
const RUN = path.resolve(import.meta.dirname, '../../runs/m5_base/replay_fob');
const fetcher = async (n: string) => { const b = await readFile(path.join(RUN, n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; };

let R: Replay; let I: Installation;
beforeAll(async () => { R = await loadReplay('m5_base/replay_fob', fetcher); I = parseInstallation(R.sidecar)!; });
const idx = (name: string) => I.structures.findIndex((s) => s.name === name);

describe('M5 installation data (viewer sidecar)', () => {
  it('parses a full FOB inventory with every required asset class', () => {
    expect(I).not.toBeNull();
    expect(I.structures.length).toBeGreaterThanOrEqual(50);
    const kinds = new Set(I.structures.map((s) => s.kind));
    for (const k of ['runway', 'taxiway', 'helipad', 'aircraft_shelter', 'hangar', 'fuel_tank', 'ammo_magazine', 'toc', 'comms_tower', 'generator',
      'barracks', 'maintenance', 'water_tower', 'bunker', 'ecp', 'radar_shelter']) expect(kinds.has(k), k).toBe(true);
    expect(I.walls.some((w) => w.kind === 'berm')).toBe(true);
    expect(I.walls.some((w) => w.kind === 'hesco')).toBe(true);
    expect(I.fences.length).toBeGreaterThanOrEqual(1);
    expect(I.roads.length).toBeGreaterThanOrEqual(5);
    for (const s of I.structures) {
      expect(s.L).toBeGreaterThan(0); expect(s.W).toBeGreaterThan(0); expect(s.H).toBeGreaterThan(0);
      expect(Number.isFinite(s.z0)).toBe(true); expect(s.dal_weight).toBeGreaterThanOrEqual(0);
    }
  });
  it('keeps the ammunition supply point separated from billets (Q-D >= 400 m)', () => {
    const asp = I.structures.filter((s) => s.kind === 'ammo_magazine'), bil = I.structures.filter((s) => s.kind === 'barracks');
    for (const a of asp) for (const b of bil) expect(Math.hypot(a.cx - b.cx, a.cy - b.cy)).toBeGreaterThanOrEqual(400);
  });
  it('footprint corners and local frame follow ENU yaw (CCW from East)', () => {
    const s = { cx: 100, cy: 50, L: 20, W: 10, yaw_deg: 90 };
    const c = footprintCorners(s);
    expect(c).toHaveLength(4);
    const xs = c.map((p) => p[0]), ys = c.map((p) => p[1]);
    expect(Math.max(...xs) - Math.min(...xs)).toBeCloseTo(10, 6); // L now along North
    expect(Math.max(...ys) - Math.min(...ys)).toBeCloseTo(20, 6);
    const [x, y] = localToEnu(s, 10, 0); expect(x).toBeCloseTo(100, 6); expect(y).toBeCloseTo(60, 6);
  });
  it('stationsAlong spaces points evenly on a polyline', () => {
    const st = stationsAlong([[0, 0], [100, 0], [100, 50]], 25);
    expect(st.length).toBeGreaterThanOrEqual(6);
    for (let i = 1; i < st.length; i++) expect(Math.hypot(st[i].x - st[i - 1].x, st[i].y - st[i - 1].y)).toBeLessThanOrEqual(25 + 1e-6);
    expect(st[0].yaw).toBeCloseTo(0, 6);
  });
});

describe('M5 structure timeline (event-driven damage state)', () => {
  it('comms tower is intact before 117.9 s and destroyed after', () => {
    const tl = new StructureTimeline(I.structures.length, R.events), k = idx('comms_tower');
    expect(tl.at(k, 110).destroyed).toBe(false);
    expect(tl.at(k, 119).destroyed).toBe(true);
  });
  it('POL tank 5 is destroyed and burning after the POL strike (~134 s)', () => {
    const tl = new StructureTimeline(I.structures.length, R.events), k = idx('pol_tank_5');
    expect(tl.at(k, 130).burning).toBe(false);
    const s = tl.at(k, 140); expect(s.destroyed).toBe(true); expect(s.burning).toBe(true);
  });
  it('is time-reversible (state at t independent of query order)', () => {
    const tl = new StructureTimeline(I.structures.length, R.events), k = idx('pol_tank_5');
    const a = tl.at(k, 150); tl.at(k, 10); const b = tl.at(k, 150);
    expect(b).toEqual(a);
  });
  it('services degrade comms PRIMARY -> REROUTE -> BACKUP after the tower loss', () => {
    expect(servicesAt(R.events, 100).comms).toBe('PRIMARY');
    expect(servicesAt(R.events, 125).comms).toBe('REROUTE');
    expect(servicesAt(R.events, 140).comms).toBe('BACKUP');
  });
  it('latestBaseEvent finds the POL strike shortly after it', () => {
    const e = latestBaseEvent(R.events, 136, 12);
    expect(e).not.toBeNull();
    expect(I.structures[e!.structure_id].name).toMatch(/pol_tank/);
  });
});

describe('M5 base meshes (node, no DOM)', () => {
  it('builds every structure plus instanced dressing', () => {
    const m = new BaseModel(I, () => 1200, {});
    expect(m.structures.length).toBe(I.structures.length); // index-aligned with sim structure_id (pavements included)
    expect(m.structures.every((s, k) => s.info.name === I.structures[k].name)).toBe(true);
    expect(m.counts.hesco_cells ?? 0).toBeGreaterThan(20);
    expect(m.counts.fence_posts ?? 0).toBeGreaterThan(50);
    expect((m.counts.trucks ?? 0) + (m.counts.utility_vehicles ?? 0)).toBeGreaterThan(10);
    expect(m.counts.light_poles ?? 0).toBeGreaterThan(10);
    expect(m.counts.t_wall_panels ?? 0).toBeGreaterThan(20);
    expect(m.counts['kind:fuel_tank']).toBe(6);
    const tl = new StructureTimeline(I.structures.length, R.events);
    const u = m.update(tl, 140);
    expect(u.burning.some((s) => s.info.name === 'pol_tank_5')).toBe(true);
  });
});
