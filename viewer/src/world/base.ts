/**
 * M5 installation data model (no Three.js): parses the sidecar `installation` block written by
 * scripts/export_viewer_bundle.py (cuas_sim.terrain.installation.InstallationLayout.to_viewer) and turns the
 * structure / service events of events.jsonl into per-structure damage timelines.
 *
 * All geometry stays in ENU here (footprint corners, yaw CCW from +East); conversion to Three.js happens only through
 * loaders/coords.ts in the mesh builders.
 */
import type { SimEvent } from '../types';

export interface StructureInfo {
  id: number; name: string; kind: string; cx: number; cy: number; z0: number; L: number; W: number; yaw_deg: number;
  H: number; hardness: string; dal_weight: number; unit_cost: number; provides: string[]; occludes: boolean;
  net_explosive_kg: number;
}
export interface WallInfo { name: string; kind: 'berm' | 't_wall' | 'hesco' | string; pts: [number, number][]; H: number; T: number }
export interface FenceInfo { name: string; pts: [number, number][]; H: number }
export interface RoadInfo { name: string; pts: [number, number][]; W: number }
export interface PadInfo { name: string; cx: number; cy: number; L: number; W: number; yaw_deg: number; blend_m?: number }
export interface Installation {
  name: string; structures: StructureInfo[]; walls: WallInfo[]; fences: FenceInfo[]; roads: RoadInfo[]; pads: PadInfo[];
  services: Record<string, any>;
}

export const PAVEMENT_KINDS = new Set(['runway', 'taxiway', 'apron', 'helipad']);

export function parseInstallation(sidecar: any): Installation | null {
  const I = sidecar?.installation;
  if (!I || !Array.isArray(I.structures)) return null;
  const structures: StructureInfo[] = I.structures.map((s: any, i: number) => ({
    id: Number(s.id ?? i), name: String(s.name), kind: String(s.kind), cx: Number(s.cx), cy: Number(s.cy), z0: Number(s.z0),
    L: Number(s.L), W: Number(s.W), yaw_deg: Number(s.yaw_deg ?? 0), H: Number(s.H), hardness: String(s.hardness ?? 'soft'),
    dal_weight: Number(s.dal_weight ?? 0), unit_cost: Number(s.unit_cost ?? 0), provides: (s.provides ?? []).map(String),
    occludes: Boolean(s.occludes ?? true), net_explosive_kg: Number(s.net_explosive_kg ?? 0),
  }));
  return {
    name: String(I.name ?? 'installation'), structures,
    walls: (I.walls ?? []).map((w: any) => ({ name: w.name, kind: w.kind, pts: w.pts, H: Number(w.H), T: Number(w.T ?? 1) })),
    fences: (I.fences ?? []).map((f: any) => ({ name: f.name, pts: f.pts, H: Number(f.H ?? 2.4) })),
    roads: (I.roads ?? []).map((r: any) => ({ name: r.name, pts: r.pts, W: Number(r.W ?? 6) })),
    pads: (I.pads ?? []) as PadInfo[], services: I.services ?? {},
  };
}

/** ENU footprint corners (counter-clockwise) of an oriented box. */
export function footprintCorners(s: { cx: number; cy: number; L: number; W: number; yaw_deg: number }): [number, number][] {
  const a = (s.yaw_deg * Math.PI) / 180, c = Math.cos(a), sn = Math.sin(a), hl = s.L / 2, hw = s.W / 2;
  return ([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]] as [number, number][]).map(([u, v]) => [s.cx + u * c - v * sn, s.cy + u * sn + v * c]);
}

/** Local (u along L, v along W) -> ENU. */
export function localToEnu(s: { cx: number; cy: number; yaw_deg: number }, u: number, v: number): [number, number] {
  const a = (s.yaw_deg * Math.PI) / 180;
  return [s.cx + u * Math.cos(a) - v * Math.sin(a), s.cy + u * Math.sin(a) + v * Math.cos(a)];
}

/** Evenly spaced stations (ENU xy + segment heading) along a polyline. */
export function stationsAlong(pts: [number, number][], spacing: number, offset = 0): { x: number; y: number; yaw: number }[] {
  const out: { x: number; y: number; yaw: number }[] = [];
  let carry = offset;
  for (let i = 0; i + 1 < pts.length; i++) {
    const [x0, y0] = pts[i]!, [x1, y1] = pts[i + 1]!;
    const L = Math.hypot(x1 - x0, y1 - y0); if (L < 1e-6) continue;
    const yaw = Math.atan2(y1 - y0, x1 - x0);
    for (let d = carry; d <= L; d += spacing) out.push({ x: x0 + ((x1 - x0) * d) / L, y: y0 + ((y1 - y0) * d) / L, yaw });
    carry = ((carry - L) % spacing + spacing) % spacing;
  }
  return out;
}

export interface StructureState { hp: number; destroyed: boolean; burning: boolean; burnedOut: boolean; lastHitT: number }
interface Keyframe { t: number; hp?: number; destroyed?: boolean; fireStart?: number; fireEnd?: number }

/**
 * Per-structure state timeline from events: STRUCTURE_HIT (hp after the hit), STRUCTURE_DESTROYED, FIRE_START
 * (duration_s), FIRE_OUT, SECONDARY_DETONATION.  Continuous fire damage is not logged per tick by the sim, so while a
 * structure burns the viewer interpolates hp down at the sim's burn rate (cuas_sim.systems.installation.BURN_HP_RATE).
 */
export const BURN_HP_RATE = 0.004;

export class StructureTimeline {
  private keys: Keyframe[][];
  constructor(public n: number, events: SimEvent[]) {
    this.keys = Array.from({ length: n }, () => []);
    const fires = new Map<number, Keyframe>();
    for (const e of events) {
      const k = Number(e.structure_id);
      if (!Number.isInteger(k) || k < 0 || k >= n) continue;
      const keys = this.keys[k]!;
      if (e.type === 'STRUCTURE_HIT') keys.push({ t: e.t, hp: Number(e.hp) });
      else if (e.type === 'STRUCTURE_DESTROYED') keys.push({ t: e.t, destroyed: true });
      else if (e.type === 'SECONDARY_DETONATION') keys.push({ t: e.t, destroyed: true, hp: 0 });
      else if (e.type === 'FIRE_START') { const f: Keyframe = { t: e.t, fireStart: e.t, fireEnd: e.t + Number(e.duration_s ?? 240) }; fires.set(k, f); keys.push(f); }
      else if (e.type === 'FIRE_OUT') { const f = fires.get(k); if (f) f.fireEnd = e.t; }
    }
    for (const ks of this.keys) ks.sort((a, b) => a.t - b.t);
  }
  at(k: number, t: number): StructureState {
    let hp = 1, destroyed = false, fs = -1, fe = -1, last = -Infinity;
    for (const kf of this.keys[k]!) {
      if (kf.t > t) break;
      if (kf.hp !== undefined) { hp = kf.hp; last = kf.t; }
      if (kf.destroyed) destroyed = true;
      if (kf.fireStart !== undefined) { fs = kf.fireStart; fe = kf.fireEnd!; }
    }
    const burning = fs >= 0 && t >= fs && t < fe;
    if (fs >= 0 && t >= fs) hp = Math.max(0, hp - BURN_HP_RATE * (Math.min(t, fe) - Math.max(fs, last)));
    if (hp <= 0.5) destroyed = true;
    return { hp, destroyed, burning, burnedOut: fs >= 0 && t >= fe, lastHitT: last };
  }
  /** Times of every keyframe (used by the camera director to find "what just happened"). */
  eventTimes(k: number): number[] { return this.keys[k]!.map((x) => x.t); }
}

export interface ServiceStates { power: string; c2: string; comms: string }
export function servicesAt(events: SimEvent[], t: number): ServiceStates {
  const s: ServiceStates = { power: 'ON', c2: 'PRIMARY', comms: 'PRIMARY' };
  for (const e of events) {
    if (e.t > t) break;
    if (e.type === 'SERVICE_STATE' && (e.service === 'power' || e.service === 'c2' || e.service === 'comms')) (s as any)[e.service] = e.state;
  }
  return s;
}

/** Most recent installation event (hit / fire / secondary) at or before t, within `window` seconds. */
export function latestBaseEvent(events: SimEvent[], t: number, window = 12): SimEvent | null {
  let best: SimEvent | null = null;
  for (const e of events) {
    if (e.t > t) break;
    if (t - e.t > window) continue;
    if (['STRUCTURE_HIT', 'STRUCTURE_DESTROYED', 'FIRE_START', 'SECONDARY_DETONATION'].includes(e.type)) best = e;
  }
  return best;
}

/** Deterministic hash-based PRNG (mulberry32) for repeatable decorative placement (vehicles, rubble). */
export function prng(seed: number) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
