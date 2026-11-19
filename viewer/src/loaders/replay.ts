/**
 * Replay bundle loader (SPEC §7.2): meta.json, viewer.json (sidecar, scripts/export_viewer_bundle.py),
 * events.jsonl, heightmap.bin (float32 [nx, ny]) and frames.parquet / tracks.parquet decoded in-browser with hyparquet.
 * All kinematics stay in ENU here; conversion to Three.js happens only via coords.ts.
 */
import { parquetRead } from 'hyparquet';

export type Fetcher = (name: string) => Promise<ArrayBuffer>;

export interface EntityInfo {
  slot: number; name: string; team: 'BLUE' | 'RED'; platform_type: string; role: string; sidc: string; asset: string;
  unit_cost: number; bounding_radius_m: number;
}
export interface TerrainInfo { nx: number; ny: number; res_m: number; x0: number; y0: number; zmin: number; zmax: number }
export interface Viewshed { slot: number; name: string; role: string; mast_height_m: number | null; grid: Float32Array }
export interface SimEvent { t: number; type: string; [k: string]: any }

export interface Frames {
  nSteps: number; nEnt: number; t0: number; dt: number; t: Float64Array; ids: number[];
  pos: Float32Array; quat: Float32Array; vel: Float32Array; hp: Float32Array; energy: Float32Array;
  alive: Uint8Array; comms: Uint8Array; gnss: Uint8Array; rwr: Int8Array; mode: Int8Array;
}
export interface TrackRow { track_id: number; x: number; y: number; z: number; cov_r: number }

export interface Replay {
  name: string; meta: any; sidecar: any; terrain: TerrainInfo; heightmap: Float32Array; viewsheds: Viewshed[];
  entities: EntityInfo[]; slotIndex: Map<number, number>; frames: Frames; events: SimEvent[];
  tracksByStep: TrackRow[][]; confirmedT: Map<number, number>; assigned: Map<number, number>; esm: SimEvent[];
}

function b64ToF32(s: string): Float32Array {
  const bin = typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString('binary');
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

async function readColumns(buf: ArrayBuffer, columns: string[]): Promise<Record<string, ArrayLike<any>>> {
  const parts: Record<string, { rowStart: number; data: ArrayLike<any> }[]> = {};
  await parquetRead({
    file: buf, columns,
    onChunk: (c) => { (parts[c.columnName] ??= []).push({ rowStart: c.rowStart, data: c.columnData as ArrayLike<any> }); },
  });
  const out: Record<string, any[]> = {};
  for (const [k, chunks] of Object.entries(parts)) {
    chunks.sort((a, b) => a.rowStart - b.rowStart);
    const n = chunks.reduce((s, c) => Math.max(s, c.rowStart + c.data.length), 0);
    const arr = new Array(n);
    for (const c of chunks) for (let i = 0; i < c.data.length; i++) arr[c.rowStart + i] = c.data[i];
    out[k] = arr;
  }
  return out;
}

const num = (v: any) => (typeof v === 'bigint' ? Number(v) : Number(v));

export async function loadReplay(name: string, fetcher: Fetcher): Promise<Replay> {
  const text = async (n: string) => new TextDecoder().decode(await fetcher(n));
  const [metaT, sideT, evT, hmB, frB, trB] = await Promise.all([
    text('meta.json'), text('viewer.json'), text('events.jsonl'), fetcher('heightmap.bin'), fetcher('frames.parquet'),
    fetcher('tracks.parquet').catch(() => null),
  ]);
  const meta = JSON.parse(metaT);
  const sidecar = JSON.parse(sideT);
  const terrain: TerrainInfo = sidecar.terrain;
  const heightmap = new Float32Array(hmB);
  if (heightmap.length !== terrain.nx * terrain.ny) throw new Error(`heightmap size ${heightmap.length} != ${terrain.nx}x${terrain.ny}`);
  const events: SimEvent[] = evT.split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l)).sort((a, b) => a.t - b.t);
  const entities: EntityInfo[] = sidecar.entities;
  const viewsheds: Viewshed[] = sidecar.viewsheds.map((v: any) => ({ ...v, grid: b64ToF32(v.min_visible_alt_b64) }));

  const cols = ['t', 'entity_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'alive', 'hp', 'energy', 'rwr_state', 'comms_linked', 'gnss_jammed', 'active_mode'];
  const c = await readColumns(frB, cols);
  const nRows = c.t.length;
  const ids = [...new Set(Array.from(c.entity_id, num))].sort((a, b) => a - b);
  const nEnt = ids.length;
  const nSteps = Math.floor(nRows / nEnt);
  if (nSteps * nEnt !== nRows) throw new Error('frames.parquet is not a dense (t, entity) grid');
  const slotIndex = new Map(ids.map((s, i) => [s, i]));
  const F: Frames = {
    nSteps, nEnt, ids, t: new Float64Array(nSteps), t0: num(c.t[0]), dt: 0,
    pos: new Float32Array(nRows * 3), quat: new Float32Array(nRows * 4), vel: new Float32Array(nRows * 3),
    hp: new Float32Array(nRows), energy: new Float32Array(nRows), alive: new Uint8Array(nRows), comms: new Uint8Array(nRows),
    gnss: new Uint8Array(nRows), rwr: new Int8Array(nRows), mode: new Int8Array(nRows),
  };
  for (let r = 0; r < nRows; r++) {
    const s = Math.floor(r / nEnt);
    const e = slotIndex.get(num(c.entity_id[r]))!;
    const k = s * nEnt + e;
    if (e === 0) F.t[s] = num(c.t[r]);
    F.pos[k * 3] = c.x[r]; F.pos[k * 3 + 1] = c.y[r]; F.pos[k * 3 + 2] = c.z[r];
    F.quat[k * 4] = c.qx[r]; F.quat[k * 4 + 1] = c.qy[r]; F.quat[k * 4 + 2] = c.qz[r]; F.quat[k * 4 + 3] = c.qw[r];
    F.vel[k * 3] = c.vx[r]; F.vel[k * 3 + 1] = c.vy[r]; F.vel[k * 3 + 2] = c.vz[r];
    F.alive[k] = c.alive[r] ? 1 : 0; F.hp[k] = c.hp[r]; F.energy[k] = c.energy[r];
    F.rwr[k] = num(c.rwr_state[r]); F.comms[k] = c.comms_linked[r] ? 1 : 0; F.gnss[k] = c.gnss_jammed[r] ? 1 : 0;
    F.mode[k] = num(c.active_mode[r]);
  }
  F.dt = nSteps > 1 ? (F.t[nSteps - 1] - F.t[0]) / (nSteps - 1) : 0.02;

  const tracksByStep: TrackRow[][] = Array.from({ length: nSteps }, () => []);
  if (trB) {
    const tc = await readColumns(trB, ['t', 'track_id', 'est_x', 'est_y', 'est_z', 'cov_r']);
    for (let r = 0; r < tc.t.length; r++) {
      const s = Math.round((num(tc.t[r]) - F.t0) / F.dt);
      if (s < 0 || s >= nSteps) continue;
      tracksByStep[s].push({ track_id: num(tc.track_id[r]), x: tc.est_x[r], y: tc.est_y[r], z: tc.est_z[r], cov_r: tc.cov_r[r] });
    }
  }
  const tm = sidecar.tracks_meta ?? {};
  return {
    name, meta, sidecar, terrain, heightmap, viewsheds, entities, slotIndex, frames: F, events, tracksByStep,
    confirmedT: new Map(Object.entries(tm.confirmed_t ?? {}).map(([k, v]) => [Number(k), Number(v)])),
    assigned: new Map(Object.entries(tm.assigned_effector ?? {}).map(([k, v]) => [Number(k), Number(v)])),
    esm: sidecar.esm_bearings ?? [],
  };
}

export function httpFetcher(base: string): Fetcher {
  return async (n) => {
    const r = await fetch(`${base.replace(/\/$/, '')}/${n}`);
    if (!r.ok) throw new Error(`${n}: HTTP ${r.status}`);
    return r.arrayBuffer();
  };
}

/** Step index + interpolation fraction for time t (clamped). */
export function stepAt(F: Frames, t: number): [number, number] {
  const u = (t - F.t0) / F.dt;
  if (u <= 0) return [0, 0];
  if (u >= F.nSteps - 1) return [F.nSteps - 1, 0];
  const i = Math.floor(u);
  return [i, u - i];
}

/** Bilinear terrain elevation (ENU metres) from the exact sim heightmap. */
export function terrainElevation(r: Replay, x: number, y: number): number {
  const T = r.terrain;
  const fx = Math.min(Math.max((x - T.x0) / T.res_m, 0), T.nx - 1.000001);
  const fy = Math.min(Math.max((y - T.y0) / T.res_m, 0), T.ny - 1.000001);
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
  const h = r.heightmap, ny = T.ny;
  const z00 = h[ix * ny + iy], z10 = h[(ix + 1) * ny + iy], z01 = h[ix * ny + iy + 1], z11 = h[(ix + 1) * ny + iy + 1];
  return (1 - ax) * ((1 - ay) * z00 + ay * z01) + ax * ((1 - ay) * z10 + ay * z11);
}
