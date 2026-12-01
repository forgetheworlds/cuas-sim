import * as THREE from "three";
import { parquetRead, type AsyncBuffer } from "hyparquet";
import {
  KEY_EVENT_TYPES,
  type EntityFrameState,
  type EntityManifestEntry,
  type FrameSample,
  type LoadedRun,
  type RawViewshedSite,
  type RunMeta,
  type SimEvent,
  type TerrainMeta,
  type TrackState,
  type ViewshedSite,
} from "../types";
import { parseInstallation, type Installation } from "../world/base";
import { enuPosToThree, enuQuatToThree } from "./coords";

export interface Fetcher {
  fetchArrayBuffer(url: string): Promise<ArrayBuffer>;
  fetchText(url: string): Promise<string>;
  fetchOptionalJson(url: string): Promise<Record<string, unknown> | null>;
}

const defaultBrowserFetcher: Fetcher = {
  async fetchArrayBuffer(url: string): Promise<ArrayBuffer> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);
    }
    return res.arrayBuffer();
  },
  async fetchText(url: string): Promise<string> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch ${url}: ${res.status} ${res.statusText}`);
    }
    return res.text();
  },
  async fetchOptionalJson(url: string): Promise<Record<string, unknown> | null> {
    const res = await fetch(url);
    if (!res.ok) return null;
    return (await res.json()) as Record<string, unknown>;
  },
};

function toAsyncBuffer(ab: ArrayBuffer): AsyncBuffer {
  return {
    byteLength: ab.byteLength,
    slice(start: number, end?: number): ArrayBuffer {
      return ab.slice(start, end);
    },
  };
}

function decodeBase64ToFloat32(b64: string): Float32Array {
  let bytes: Uint8Array;
  if (typeof globalThis.atob === "function") {
    const bin = globalThis.atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
  } else {
    const buf = Buffer.from(b64, "base64");
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const aligned = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(aligned).set(bytes);
  return new Float32Array(aligned);
}

export function decodeViewshedSites(meta: RunMeta): ViewshedSite[] {
  const rawSites: RawViewshedSite[] = meta.viewsheds?.sites ?? [];
  return rawSites.map((s) => ({
    siteSlot: s.site_slot,
    siteX: s.site_x,
    siteY: s.site_y,
    siteZ: s.site_z,
    mastHeightM: s.mast_height_m,
    nx: s.nx,
    ny: s.ny,
    xmin: s.xmin,
    xmax: s.xmax,
    ymin: s.ymin,
    ymax: s.ymax,
    dx: s.dx,
    dy: s.dy,
    minVisibleAlt: decodeBase64ToFloat32(s.min_visible_alt_b64),
  }));
}

function numOr(value: unknown, fallback: number): number {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

/**
 * The main-branch replay bundles store terrain as {nx, ny, res_m, x0, y0}; the v2 bundles store
 * {nx, ny, xmin..ymax, dx, dy}. Normalise both into the v2 TerrainMeta the mesh builder expects.
 */
function normalizeTerrain(raw: any): TerrainMeta {
  if (raw && raw.xmin !== undefined && raw.dx !== undefined) {
    return {
      nx: numOr(raw.nx, 0),
      ny: numOr(raw.ny, 0),
      xmin: numOr(raw.xmin, 0),
      xmax: numOr(raw.xmax, 0),
      ymin: numOr(raw.ymin, 0),
      ymax: numOr(raw.ymax, 0),
      dx: numOr(raw.dx, 1),
      dy: numOr(raw.dy, 1),
      terrain_hash: raw.terrain_hash as string | undefined,
    };
  }
  const nx = numOr(raw?.nx, 0);
  const ny = numOr(raw?.ny, 0);
  const res = numOr(raw?.res_m ?? raw?.dx, 50);
  const x0 = numOr(raw?.x0, 0);
  const y0 = numOr(raw?.y0, 0);
  return {
    nx,
    ny,
    xmin: x0,
    xmax: x0 + Math.max(0, nx - 1) * res,
    ymin: y0,
    ymax: y0 + Math.max(0, ny - 1) * res,
    dx: res,
    dy: res,
    terrain_hash: raw?.terrain_hash as string | undefined,
  };
}

/**
 * Normalise both entity manifest dialects. v2 writes `meta.entities`; main writes a
 * `viewer.json#entities` sidecar with `sidc`/`asset` instead of `nato_sidc`/`glb_asset`.
 */
function normalizeEntities(
  rawMeta: any,
  sidecar: any,
  metrics: Record<string, unknown> | null,
): EntityManifestEntry[] {
  if (Array.isArray(rawMeta?.entities) && rawMeta.entities.length > 0) {
    return rawMeta.entities as EntityManifestEntry[];
  }
  const dal = (metrics?.dal_per_asset ?? {}) as Record<
    string,
    { weight?: number }
  >;
  const list: any[] = Array.isArray(sidecar?.entities) ? sidecar.entities : [];
  const normalizePlatform = (raw: unknown): EntityManifestEntry["platform_type"] => {
    const p = String(raw ?? "").toUpperCase();
    if (p === "STATIC" || p === "STATIC_SITE") return "STATIC_SITE";
    if (p === "QUAD" || p === "QUADCOPTER" || p === "AIR_QUADCOPTER")
      return "AIR_QUADCOPTER";
    if (p === "INTERCEPTOR" || p === "AIR_INTERCEPTOR")
      return "AIR_INTERCEPTOR";
    return "AIR_FIXED_WING";
  };
  return list.map((e) => {
    const slot = numOr(e.slot ?? e.entity_id, 0);
    const dalWeight = dal[String(slot)]?.weight;
    const asset = String(e.asset ?? e.glb_asset ?? "generic");
    return {
      entity_id: slot,
      slot,
      name: String(e.name ?? `entity_${slot}`),
      team: e.team === "BLUE" ? "BLUE" : "RED",
      platform_type: normalizePlatform(e.platform_type),
      role: String(e.role ?? "UNKNOWN"),
      unit_cost: numOr(e.unit_cost, 0),
      dal_weight: numOr(dalWeight ?? e.dal_weight, 0),
      owner_slot: numOr(e.owner_slot, -1),
      glb_asset: asset.endsWith(".glb") ? asset : `${asset}.glb`,
      nato_sidc: String(
        e.sidc ?? e.nato_sidc ?? "10000000000000000000",
      ),
      pos_xy_m: (e.pos_xy_m as [number, number] | undefined) ?? undefined,
    };
  });
}

/**
 * Main-branch `viewer.json` viewsheds are {slot, name, role, mast_height_m, min_visible_alt_b64}
 * on the terrain grid; v2 viewsheds carry their own grid metadata. Fill the sidecar case from
 * the normalised terrain and let the loader seed site x/y from the first telemetry frame.
 */
function normalizeViewsheds(
  rawMeta: any,
  sidecar: any,
  terrain: TerrainMeta,
  entities: EntityManifestEntry[],
): ViewshedSite[] {
  const v2Sites = rawMeta?.viewsheds?.sites;
  if (Array.isArray(v2Sites) && v2Sites.length > 0) {
    return decodeViewshedSites(rawMeta as RunMeta);
  }
  const rawSites: any[] = Array.isArray(sidecar?.viewsheds)
    ? sidecar.viewsheds
    : [];
  return rawSites.map((s) => {
    const slot = numOr(s.slot, 0);
    const ent = entities.find((e) => e.slot === slot);
    return {
      siteSlot: slot,
      siteX: ent?.pos_xy_m?.[0] ?? 0,
      siteY: ent?.pos_xy_m?.[1] ?? 0,
      siteZ: 0,
      mastHeightM: numOr(s.mast_height_m, 0),
      nx: terrain.nx,
      ny: terrain.ny,
      xmin: terrain.xmin,
      xmax: terrain.xmax,
      ymin: terrain.ymin,
      ymax: terrain.ymax,
      dx: terrain.dx,
      dy: terrain.dy,
      minVisibleAlt: decodeBase64ToFloat32(String(s.min_visible_alt_b64 ?? "")),
    };
  });
}

interface EntityTimelineBuilder {
  t: number[];
  x: number[];
  y: number[];
  z: number[];
  qx: number[];
  qy: number[];
  qz: number[];
  qw: number[];
  vx: number[];
  vy: number[];
  vz: number[];
  alive: number[];
  hp: number[];
  energy: number[];
  rwrState: number[];
  commsLinked: number[];
  gnssJammed: number[];
  activeMode: number[];
}

interface EntityTimeline {
  entityId: number;
  manifest: EntityManifestEntry;
  count: number;
  t: Float64Array;
  posEnu: Float64Array; // 3 * count
  quatEnu: Float64Array; // 4 * count
  velEnu: Float64Array; // 3 * count
  alive: Uint8Array;
  hp: Float32Array;
  energy: Float32Array;
  rwrState: Int8Array;
  commsLinked: Uint8Array;
  gnssJammed: Uint8Array;
  activeMode: Int8Array;
  lastIdx: number;
}

const FRAME_COLUMNS = [
  "t",
  "entity_id",
  "x",
  "y",
  "z",
  "qx",
  "qy",
  "qz",
  "qw",
  "vx",
  "vy",
  "vz",
  "alive",
  "hp",
  "energy",
  "rwr_state",
  "comms_linked",
  "gnss_jammed",
  "active_mode",
] as const;

const TRACK_COLUMNS = [
  "t",
  "track_id",
  "est_x",
  "est_y",
  "est_z",
  "cov_r",
  "confirmed",
  "is_false_track",
  "assigned_effector",
] as const;

function findSegmentIndex(
  times: Float64Array,
  count: number,
  t: number,
  hint: number,
): number {
  if (count <= 1) return 0;
  if (hint >= 0 && hint < count - 1) {
    if (times[hint]! <= t && t <= times[hint + 1]!) return hint;
    if (hint + 2 < count && times[hint + 1]! <= t && t <= times[hint + 2]!) {
      return hint + 1;
    }
    if (hint > 0 && times[hint - 1]! <= t && t <= times[hint]!) {
      return hint - 1;
    }
  }
  let lo = 0;
  let hi = count - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const t0 = times[mid]!;
    const t1 = times[mid + 1]!;
    if (t < t0) {
      hi = mid - 1;
    } else if (t > t1) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return Math.max(0, Math.min(count - 2, lo));
}

function parseEventsJsonl(text: string): SimEvent[] {
  const out: SimEvent[] = [];
  const lines = text.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const ev = JSON.parse(trimmed) as SimEvent;
    out.push(ev);
  }
  out.sort((a, b) => a.t - b.t || a.tick - b.tick);
  return out;
}

export async function loadRunBundle(
  runBaseUrl: string,
  fetcher: Fetcher = defaultBrowserFetcher,
): Promise<LoadedRun> {
  const cleanBase = runBaseUrl.replace(/\/+$/, "");
  const runId = cleanBase
    .replace(/^\.\/+/, "")
    .replace(/^\/?runs\//, "");

  const [
    metaText,
    sidecarRaw,
    heightmapBuf,
    eventsText,
    framesBuf,
    tracksBuf,
    aar,
    metricsFile,
  ] = await Promise.all([
    fetcher.fetchText(`${cleanBase}/meta.json`),
    fetcher.fetchOptionalJson(`${cleanBase}/viewer.json`),
    fetcher.fetchArrayBuffer(`${cleanBase}/heightmap.bin`),
    fetcher.fetchText(`${cleanBase}/events.jsonl`),
    fetcher.fetchArrayBuffer(`${cleanBase}/frames.parquet`),
    fetcher.fetchArrayBuffer(`${cleanBase}/tracks.parquet`),
    fetcher.fetchOptionalJson(`${cleanBase}/aar.json`),
    fetcher.fetchOptionalJson(`${cleanBase}/metrics.json`),
  ]);

  const rawMeta = JSON.parse(metaText) as any;
  const sidecar = sidecarRaw as any;
  const heightmap = new Float32Array(heightmapBuf);
  const metrics = (sidecar?.metrics ??
    metricsFile ??
    rawMeta?.metrics ??
    null) as Record<string, unknown> | null;
  const terrain = normalizeTerrain(rawMeta?.terrain ?? sidecar?.terrain);
  const entities = normalizeEntities(rawMeta, sidecar, metrics);
  const viewsheds = normalizeViewsheds(rawMeta, sidecar, terrain, entities);
  const events = parseEventsJsonl(eventsText);
  const keyEvents = events.filter((e) => KEY_EVENT_TYPES.has(e.type));
  const installation: Installation | null = parseInstallation({
    installation: rawMeta?.installation ?? sidecar?.installation,
  });

  const meta: RunMeta = {
    scenario_name: String(
      rawMeta.scenario_name ?? sidecar?.scenario ?? rawMeta.scenario ?? runId,
    ),
    scenario_hash: String(rawMeta.scenario_hash ?? ""),
    master_seed: numOr(rawMeta.master_seed ?? sidecar?.seed, 0),
    dt: numOr(rawMeta.dt ?? rawMeta?.scenario_config?.dt, 0.02),
    t_max: numOr(
      rawMeta.t_max ??
        rawMeta?.scenario_config?.duration_s ??
        (metrics as any)?.t_end_s,
      0,
    ),
    ticks: numOr(rawMeta.ticks, 0),
    scenario: (rawMeta.scenario ??
      rawMeta.scenario_config ??
      {}) as Record<string, unknown>,
    unit_costs: (rawMeta.unit_costs ?? {}) as Record<string, unknown>,
    terrain,
    viewsheds: rawMeta.viewsheds as RunMeta["viewsheds"],
    entities,
    scientific_framing:
      rawMeta.scientific_framing ??
      (sidecar?.validity_envelope as string | undefined),
    model_validity_envelope: rawMeta.model_validity_envelope as
      | string[]
      | undefined,
    installation: rawMeta.installation ?? sidecar?.installation,
  };

  const entitiesById = new Map<number, EntityManifestEntry>();
  for (const ent of meta.entities) {
    entitiesById.set(ent.entity_id, ent);
  }

  // Parse frames.parquet
  let frameRows: unknown[][] = [];
  if (framesBuf.byteLength > 0) {
    await parquetRead({
      file: toAsyncBuffer(framesBuf),
      columns: [...FRAME_COLUMNS],
      rowFormat: "array",
      onComplete: (rows) => {
        frameRows = rows;
      },
    });
  }

  const builders = new Map<number, EntityTimelineBuilder>();
  const timestampSet = new Set<number>();

  for (let r = 0; r < frameRows.length; r++) {
    const row = frameRows[r]!;
    const tVal = Number(row[0]);
    const eid = Number(row[1]);
    timestampSet.add(tVal);

    let b = builders.get(eid);
    if (!b) {
      b = {
        t: [],
        x: [],
        y: [],
        z: [],
        qx: [],
        qy: [],
        qz: [],
        qw: [],
        vx: [],
        vy: [],
        vz: [],
        alive: [],
        hp: [],
        energy: [],
        rwrState: [],
        commsLinked: [],
        gnssJammed: [],
        activeMode: [],
      };
      builders.set(eid, b);
    }
    b.t.push(tVal);
    b.x.push(Number(row[2]));
    b.y.push(Number(row[3]));
    b.z.push(Number(row[4]));
    b.qx.push(Number(row[5]));
    b.qy.push(Number(row[6]));
    b.qz.push(Number(row[7]));
    b.qw.push(Number(row[8]));
    b.vx.push(Number(row[9]));
    b.vy.push(Number(row[10]));
    b.vz.push(Number(row[11]));
    b.alive.push(row[12] ? 1 : 0);
    b.hp.push(Number(row[13]));
    b.energy.push(Number(row[14]));
    b.rwrState.push(Number(row[15]));
    b.commsLinked.push(row[16] ? 1 : 0);
    b.gnssJammed.push(row[17] ? 1 : 0);
    b.activeMode.push(Number(row[18]));
  }

  const sortedTimestamps = Array.from(timestampSet).sort((a, b) => a - b);
  const timestamps = Float64Array.from(sortedTimestamps);
  const tMin = timestamps.length > 0 ? timestamps[0]! : 0;
  const tMax =
    timestamps.length > 0
      ? Math.max(timestamps[timestamps.length - 1]!, meta.ticks * meta.dt)
      : meta.t_max;

  // Compact builders into sorted typed-array EntityTimelines
  const timelines: EntityTimeline[] = [];
  const timelineById = new Map<number, EntityTimeline>();

  const sortedIds = Array.from(builders.keys()).sort((a, b) => a - b);
  for (const eid of sortedIds) {
    const b = builders.get(eid)!;
    const n = b.t.length;
    if (n === 0) continue;

    // Sort indices by t in case rows across row-groups were not sorted
    const order = new Int32Array(n);
    let alreadySorted = true;
    for (let i = 0; i < n; i++) {
      order[i] = i;
      if (i > 0 && b.t[i]! < b.t[i - 1]!) {
        alreadySorted = false;
      }
    }
    if (!alreadySorted) {
      order.sort((ia, ib) => b.t[ia]! - b.t[ib]!);
    }

    const tArr = new Float64Array(n);
    const posArr = new Float64Array(n * 3);
    const quatArr = new Float64Array(n * 4);
    const velArr = new Float64Array(n * 3);
    const aliveArr = new Uint8Array(n);
    const hpArr = new Float32Array(n);
    const energyArr = new Float32Array(n);
    const rwrArr = new Int8Array(n);
    const commsArr = new Uint8Array(n);
    const gnssArr = new Uint8Array(n);
    const modeArr = new Int8Array(n);

    for (let i = 0; i < n; i++) {
      const src = order[i]!;
      tArr[i] = b.t[src]!;
      posArr[i * 3] = b.x[src]!;
      posArr[i * 3 + 1] = b.y[src]!;
      posArr[i * 3 + 2] = b.z[src]!;

      quatArr[i * 4] = b.qx[src]!;
      quatArr[i * 4 + 1] = b.qy[src]!;
      quatArr[i * 4 + 2] = b.qz[src]!;
      quatArr[i * 4 + 3] = b.qw[src]!;

      velArr[i * 3] = b.vx[src]!;
      velArr[i * 3 + 1] = b.vy[src]!;
      velArr[i * 3 + 2] = b.vz[src]!;

      aliveArr[i] = b.alive[src]!;
      hpArr[i] = b.hp[src]!;
      energyArr[i] = b.energy[src]!;
      rwrArr[i] = b.rwrState[src]!;
      commsArr[i] = b.commsLinked[src]!;
      gnssArr[i] = b.gnssJammed[src]!;
      modeArr[i] = b.activeMode[src]!;
    }

    const manifest = entitiesById.get(eid) ?? {
      entity_id: eid,
      slot: eid,
      name: `entity_${eid}`,
      team: "RED",
      platform_type: "AIR_FIXED_WING",
      role: "UNKNOWN",
      unit_cost: 0,
      dal_weight: 0,
      owner_slot: -1,
      glb_asset: "generic.glb",
      nato_sidc: "10000000000000000000",
    };

    const tl: EntityTimeline = {
      entityId: eid,
      manifest,
      count: n,
      t: tArr,
      posEnu: posArr,
      quatEnu: quatArr,
      velEnu: velArr,
      alive: aliveArr,
      hp: hpArr,
      energy: energyArr,
      rwrState: rwrArr,
      commsLinked: commsArr,
      gnssJammed: gnssArr,
      activeMode: modeArr,
      lastIdx: 0,
    };
    timelines.push(tl);
    timelineById.set(eid, tl);
  }

  // Seed static-site / sensor positions from the first telemetry frame. Main-branch manifests
  // omit pos_xy_m, and the viewshed domes need a site anchor on the terrain.
  for (const tl of timelines) {
    if (!tl.manifest.pos_xy_m && tl.count > 0) {
      tl.manifest.pos_xy_m = [tl.posEnu[0]!, tl.posEnu[1]!];
    }
  }
  for (const site of viewsheds) {
    const tl = timelineById.get(site.siteSlot);
    if (tl && tl.count > 0) {
      site.siteX = tl.posEnu[0]!;
      site.siteY = tl.posEnu[1]!;
      site.siteZ = tl.posEnu[2]!;
    }
  }

  // Parse tracks.parquet and group by timestamp. Main-branch bundles carry the 6-column
  // track schema (no confirmed/is_false/assigned metadata); retry with the intersection.
  let trackRows: unknown[][] = [];
  if (tracksBuf.byteLength > 0) {
    try {
      await parquetRead({
        file: toAsyncBuffer(tracksBuf),
        columns: [...TRACK_COLUMNS],
        rowFormat: "array",
        onComplete: (rows) => {
          trackRows = rows;
        },
      });
    } catch {
      trackRows = [];
      await parquetRead({
        file: toAsyncBuffer(tracksBuf),
        columns: [...TRACK_COLUMNS.slice(0, 6)],
        rowFormat: "array",
        onComplete: (rows) => {
          trackRows = rows;
        },
      });
    }
  }

  const trackSnapshots: Array<{ t: number; tracks: TrackState[] }> = [];
  const tracksByTimestamp = new Map<number, TrackState[]>();
  for (let r = 0; r < trackRows.length; r++) {
    const row = trackRows[r]!;
    const tVal = Number(row[0]);
    const ex = Number(row[2]);
    const ey = Number(row[3]);
    const ez = Number(row[4]);
    const item: TrackState = {
      t: tVal,
      trackId: Number(row[1]),
      estEnu: [ex, ey, ez],
      estThree: [ex, ez, -ey],
      covR: Number(row[5]),
      confirmed: row[6] !== undefined ? Boolean(row[6]) : false,
      isFalseTrack: row[7] !== undefined ? Boolean(row[7]) : false,
      assignedEffector: row[8] !== undefined ? Number(row[8]) : -1,
    };
    let bucket = tracksByTimestamp.get(tVal);
    if (!bucket) {
      bucket = [];
      tracksByTimestamp.set(tVal, bucket);
    }
    bucket.push(item);
  }
  const sortedTrackTimes = Array.from(tracksByTimestamp.keys()).sort((a, b) => a - b);
  for (const tt of sortedTrackTimes) {
    trackSnapshots.push({ t: tt, tracks: tracksByTimestamp.get(tt)! });
  }

  const getTracksAtTime = (t: number): TrackState[] => {
    if (trackSnapshots.length === 0) return [];
    let lo = 0;
    let hi = trackSnapshots.length - 1;
    let best = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (trackSnapshots[mid]!.t <= t + 1e-6) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (best < 0) return [];
    const snap = trackSnapshots[best]!;
    // Keep track snapshot valid up to 1.2s after last radar update
    if (t - snap.t > 1.2) return [];
    return snap.tracks;
  };

  // Pre-allocate EntityFrameState pool for zero-GC sampling
  const entityStates = new Map<number, EntityFrameState>();
  const entityStateList: EntityFrameState[] = [];
  for (const tl of timelines) {
    const state: EntityFrameState = {
      entityId: tl.entityId,
      manifest: tl.manifest,
      visible: false,
      posEnu: new THREE.Vector3(),
      posThree: new THREE.Vector3(),
      quatEnu: new THREE.Quaternion(),
      quatThree: new THREE.Quaternion(),
      velEnu: new THREE.Vector3(),
      velThree: new THREE.Vector3(),
      alive: false,
      hp: 0,
      energy: 0,
      rwrState: 0,
      commsLinked: false,
      gnssJammed: false,
      activeMode: 0,
    };
    entityStates.set(tl.entityId, state);
    entityStateList.push(state);
  }

  const tmpQ0 = new THREE.Quaternion();
  const tmpQ1 = new THREE.Quaternion();
  const dtNominal = meta.dt > 0 ? meta.dt : 0.02;

  // Main-branch FOB runs score DAL through installation structures, not entity slots.
  const structureWeights = installation?.structures.map((s) => s.dal_weight) ?? [];
  const structureDestroyedEvents = events.filter(
    (e) => e.type === "STRUCTURE_DESTROYED" && typeof e.structure_id === "number",
  );

  const sampleAtTime = (
    tRaw: number,
    prevT?: number,
    dtStep?: number,
  ): FrameSample => {
    const t = Math.max(tMin, Math.min(tMax, tRaw));
    let activeRedCount = 0;
    let activeBlueCount = 0;
    let dalDestroyed = 0;

    for (let k = 0; k < timelines.length; k++) {
      const tl = timelines[k]!;
      const st = entityStateList[k]!;
      const n = tl.count;
      const tFirst = tl.t[0]!;
      const tLast = tl.t[n - 1]!;

      const isStatic = tl.manifest.platform_type === "STATIC_SITE";
      const inWindow =
        t >= tFirst - 1e-6 &&
        (t <= tLast + dtNominal + 1e-6 || isStatic);

      if (!inWindow) {
        st.visible = false;
        st.alive = false;
        continue;
      }

      st.visible = true;

      let idx0: number;
      let idx1: number;
      let alpha: number;

      if (n === 1 || t <= tFirst) {
        idx0 = 0;
        idx1 = 0;
        alpha = 0;
      } else if (t >= tLast) {
        idx0 = n - 1;
        idx1 = n - 1;
        alpha = 0;
      } else {
        idx0 = findSegmentIndex(tl.t, n, t, tl.lastIdx);
        tl.lastIdx = idx0;
        idx1 = idx0 + 1;
        const t0 = tl.t[idx0]!;
        const t1 = tl.t[idx1]!;
        const span = t1 - t0;
        if (span > dtNominal * 2.5 || span <= 1e-9) {
          alpha = 0;
        } else {
          alpha = Math.max(0, Math.min(1, (t - t0) / span));
        }
      }

      const p0 = idx0 * 3;
      const p1 = idx1 * 3;
      const px = tl.posEnu[p0]! + (tl.posEnu[p1]! - tl.posEnu[p0]!) * alpha;
      const py = tl.posEnu[p0 + 1]! + (tl.posEnu[p1 + 1]! - tl.posEnu[p0 + 1]!) * alpha;
      const pz = tl.posEnu[p0 + 2]! + (tl.posEnu[p1 + 2]! - tl.posEnu[p0 + 2]!) * alpha;
      st.posEnu.set(px, py, pz);
      enuPosToThree(px, py, pz, st.posThree);

      const vx = tl.velEnu[p0]! + (tl.velEnu[p1]! - tl.velEnu[p0]!) * alpha;
      const vy = tl.velEnu[p0 + 1]! + (tl.velEnu[p1 + 1]! - tl.velEnu[p0 + 1]!) * alpha;
      const vz = tl.velEnu[p0 + 2]! + (tl.velEnu[p1 + 2]! - tl.velEnu[p0 + 2]!) * alpha;
      st.velEnu.set(vx, vy, vz);
      enuPosToThree(vx, vy, vz, st.velThree);

      const q0i = idx0 * 4;
      const q1i = idx1 * 4;
      tmpQ0.set(
        tl.quatEnu[q0i]!,
        tl.quatEnu[q0i + 1]!,
        tl.quatEnu[q0i + 2]!,
        tl.quatEnu[q0i + 3]!,
      );
      if (alpha > 0 && idx1 !== idx0) {
        tmpQ1.set(
          tl.quatEnu[q1i]!,
          tl.quatEnu[q1i + 1]!,
          tl.quatEnu[q1i + 2]!,
          tl.quatEnu[q1i + 3]!,
        );
        st.quatEnu.slerpQuaternions(tmpQ0, tmpQ1, alpha);
      } else {
        st.quatEnu.copy(tmpQ0);
      }
      enuQuatToThree(
        st.quatEnu.x,
        st.quatEnu.y,
        st.quatEnu.z,
        st.quatEnu.w,
        true,
        st.quatThree,
      );

      st.alive = tl.alive[idx0]! === 1;
      st.hp = tl.hp[idx0]! + (tl.hp[idx1]! - tl.hp[idx0]!) * alpha;
      st.energy = tl.energy[idx0]! + (tl.energy[idx1]! - tl.energy[idx0]!) * alpha;
      st.rwrState = tl.rwrState[idx0]!;
      st.commsLinked = tl.commsLinked[idx0]! === 1;
      st.gnssJammed = tl.gnssJammed[idx0]! === 1;
      st.activeMode = tl.activeMode[idx0]!;

      if (st.alive) {
        if (st.manifest.team === "RED") activeRedCount++;
        else activeBlueCount++;
      } else if (
        structureWeights.length === 0 &&
        st.manifest.team === "BLUE" &&
        st.manifest.dal_weight > 0
      ) {
        // FOB bundles score DAL on installation structures; don't double count entity slots.
        dalDestroyed += st.manifest.dal_weight;
      }
    }

    for (const ev of structureDestroyedEvents) {
      if (ev.t > t) break;
      dalDestroyed += structureWeights[Number(ev.structure_id)] ?? 0;
    }

    // Collect recent events in (prevT, t] when advancing forward
    const recentEvents: SimEvent[] = [];
    if (prevT !== undefined && t >= prevT) {
      for (let i = 0; i < events.length; i++) {
        const ev = events[i]!;
        if (ev.t > prevT && ev.t <= t + 1e-6) {
          recentEvents.push(ev);
        } else if (ev.t > t + 1e-6) {
          break;
        }
      }
    }

    return {
      t,
      dt: dtStep ?? (prevT !== undefined ? Math.max(0, t - prevT) : 0),
      entities: entityStates,
      entityList: entityStateList,
      tracks: getTracksAtTime(t),
      recentEvents,
      activeRedCount,
      activeBlueCount,
      dalDestroyed,
    };
  };

  const getEntityTrajectoryThree = (entityId: number): Float32Array => {
    const tl = timelineById.get(entityId);
    if (!tl) return new Float32Array(0);
    const out = new Float32Array(tl.count * 3);
    for (let i = 0; i < tl.count; i++) {
      const p = i * 3;
      out[p] = tl.posEnu[p]!;
      out[p + 1] = tl.posEnu[p + 2]!;
      out[p + 2] = -tl.posEnu[p + 1]!;
    }
    return out;
  };

  return {
    runBaseUrl: cleanBase,
    runId,
    meta,
    heightmap,
    viewsheds,
    entitiesById,
    timestamps,
    tMin,
    tMax,
    events,
    keyEvents,
    aar,
    metrics,
    installation,
    sampleAtTime,
    getTracksAtTime,
    getEntityTrajectoryThree,
  };
}
