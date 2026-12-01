import type * as THREE from "three";
import type { Installation } from "./world/base";

export type StudioMode = "engineering" | "cinematic" | "split";
export type CameraMode = "overwatch" | "chase" | "orbit" | "base";

export interface TerrainMeta {
  nx: number;
  ny: number;
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  dx: number;
  dy: number;
  terrain_hash?: string;
}

export interface RawViewshedSite {
  site_slot: number;
  site_x: number;
  site_y: number;
  site_z: number;
  mast_height_m: number;
  nx: number;
  ny: number;
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  dx: number;
  dy: number;
  min_visible_alt_b64: string;
}

export interface ViewshedSite {
  siteSlot: number;
  siteX: number;
  siteY: number;
  siteZ: number;
  mastHeightM: number;
  nx: number;
  ny: number;
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  dx: number;
  dy: number;
  minVisibleAlt: Float32Array;
}

export interface EntityManifestEntry {
  entity_id: number;
  slot: number;
  name: string;
  team: "BLUE" | "RED";
  platform_type: string;
  role: string;
  unit_cost: number;
  dal_weight: number;
  owner_slot: number;
  glb_asset: string;
  nato_sidc: string;
  pos_xy_m?: [number, number];
}

export interface RunMeta {
  scenario_name: string;
  scenario_hash: string;
  master_seed: number;
  dt: number;
  t_max: number;
  ticks: number;
  scenario: Record<string, unknown>;
  unit_costs: Record<string, unknown>;
  terrain: TerrainMeta;
  viewsheds?: {
    sites?: RawViewshedSite[];
  };
  entities: EntityManifestEntry[];
  scientific_framing?: string;
  model_validity_envelope?: string[];
  /** M5 installation block (structure/wall/fence layout) when the run was exported with one. */
  installation?: unknown;
}

export interface EntityFrameState {
  entityId: number;
  manifest: EntityManifestEntry;
  visible: boolean;
  posEnu: THREE.Vector3;
  posThree: THREE.Vector3;
  quatEnu: THREE.Quaternion;
  quatThree: THREE.Quaternion;
  velEnu: THREE.Vector3;
  velThree: THREE.Vector3;
  alive: boolean;
  hp: number;
  energy: number;
  rwrState: number;
  commsLinked: boolean;
  gnssJammed: boolean;
  activeMode: number;
}

export interface TrackState {
  t: number;
  trackId: number;
  estEnu: [number, number, number];
  estThree: [number, number, number];
  covR: number;
  confirmed: boolean;
  isFalseTrack: boolean;
  assignedEffector: number;
}

export interface SimEvent {
  t: number;
  tick: number;
  type: string;
  slot?: number | null;
  other?: number | null;
  track_id?: number;
  cause?: string;
  burst_pos?: [number, number, number];
  cone_radius_m?: number;
  max_pk?: number;
  n_sub?: number;
  bearing_rad?: number;
  elevation_rad?: number;
  signal_strength?: number;
  d_cpa?: number;
  rel_speed?: number;
  range_m?: number;
  sensor?: string;
  sigma_m?: number;
  refined?: boolean;
  [key: string]: unknown;
}

export interface FrameSample {
  t: number;
  dt: number;
  entities: Map<number, EntityFrameState>;
  entityList: EntityFrameState[];
  tracks: TrackState[];
  recentEvents: SimEvent[];
  activeRedCount: number;
  activeBlueCount: number;
  dalDestroyed: number;
}

export const KEY_EVENT_TYPES = new Set<string>([
  "INTERCEPTOR_LAUNCH",
  "SHORAD_BURST",
  "DIRECT_IMPACT",
  "CFIT",
  "ENTITY_DESTROYED",
]);

export interface LoadedRun {
  runBaseUrl: string;
  runId: string;
  meta: RunMeta;
  heightmap: Float32Array;
  viewsheds: ViewshedSite[];
  entitiesById: Map<number, EntityManifestEntry>;
  timestamps: Float64Array;
  tMin: number;
  tMax: number;
  events: SimEvent[];
  keyEvents: SimEvent[];
  aar: Record<string, unknown> | null;
  metrics: Record<string, unknown> | null;
  /** Parsed installation layout for the main-branch FOB replays (null for v2 runs without one). */
  installation: Installation | null;
  sampleAtTime(t: number, prevT?: number, dtStep?: number): FrameSample;
  getTracksAtTime(t: number): TrackState[];
  getEntityTrajectoryThree(entityId: number): Float32Array;
}

export interface ModeRenderer {
  readonly id: "engineering" | "cinematic";
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  init(
    run: LoadedRun,
    sharedTerrainGeometry: THREE.BufferGeometry,
    renderer: THREE.WebGLRenderer,
  ): Promise<void> | void;
  update(sample: FrameSample): void;
  onResize(width: number, height: number): void;
  setVisible?(visible: boolean): void;
  setSelectedEntity?(entityId: number | null): void;
  setEntityScale?(scale: number): void;
  dispose(): void;
}

export interface PlaybackState {
  t: number;
  tMin: number;
  tMax: number;
  playing: boolean;
  speed: number;
}
