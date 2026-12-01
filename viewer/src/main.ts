import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  applyExportDisplayConfig,
  parseExportOptions,
} from "./export/videoExport";
import { loadRunBundle } from "./loaders/runLoader";
import {
  buildTerrainGeometry,
  sampleTerrainElevation,
} from "./loaders/terrainMesh";
import { CinematicMode } from "./modes/cinematic";
import { EngineeringMode } from "./modes/engineering";
import { PlaybackController } from "./timeline/playback";
import { DroneInspectorUI } from "./ui/inspector";
import type {
  CameraMode,
  FrameSample,
  LoadedRun,
  ModeRenderer,
  SimEvent,
  StudioMode,
} from "./types";

declare global {
  interface Window {
    __studioReady: boolean;
    __advanceFrame: (dt: number) => void;
    __setMode: (mode: StudioMode) => void;
    __setCameraMode: (mode: CameraMode) => void;
    __seekTo: (t: number) => void;
    __selectEntity: (entityId: number | null) => void;
    __setEntityScale: (scale: number) => void;
    __focusEntity: (entityId: number) => void;
    __getStudioState: () => {
      ready: boolean;
      runId: string;
      t: number;
      tMax: number;
      mode: StudioMode;
      cameraMode: CameraMode;
      playing: boolean;
      activeRed: number;
      activeBlue: number;
      dalDestroyed: number;
      selectedEntityId: number | null;
    };
    __getCameraState: () => {
      cinematic: number[];
      cinematicTarget: number[];
      engineering: number[];
      engineeringTarget: number[];
    };
  }
}

const DEFAULT_RUN =
  import.meta.env.VITE_DEFAULT_RUN ??
  "redteam_strategist/redteam_strategist_gen6_gen6";
const BASE_URL = import.meta.env.BASE_URL ?? "/";
const appUrl = (path: string): string =>
  `${BASE_URL}${path.replace(/^\/+/, "")}`;
const MODE_CYCLE: StudioMode[] = ["engineering", "cinematic", "split"];

const EVENT_MARKER_COLORS: Record<string, string> = {
  INTERCEPTOR_LAUNCH: "#38bdf8",
  SHORAD_BURST: "#f59e0b",
  DIRECT_IMPACT: "#ef4444",
  CFIT: "#a855f7",
  ENTITY_DESTROYED: "#f43f5e",
};

function parseQueryParams(): {
  run: string;
  mode: StudioMode;
  camera: CameraMode;
  initialT: number | undefined;
  entityId: number | null;
  scale: number;
  paused: boolean;
  hideHud: boolean;
} {
  const params = new URLSearchParams(window.location.search);
  const run = params.get("run") || DEFAULT_RUN;
  const rawMode = params.get("mode");
  const mode: StudioMode =
    rawMode === "engineering" || rawMode === "cinematic" || rawMode === "split"
      ? rawMode
      : "split";
  const rawCam = params.get("camera");
  const camera: CameraMode =
    rawCam === "overwatch" ||
    rawCam === "chase" ||
    rawCam === "orbit" ||
    rawCam === "base"
      ? rawCam
      : "overwatch";
  const tParam = params.get("t");
  const initialT = tParam !== null ? Number(tParam) : undefined;
  const entParam = params.get("entity");
  const parsedEnt = entParam !== null ? Number(entParam) : NaN;
  const entityId =
    Number.isInteger(parsedEnt) && parsedEnt >= 0 ? parsedEnt : null;
  const scaleParam = Number(params.get("scale"));
  const scale = Number.isFinite(scaleParam) && scaleParam > 0 ? scaleParam : 1.0;
  const paused = params.get("paused") === "1" || params.get("paused") === "true";
  const hideHud = params.get("hud") === "0";
  return { run, mode, camera, initialT, entityId, scale, paused, hideHud };
}

class StudioApp {
  private canvas = document.getElementById("viewport") as HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private engineering: ModeRenderer = new EngineeringMode();
  private cinematic: ModeRenderer = new CinematicMode();
  private controls: OrbitControls;

  private run!: LoadedRun;
  private playback!: PlaybackController;
  private lastSample!: FrameSample;

  private mode: StudioMode = "split";
  private cameraMode: CameraMode = "overwatch";
  private selectedEntityId: number | null = null;
  private exportMode = false;
  private lastWallMs = performance.now();
  private rafId = 0;
  private pointerDownXY: { x: number; y: number } | null = null;

  // DOM refs
  private loadingEl = document.getElementById("loading-overlay") as HTMLDivElement;
  private splitDivider = document.getElementById("split-divider") as HTMLDivElement;
  private labelLeft = document.getElementById("label-left") as HTMLDivElement;
  private labelRight = document.getElementById("label-right") as HTMLDivElement;
  private runSelect = document.getElementById("run-select") as HTMLSelectElement;
  private scrubber = document.getElementById("scrubber") as HTMLInputElement;
  private markersEl = document.getElementById("event-markers") as HTMLDivElement;
  private btnPlay = document.getElementById("btn-play") as HTMLButtonElement;
  private btnInspector = document.getElementById("btn-inspector") as HTMLButtonElement;
  private timeReadout = document.getElementById("time-readout") as HTMLSpanElement;
  private eventBanner = document.getElementById("event-banner") as HTMLSpanElement;
  private statRed = document.getElementById("stat-red") as HTMLSpanElement;
  private statBlue = document.getElementById("stat-blue") as HTMLSpanElement;
  private statDal = document.getElementById("stat-dal") as HTMLSpanElement;
  private inspector: DroneInspectorUI;

  private chaseOffset = new THREE.Vector3(-140, 85, 140);
  private overwatchPos = new THREE.Vector3(0, 2200, 2500);
  private overwatchTarget = new THREE.Vector3(0, 120, 0);
  private cinematicPos = new THREE.Vector3(0, 2200, 2500);
  private cinematicTarget = new THREE.Vector3(0, 120, 0);
  private baseOrbitTarget = new THREE.Vector3();
  private baseFocusTarget = new THREE.Vector3();
  private baseOrbitRadius = 950;
  private baseOrbitHeight = 380;
  private baseFocusEvents: SimEvent[] = [];

  constructor() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.controls = new OrbitControls(this.cinematic.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 12000;
    this.controls.minDistance = 40;

    const inspEl = document.getElementById("inspector-panel") as HTMLElement;
    this.inspector = new DroneInspectorUI(inspEl, {
      onSelect: (id) => this.selectEntity(id),
      onFollowChase: (id) => {
        this.selectEntity(id);
        this.setCameraMode("chase");
      },
      onOrbitFocus: (id) => {
        this.selectEntity(id);
        this.focusOrbitOnEntity(id);
      },
      onSeek: (t) => this.seekAndRender(t),
    });
  }

  async start(): Promise<void> {
    window.__studioReady = false;
    const qp = parseQueryParams();
    const exportOpts = parseExportOptions(window.location.search);
    this.exportMode = exportOpts.exportMode;
    applyExportDisplayConfig(this.renderer, this.controls, exportOpts);

    await this.populateRunSelector(qp.run);
    await this.loadRun(qp.run, qp.initialT, qp.paused || this.exportMode);
    if (qp.entityId !== null) {
      this.selectEntity(qp.entityId);
    }
    this.setEntityScale(qp.scale);
    this.setMode(qp.mode);
    this.setCameraMode(qp.camera);
    this.bindUi();
    this.exposeWindowHooks();
    this.handleResize();
    this.renderFrame();

    this.loadingEl.style.display = "none";
    window.__studioReady = true;

    this.lastWallMs = performance.now();
    if (!this.exportMode) {
      this.animate();
    }
  }

  private async populateRunSelector(selectedRun: string): Promise<void> {
    let runs: string[] = [selectedRun];
    try {
      const readRuns = async (
        url: string,
      ): Promise<{ runs?: string[] } | null> => {
        const res = await fetch(url);
        if (!res.ok) return null;
        try {
          return (await res.json()) as { runs?: string[] };
        } catch {
          return null;
        }
      };
      const data =
        (await readRuns(appUrl("api/runs"))) ??
        (await readRuns(appUrl("runs.json")));
      if (data && Array.isArray(data.runs) && data.runs.length > 0) {
        runs = data.runs;
        if (!runs.includes(selectedRun)) {
          runs.unshift(selectedRun);
        }
      }
    } catch {
      // Static preview fallback: keep selectedRun
    }

    this.runSelect.innerHTML = "";
    for (const r of runs) {
      const opt = document.createElement("option");
      opt.value = r;
      opt.textContent = r;
      if (r === selectedRun) opt.selected = true;
      this.runSelect.appendChild(opt);
    }
  }

  private async loadRun(
    runId: string,
    initialT?: number,
    paused = false,
  ): Promise<void> {
    this.loadingEl.style.display = "flex";
    this.loadingEl.textContent = `Loading ${runId}...`;

    const cleanId = runId.replace(/^\/+/, "").replace(/^runs\//, "");
    this.run = await loadRunBundle(appUrl(`runs/${cleanId}`));
    const terrainGeo = buildTerrainGeometry(this.run.heightmap, this.run.meta.terrain);

    await this.engineering.init(this.run, terrainGeo, this.renderer);
    await this.cinematic.init(this.run, terrainGeo, this.renderer);

    // Engineering C2 keeps the whole-DEM overwatch; cinematic frames the defended sites or
    // installation so aircraft and structures are readable in the right pane.
    const tMeta = this.run.meta.terrain;
    const terrCx = 0.5 * (tMeta.xmin + tMeta.xmax);
    const terrCz = -0.5 * (tMeta.ymin + tMeta.ymax);
    const terrSpan = Math.max(
      tMeta.xmax - tMeta.xmin,
      tMeta.ymax - tMeta.ymin,
    );
    const terrY =
      sampleTerrainElevation(this.run.heightmap, tMeta, terrCx, -terrCz) + 180;
    this.overwatchTarget.set(terrCx, terrY, terrCz);
    this.overwatchPos.set(
      terrCx - terrSpan * 0.15,
      terrY + terrSpan * 0.42,
      terrCz + terrSpan * 0.45,
    );

    let cx = terrCx;
    let cz = terrCz;
    let span = terrSpan;
    const installation = this.run.installation;
    if (installation && installation.structures.length > 0) {
      const xs = installation.structures.map((s) => s.cx);
      const ys = installation.structures.map((s) => s.cy);
      const x0 = Math.min(...xs);
      const x1 = Math.max(...xs);
      const y0 = Math.min(...ys);
      const y1 = Math.max(...ys);
      cx = 0.5 * (x0 + x1);
      cz = -0.5 * (y0 + y1);
      span = Math.max(x1 - x0, y1 - y0, 1200);
    } else {
      // Frame the defended sites, not the 8 km DEM or the far Red launch points, so the
      // cinematic pane opens on readable aircraft and C2 nodes rather than empty terrain.
      const sites = this.run.meta.entities.filter(
        (e) => e.platform_type === "STATIC_SITE" && e.pos_xy_m,
      );
      if (sites.length >= 1) {
        const xs = sites.map((e) => e.pos_xy_m![0]);
        const ys = sites.map((e) => e.pos_xy_m![1]);
        const x0 = Math.min(...xs);
        const x1 = Math.max(...xs);
        const y0 = Math.min(...ys);
        const y1 = Math.max(...ys);
        cx = 0.5 * (x0 + x1);
        cz = -0.5 * (y0 + y1);
        span = Math.max(Math.max(x1 - x0, y1 - y0) * 1.8, 1400);
      }
    }
    const targetY =
      sampleTerrainElevation(this.run.heightmap, tMeta, cx, -cz) +
      (installation ? 90 : 120);
    this.cinematicTarget.set(cx, targetY, cz);
    this.cinematicPos.set(
      cx - span * 0.15,
      targetY + span * (installation ? 0.42 : 0.5),
      cz + span * 0.45,
    );

    const baseButton = document.getElementById(
      "cam-base",
    ) as HTMLButtonElement | null;
    if (installation) {
      this.baseOrbitTarget.set(
        cx,
        sampleTerrainElevation(this.run.heightmap, tMeta, cx, -cz) + 30,
        cz,
      );
      // Match the proven overwatch framing: wide enough for the full runway/cantonment,
      // high enough that the valley walls never cross the base.
      this.baseOrbitRadius = Math.max(1150, span * 0.47);
      this.baseOrbitHeight = Math.max(950, span * 0.42);
      this.baseFocusEvents = this.run.events.filter(
        (e) =>
          (e.type === "STRUCTURE_HIT" ||
            e.type === "STRUCTURE_DESTROYED" ||
            e.type === "SECONDARY_DETONATION" ||
            e.type === "FIRE_START") &&
          Number.isInteger(e.structure_id),
      );
      if (baseButton) baseButton.hidden = false;
    } else if (baseButton) {
      baseButton.hidden = true;
    }

    this.playback = new PlaybackController(
      this.run.tMin,
      this.run.tMax,
      this.run.keyEvents,
      {
        initialT: initialT ?? this.run.tMin,
        playing: !paused,
        speed: 1,
      },
    );

    this.scrubber.min = String(this.run.tMin);
    this.scrubber.max = String(this.run.tMax);
    this.scrubber.step = String(this.run.meta.dt > 0 ? this.run.meta.dt : 0.02);
    this.renderEventMarkers();
    this.inspector.setRun(this.run);

    this.lastSample = this.run.sampleAtTime(this.playback.t, this.playback.t, 0);
    this.applyCameraAndModes(this.lastSample);
    this.updateHud(this.lastSample);
  }

  private renderEventMarkers(): void {
    this.markersEl.innerHTML = "";
    const span = Math.max(1e-6, this.run.tMax - this.run.tMin);
    for (const ev of this.run.keyEvents) {
      const pct = ((ev.t - this.run.tMin) / span) * 100;
      const dot = document.createElement("div");
      dot.className = "ev-dot";
      dot.style.left = `${pct.toFixed(2)}%`;
      dot.style.background = EVENT_MARKER_COLORS[ev.type] ?? "#e2e8f0";
      dot.title = `${ev.type} @ ${ev.t.toFixed(2)}s`;
      this.markersEl.appendChild(dot);
    }
  }

  private bindUi(): void {
    window.addEventListener("resize", () => this.handleResize());

    window.addEventListener("keydown", (ev) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA")
      ) {
        return;
      }
      if (ev.key === "v" || ev.key === "V") {
        const nextIdx = (MODE_CYCLE.indexOf(this.mode) + 1) % MODE_CYCLE.length;
        this.setMode(MODE_CYCLE[nextIdx]!);
      } else if (ev.code === "Space") {
        ev.preventDefault();
        this.playback.togglePlay();
        this.updatePlayButton();
      } else if (ev.key === "[") {
        const prev = this.playback.jumpPrevKeyEvent();
        if (prev) this.seekAndRender(prev.t);
      } else if (ev.key === "]") {
        const next = this.playback.jumpNextKeyEvent();
        if (next) this.seekAndRender(next.t);
      } else if (ev.key === "ArrowLeft") {
        this.seekAndRender(this.playback.t - 0.5);
      } else if (ev.key === "ArrowRight") {
        this.seekAndRender(this.playback.t + 0.5);
      } else if (ev.key === "i" || ev.key === "I") {
        const open = this.inspector.toggleOpen();
        this.btnInspector.classList.toggle("active", open);
      } else if (ev.key === "f" || ev.key === "F") {
        if (this.selectedEntityId !== null) {
          this.setCameraMode("chase");
        }
      } else if (ev.key === "Escape") {
        this.selectEntity(null);
      } else if (ev.key === "Tab") {
        ev.preventDefault();
        this.cycleSelectedEntity();
      }
    });

    this.btnInspector.addEventListener("click", () => {
      const open = this.inspector.toggleOpen();
      this.btnInspector.classList.toggle("active", open);
    });

    document.getElementById("btn-inspector-close")?.addEventListener("click", () => {
      this.btnInspector.classList.remove("active");
    });

    this.canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button === 0) {
        this.pointerDownXY = { x: ev.clientX, y: ev.clientY };
      }
    });

    this.canvas.addEventListener("pointerup", (ev) => {
      if (ev.button !== 0 || !this.pointerDownXY) return;
      const dist = Math.hypot(
        ev.clientX - this.pointerDownXY.x,
        ev.clientY - this.pointerDownXY.y,
      );
      this.pointerDownXY = null;
      if (dist < 5) {
        this.pickEntityAtPointer(ev.clientX, ev.clientY);
      }
    });

    this.runSelect.addEventListener("change", () => {
      const nextRun = this.runSelect.value;
      const url = new URL(window.location.href);
      url.searchParams.set("run", nextRun);
      url.searchParams.set("mode", this.mode);
      window.location.href = url.toString();
    });

    this.btnPlay.addEventListener("click", () => {
      this.playback.togglePlay();
      this.updatePlayButton();
    });

    document.getElementById("btn-prev-ev")?.addEventListener("click", () => {
      const ev = this.playback.jumpPrevKeyEvent();
      if (ev) this.seekAndRender(ev.t);
    });

    document.getElementById("btn-next-ev")?.addEventListener("click", () => {
      const ev = this.playback.jumpNextKeyEvent();
      if (ev) this.seekAndRender(ev.t);
    });

    this.scrubber.addEventListener("input", () => {
      this.playback.setPlaying(false);
      this.updatePlayButton();
      this.seekAndRender(Number(this.scrubber.value));
    });

    document.querySelectorAll<HTMLButtonElement>("#mode-buttons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.dataset.mode as StudioMode | undefined;
        if (m) this.setMode(m);
      });
    });

    document.querySelectorAll<HTMLButtonElement>("#camera-buttons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const c = btn.dataset.cam as CameraMode | undefined;
        if (c) this.setCameraMode(c);
      });
    });

    document.querySelectorAll<HTMLButtonElement>("#scale-buttons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = Number(btn.dataset.scale);
        if (Number.isFinite(sc) && sc > 0) this.setEntityScale(sc);
      });
    });

    document.querySelectorAll<HTMLButtonElement>("#speed-buttons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const spd = Number(btn.dataset.speed);
        if (Number.isFinite(spd)) {
          this.playback.setSpeed(spd);
          document
            .querySelectorAll("#speed-buttons button")
            .forEach((b) => b.classList.toggle("active", b === btn));
        }
      });
    });
  }

  private exposeWindowHooks(): void {
    window.__setMode = (mode: StudioMode) => this.setMode(mode);
    window.__setCameraMode = (mode: CameraMode) => this.setCameraMode(mode);
    window.__seekTo = (t: number) => this.seekAndRender(t);
    window.__selectEntity = (entityId: number | null) => this.selectEntity(entityId);
    window.__setEntityScale = (scale: number) => this.setEntityScale(scale);
    window.__focusEntity = (entityId: number) =>
      this.focusOrbitOnEntity(entityId);
    window.__advanceFrame = (dt: number) => {
      this.playback.setPlaying(false);
      this.updatePlayButton();
      const { prevT, nextT, simDt } = this.playback.advanceDeterministic(dt);
      const sample = this.run.sampleAtTime(nextT, prevT, simDt);
      this.lastSample = sample;
      this.applyCameraAndModes(sample);
      if (this.mode === "engineering" || this.mode === "split") {
        this.engineering.update(sample);
      }
      if (this.mode === "cinematic" || this.mode === "split") {
        this.cinematic.update(sample);
      }
      this.renderFrame();
      this.updateHud(sample);
    };
    window.__getStudioState = () => ({
      ready: Boolean(window.__studioReady),
      runId: this.run?.runId ?? "",
      t: this.playback?.t ?? 0,
      tMax: this.playback?.tMax ?? 0,
      mode: this.mode,
      cameraMode: this.cameraMode,
      playing: this.playback?.playing ?? false,
      activeRed: this.lastSample?.activeRedCount ?? 0,
      activeBlue: this.lastSample?.activeBlueCount ?? 0,
      dalDestroyed: this.lastSample?.dalDestroyed ?? 0,
      selectedEntityId: this.selectedEntityId,
    });
    window.__getCameraState = () => ({
      cinematic: this.cinematic.camera.position.toArray(),
      cinematicTarget: this.cinematicTarget.toArray(),
      engineering: this.engineering.camera.position.toArray(),
      engineeringTarget: this.overwatchTarget.toArray(),
    });
  }

  selectEntity(entityId: number | null): void {
    this.selectedEntityId = entityId;
    this.inspector.setSelectedEntity(entityId);
    this.engineering.setSelectedEntity?.(entityId);
    this.cinematic.setSelectedEntity?.(entityId);

    if (this.lastSample) {
      this.applyCameraAndModes(this.lastSample);
      this.renderFrame();
      this.updateHud(this.lastSample);
    }
  }

  private cycleSelectedEntity(): void {
    if (!this.lastSample) return;
    const candidates = this.lastSample.entityList.filter(
      (e) => e.manifest.platform_type !== "STATIC_SITE" && e.visible,
    );
    const pool =
      candidates.length > 0
        ? candidates
        : this.lastSample.entityList.filter(
            (e) => e.manifest.platform_type !== "STATIC_SITE",
          );
    if (pool.length === 0) return;
    const idx = pool.findIndex((e) => e.entityId === this.selectedEntityId);
    const next = pool[(idx + 1) % pool.length]!;
    this.selectEntity(next.entityId);
  }

  private focusOrbitOnEntity(entityId: number): void {
    if (!this.lastSample) return;
    const st = this.lastSample.entities.get(entityId);
    if (!st) return;
    const targetPos = st.visible
      ? st.posThree.clone()
      : new THREE.Vector3(
          st.manifest.pos_xy_m?.[0] ?? 0,
          120,
          -(st.manifest.pos_xy_m?.[1] ?? 0),
        );
    const camPos = targetPos.clone().add(new THREE.Vector3(-220, 140, 220));
    const groundY = sampleTerrainElevation(
      this.run.heightmap,
      this.run.meta.terrain,
      camPos.x,
      -camPos.z,
    );
    if (camPos.y < groundY + 15) camPos.y = groundY + 15;
    this.cinematic.camera.position.copy(camPos);
    this.engineering.camera.position.copy(camPos);
    this.controls.target.copy(targetPos);
    this.setCameraMode("orbit");
  }

  private pickEntityAtPointer(clientX: number, clientY: number): void {
    if (!this.lastSample) return;
    const w = window.innerWidth;
    const h = window.innerHeight;
    let cam: THREE.PerspectiveCamera;
    let vx = 0;
    let vw = w;

    if (this.mode === "split") {
      const halfW = Math.floor(w / 2);
      if (clientX < halfW) {
        cam = this.engineering.camera;
        vx = 0;
        vw = halfW;
      } else {
        cam = this.cinematic.camera;
        vx = halfW;
        vw = w - halfW;
      }
    } else if (this.mode === "engineering") {
      cam = this.engineering.camera;
    } else {
      cam = this.cinematic.camera;
    }

    cam.updateMatrixWorld();
    const proj = new THREE.Vector3();
    let bestId: number | null = null;
    let bestDist = 30;

    for (const st of this.lastSample.entityList) {
      if (!st.visible) continue;
      proj.copy(st.posThree).project(cam);
      if (proj.z < -1 || proj.z > 1) continue;
      const sx = vx + (proj.x * 0.5 + 0.5) * vw;
      const sy = (-proj.y * 0.5 + 0.5) * h;
      const d = Math.hypot(sx - clientX, sy - clientY);
      if (d < bestDist) {
        bestDist = d;
        bestId = st.entityId;
      }
    }

    if (bestId !== null) {
      this.selectEntity(bestId);
    }
  }

  setEntityScale(scale: number): void {
    const clamped = Math.max(0.05, Math.min(3.0, Number(scale) || 1.0));
    this.cinematic.setEntityScale?.(clamped);
    document
      .querySelectorAll<HTMLButtonElement>("#scale-buttons button")
      .forEach((btn) => {
        const bVal = Number(btn.dataset.scale);
        btn.classList.toggle("active", Math.abs(bVal - clamped) < 0.02);
      });
    if (this.lastSample) {
      this.renderFrame();
    }
  }

  setMode(mode: StudioMode): void {
    this.mode = mode;
    const isSplit = mode === "split";
    this.splitDivider.style.display = isSplit ? "block" : "none";
    this.labelLeft.style.display = isSplit ? "block" : "none";
    this.labelRight.style.display = isSplit ? "block" : "none";

    document
      .querySelectorAll<HTMLButtonElement>("#mode-buttons button")
      .forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));

    this.engineering.setVisible?.(mode === "engineering" || mode === "split");
    this.cinematic.setVisible?.(mode === "cinematic" || mode === "split");

    // Attach OrbitControls to the primary visible camera
    this.controls.object =
      mode === "engineering" ? this.engineering.camera : this.cinematic.camera;
    this.controls.update();

    this.handleResize();
    if (this.lastSample) {
      this.renderFrame();
    }
  }

  setCameraMode(cameraMode: CameraMode): void {
    this.cameraMode = cameraMode;
    document
      .querySelectorAll<HTMLButtonElement>("#camera-buttons button")
      .forEach((btn) => btn.classList.toggle("active", btn.dataset.cam === cameraMode));

    if (cameraMode === "overwatch") {
      this.cinematic.camera.position.copy(this.cinematicPos);
      this.cinematic.camera.lookAt(this.cinematicTarget);
      this.engineering.camera.position.copy(this.overwatchPos);
      this.engineering.camera.lookAt(this.overwatchTarget);
      this.controls.target.copy(this.cinematicTarget);
      this.controls.enabled = true;
      this.controls.update();
    } else if (cameraMode === "orbit") {
      this.controls.enabled = true;
      this.controls.update();
    } else if (cameraMode === "base") {
      this.controls.enabled = false;
      const cam = this.baseCameraAt(this.lastSample?.t ?? 0);
      this.cinematic.camera.position.copy(cam.pos);
      this.cinematic.camera.lookAt(cam.target);
      this.engineering.camera.position.copy(cam.pos);
      this.engineering.camera.lookAt(cam.target);
    } else {
      // Chase mode
      this.controls.enabled = false;
    }

    if (this.lastSample) {
      this.applyCameraAndModes(this.lastSample);
      this.renderFrame();
    }
  }

  private seekAndRender(t: number): void {
    const { prevT, nextT } = this.playback.seek(t);
    const sample = this.run.sampleAtTime(nextT, prevT, 0);
    this.lastSample = sample;
    this.applyCameraAndModes(sample);
    this.renderFrame();
    this.updateHud(sample);
  }

  private updatePlayButton(): void {
    this.btnPlay.textContent = this.playback.playing ? "Pause" : "Play";
  }

  private applyCameraAndModes(sample: FrameSample): void {
    if (this.cameraMode === "chase") {
      const selected =
        this.selectedEntityId !== null
          ? sample.entities.get(this.selectedEntityId)
          : undefined;
      // Chase selected entity if visible, otherwise auto-pick active interceptor or Red drone
      const target =
        selected && selected.visible
          ? selected
          : sample.entityList.find(
              (e) =>
                e.visible &&
                e.alive &&
                e.manifest.platform_type === "AIR_INTERCEPTOR",
            ) ??
            sample.entityList.find(
              (e) =>
                e.visible &&
                e.alive &&
                e.manifest.team === "RED" &&
                e.manifest.platform_type !== "STATIC_SITE",
            );

      if (target) {
        const desiredPos = new THREE.Vector3();
        const hSpeed = Math.hypot(target.velThree.x, target.velThree.z);
        if (hSpeed > 2.0 && target.manifest.platform_type !== "STATIC_SITE") {
          const backX = -target.velThree.x / hSpeed;
          const backZ = -target.velThree.z / hSpeed;
          desiredPos.set(
            target.posThree.x + backX * 95 + backZ * 22,
            target.posThree.y + 38,
            target.posThree.z + backZ * 95 - backX * 22,
          );
        } else {
          desiredPos.copy(target.posThree).add(this.chaseOffset);
        }
        const groundY = sampleTerrainElevation(
          this.run.heightmap,
          this.run.meta.terrain,
          desiredPos.x,
          -desiredPos.z,
        );
        if (desiredPos.y < groundY + 15) {
          desiredPos.y = groundY + 15;
        }
        this.cinematic.camera.position.copy(desiredPos);
        this.cinematic.camera.lookAt(target.posThree);
        if (this.mode === "split") {
          // In split-screen chase mode, keep the Engineering C2 pane in tactical overwatch
          // while the Cinematic pane follows the chased drone up close.
          this.engineering.camera.position.copy(this.overwatchPos);
          this.engineering.camera.lookAt(this.overwatchTarget);
        } else {
          this.engineering.camera.position.copy(desiredPos);
          this.engineering.camera.lookAt(target.posThree);
        }
      }
    } else if (this.cameraMode === "base" && this.run.installation) {
      const cam = this.baseCameraAt(sample.t);
      this.cinematic.camera.position.copy(cam.pos);
      this.cinematic.camera.lookAt(cam.target);
      this.engineering.camera.position.copy(cam.pos);
      this.engineering.camera.lookAt(cam.target);
    } else {
      if (this.cameraMode === "overwatch") {
        this.cinematic.camera.position.copy(this.cinematicPos);
        this.cinematic.camera.lookAt(this.cinematicTarget);
        this.engineering.camera.position.copy(this.overwatchPos);
        this.engineering.camera.lookAt(this.overwatchTarget);
      }
      if (this.cameraMode === "orbit") {
        this.controls.update();
      }
      // Keep split-screen cameras synchronized when orbiting
      if (this.mode === "split" && this.cameraMode === "orbit") {
        const master = this.controls.object;
        const slave =
          master === this.cinematic.camera
            ? this.engineering.camera
            : this.cinematic.camera;
        slave.position.copy(master.position);
        slave.quaternion.copy(master.quaternion);
      }
    }

    if (this.mode === "engineering" || this.mode === "split") {
      this.engineering.update(sample);
    }
    if (this.mode === "cinematic" || this.mode === "split") {
      this.cinematic.update(sample);
    }
  }

  /** Base orbit, cut in to the latest structure hit/fire for the past 14 s (main-branch director). */
  private baseCameraAt(t: number): {
    pos: THREE.Vector3;
    target: THREE.Vector3;
  } {
    let target = this.baseOrbitTarget;
    let radius = this.baseOrbitRadius;
    let height = this.baseOrbitHeight;

    for (let i = this.baseFocusEvents.length - 1; i >= 0; i--) {
      const ev = this.baseFocusEvents[i]!;
      if (ev.t > t + 1e-6) continue;
      if (t - ev.t > 14) break;
      const st = this.run.installation?.structures[Number(ev.structure_id)];
      if (!st) continue;
      const gy = sampleTerrainElevation(
        this.run.heightmap,
        this.run.meta.terrain,
        st.cx,
        st.cy,
      );
      this.baseFocusTarget.set(st.cx, gy + st.H * 0.55, -st.cy);
      target = this.baseFocusTarget;
      radius = Math.min(540, 170 + Math.max(st.L, st.W) * 1.4);
      height = 70 + st.H * 1.5;
      break;
    }

    const a = t * 0.045 + 3.6;
    const pos = new THREE.Vector3(
      target.x + Math.cos(a) * radius,
      target.y + height,
      target.z + Math.sin(a) * radius,
    );
    return { pos, target };
  }

  private handleResize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h, false);

    if (this.mode === "split") {
      const halfW = Math.max(1, Math.floor(w / 2));
      this.engineering.onResize(halfW, h);
      this.cinematic.onResize(w - halfW, h);
    } else if (this.mode === "engineering") {
      this.engineering.onResize(w, h);
    } else {
      this.cinematic.onResize(w, h);
    }

    if (this.lastSample) {
      this.renderFrame();
    }
  }

  private renderFrame(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;

    if (this.mode === "split") {
      const halfW = Math.floor(w / 2);
      this.renderer.setScissorTest(true);

      this.renderer.setViewport(0, 0, halfW, h);
      this.renderer.setScissor(0, 0, halfW, h);
      this.renderer.render(this.engineering.scene, this.engineering.camera);

      this.renderer.setViewport(halfW, 0, w - halfW, h);
      this.renderer.setScissor(halfW, 0, w - halfW, h);
      this.renderer.render(this.cinematic.scene, this.cinematic.camera);

      this.renderer.setScissorTest(false);
    } else if (this.mode === "engineering") {
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, w, h);
      this.renderer.render(this.engineering.scene, this.engineering.camera);
    } else {
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, w, h);
      this.renderer.render(this.cinematic.scene, this.cinematic.camera);
    }
  }

  private updateHud(sample: FrameSample): void {
    this.scrubber.value = sample.t.toFixed(2);
    this.timeReadout.textContent = `${sample.t.toFixed(2)}s / ${this.run.tMax.toFixed(2)}s`;
    this.statRed.textContent = String(sample.activeRedCount);
    this.statBlue.textContent = String(sample.activeBlueCount);
    this.statDal.textContent = `${(sample.dalDestroyed * 100).toFixed(1)}%`;
    this.updatePlayButton();

    if (sample.recentEvents.length > 0) {
      const key =
        [...sample.recentEvents]
          .reverse()
          .find((e) =>
            ["DIRECT_IMPACT", "SHORAD_BURST", "ENTITY_DESTROYED", "INTERCEPTOR_LAUNCH", "CFIT"].includes(
              e.type,
            ),
          ) ?? sample.recentEvents[sample.recentEvents.length - 1]!;
      this.eventBanner.textContent = `${key.t.toFixed(2)}s ${key.type}${key.slot !== undefined && key.slot !== null ? ` [slot ${key.slot}]` : ""}`;
    }

    this.inspector.update(sample);
  }

  private animate = (): void => {
    this.rafId = requestAnimationFrame(this.animate);
    const now = performance.now();
    const wallDt = Math.max(0, (now - this.lastWallMs) / 1000);
    this.lastWallMs = now;

    if (this.playback.playing) {
      const { prevT, nextT, simDt } = this.playback.stepInteractive(wallDt);
      const sample = this.run.sampleAtTime(nextT, prevT, simDt);
      this.lastSample = sample;
      this.applyCameraAndModes(sample);
      this.updateHud(sample);
    } else if (this.cameraMode === "orbit" || this.cameraMode === "overwatch") {
      // Base and chase cameras are driven by the director each frame; OrbitControls.update()
      // ignores `enabled` and would snap them back to its stale internal spherical state.
      this.controls.update();
      if (this.mode === "split" && this.cameraMode === "orbit") {
        const master = this.controls.object;
        const slave =
          master === this.cinematic.camera
            ? this.engineering.camera
            : this.cinematic.camera;
        slave.position.copy(master.position);
        slave.quaternion.copy(master.quaternion);
      }
    }

    this.renderFrame();
  };

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.controls.dispose();
    this.engineering.dispose();
    this.cinematic.dispose();
    this.renderer.dispose();
  }
}

const app = new StudioApp();
app.start().catch((err) => {
  const overlay = document.getElementById("loading-overlay");
  if (overlay) {
    overlay.style.display = "flex";
    overlay.style.color = "#f43f5e";
    overlay.textContent = `Studio failed to load: ${err instanceof Error ? err.message : String(err)}`;
  }
  console.error(err);
});
