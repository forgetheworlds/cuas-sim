import * as THREE from "three";
import ms from "milsymbol";
import { enuPosToThree } from "../loaders/coords";
import { sampleTerrainElevation } from "../loaders/terrainMesh";
import type {
  EntityFrameState,
  FrameSample,
  LoadedRun,
  ModeRenderer,
  ViewshedSite,
} from "../types";
import {
  computeTerrainElevationRange,
  createEngineeringTerrainMaterial,
} from "../vfx/terrainShader";
import { SelectionHighlight } from "../vfx/selectionHighlight";

interface EntityVisual {
  entityId: number;
  isStatic: boolean;
  sprite: THREE.Sprite;
  spriteMat: THREE.SpriteMaterial;
  labelSprite: THREE.Sprite;
  labelMat: THREE.SpriteMaterial;
  labelTex: THREE.Texture | null;
  lastLabelKey: string;
  chevron: THREE.Mesh;
  chevronMat: THREE.MeshBasicMaterial;
  velLine: THREE.Line;
  velPositions: Float32Array;
  rwrRing: THREE.LineLoop;
  rwrMat: THREE.LineBasicMaterial;
  trailLine: THREE.Line;
  trailPositions: Float32Array;
  trailCount: number;
  lastTrailT: number;
  lastSymbolKey: string;
}

interface TrackVisual {
  group: THREE.Group;
  ellipsoid: THREE.Mesh;
  ellipsoidMat: THREE.MeshBasicMaterial;
  ring: THREE.LineLoop;
  ringMat: THREE.LineBasicMaterial;
  assignLine: THREE.Line;
  assignPositions: Float32Array;
  assignMat: THREE.LineBasicMaterial;
}

interface EsmRayEntry {
  createdAt: number;
  origin: THREE.Vector3;
  end: THREE.Vector3;
  strength: number;
}

interface IsrBeamEntry {
  key: string;
  isrId: number;
  targetId: number;
  createdAt: number;
}

interface CommsLinkSlot {
  solidLine: THREE.Line;
  solidPositions: Float32Array;
  solidMat: THREE.LineBasicMaterial;
  dashedLine: THREE.Line;
  dashedPositions: Float32Array;
  dashedMat: THREE.LineDashedMaterial;
}

const MAX_TRAIL_POINTS = 120;
const ESM_RAY_TTL_S = 1.0;
const ISR_BEAM_TTL_S = 2.4;
const SWARM_ORDER_TTL_S = 2.5;

export function normalizeSidc(sidc: string): string {
  const probe = new ms.Symbol(sidc, { size: 42 });
  if (probe.isValid()) return sidc;
  if (sidc.length === 20) {
    const parent = `${sidc.slice(0, 14)}00${sidc.slice(16)}`;
    if (new ms.Symbol(parent, { size: 42 }).isValid()) return parent;
  }
  return sidc;
}

function createFallbackTexture(rgba: [number, number, number, number]): THREE.DataTexture {
  const data = new Uint8Array([rgba[0], rgba[1], rgba[2], rgba[3]]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

function createCircleLoopGeometry(radius: number, segments = 32): THREE.BufferGeometry {
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, 0, Math.sin(a) * radius));
  }
  return new THREE.BufferGeometry().setFromPoints(pts);
}

/**
 * Engineering / C2 Mode Renderer:
 * - Elevation/slope shaded tactical terrain with 25m/100m contours & 500m grid
 * - NATO MIL-STD-2525 / APP-6 `milsymbol` billboards + callsign/altitude/speed tags + +Z chevrons
 * - Viewshed radar/SHORAD coverage & ridge-masking terrain overlay + 3D sensor domes
 * - EKF uncertainty ellipsoids (`covR`), false-track coding, & assigned-effector lines
 * - Timed ESM bearing rays, Blue/Red comms links (solid vs dashed-red jammed), & pulsing RWR rings
 */
export class EngineeringMode implements ModeRenderer {
  readonly id = "engineering" as const;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(50, 1, 5, 35000);

  private run?: LoadedRun;
  private entityVisuals = new Map<number, EntityVisual>();
  private symbolTextureCache = new Map<string, THREE.Texture>();
  private trackPool: TrackVisual[] = [];
  private trackGroup = new THREE.Group();
  private commsPool: CommsLinkSlot[] = [];
  private commsGroup = new THREE.Group();
  private esmRays: EsmRayEntry[] = [];
  private esmLinePool: Array<{
    line: THREE.Line;
    positions: Float32Array;
    mat: THREE.LineBasicMaterial;
  }> = [];
  private esmGroup = new THREE.Group();
  private isrBeams: IsrBeamEntry[] = [];
  private isrLinePool: Array<{
    line: THREE.Line;
    positions: Float32Array;
    mat: THREE.LineBasicMaterial;
  }> = [];
  private isrGroup = new THREE.Group();
  private swarmOrders = new Map<number, { x: number; y: number; createdAt: number }>();
  private cmdLinePool: Array<{
    line: THREE.Line;
    positions: Float32Array;
    mat: THREE.LineBasicMaterial;
  }> = [];
  private viewshedGroup = new THREE.Group();

  private sharedEllipsoidGeo?: THREE.SphereGeometry;
  private sharedRingGeo?: THREE.BufferGeometry;
  private sharedChevronGeo?: THREE.ConeGeometry;
  private disposables: Array<{ dispose(): void }> = [];
  private lastT: number | null = null;
  private selectedEntityId: number | null = null;
  private selectionHighlight?: SelectionHighlight;

  init(
    run: LoadedRun,
    sharedTerrainGeometry: THREE.BufferGeometry,
    _renderer: THREE.WebGLRenderer,
  ): void {
    this.dispose();
    this.run = run;
    this.lastT = null;

    this.scene.background = new THREE.Color(0x090f17);

    // Terrain with elevation/slope + contours + grid shader
    const { minElev, maxElev } = computeTerrainElevationRange(sharedTerrainGeometry);
    const terrainMat = createEngineeringTerrainMaterial(minElev, maxElev);
    const terrainMesh = new THREE.Mesh(sharedTerrainGeometry, terrainMat);
    terrainMesh.receiveShadow = true;
    this.scene.add(terrainMesh);
    this.disposables.push(terrainMat);

    // Subtle dark mountain lighting contrast
    const amb = new THREE.AmbientLight(0x9cb8d8, 0.55);
    const dir = new THREE.DirectionalLight(0xe6f0ff, 1.35);
    dir.position.set(1800, 3200, 1400);
    this.scene.add(amb, dir);

    // Viewshed coverage & blind-zone terrain overlay + 3D sensor domes
    this.buildViewshedOverlays(run, sharedTerrainGeometry);
    this.scene.add(this.viewshedGroup);

    // Shared geometries for tactical markers
    this.sharedChevronGeo = new THREE.ConeGeometry(10, 30, 4);
    this.sharedChevronGeo.rotateX(Math.PI / 2); // nose along +Z_local
    this.sharedEllipsoidGeo = new THREE.SphereGeometry(1, 16, 12);
    this.sharedRingGeo = createCircleLoopGeometry(1, 32);
    this.disposables.push(
      this.sharedChevronGeo,
      this.sharedEllipsoidGeo,
      this.sharedRingGeo,
    );

    // Per-entity MIL-STD-2525 billboards, labels, heading chevrons, velocity vectors, trails, RWR rings
    for (const ent of run.meta.entities) {
      const isStatic = ent.platform_type === "STATIC_SITE";
      const symbolKey = `${ent.nato_sidc}|1|0`;
      const symTex = this.getOrCreateSymbolTexture(ent.nato_sidc, true, false);
      const spriteMat = new THREE.SpriteMaterial({
        map: symTex,
        transparent: true,
        depthTest: false,
        sizeAttenuation: true,
      });
      const sprite = new THREE.Sprite(spriteMat);
      sprite.scale.set(isStatic ? 85 : 68, isStatic ? 85 : 68, 1);
      sprite.renderOrder = 20;
      sprite.visible = false;

      const labelMat = new THREE.SpriteMaterial({
        transparent: true,
        depthTest: false,
        sizeAttenuation: true,
      });
      const labelSprite = new THREE.Sprite(labelMat);
      labelSprite.scale.set(150, 38, 1);
      labelSprite.renderOrder = 21;
      labelSprite.visible = false;

      const baseColor = ent.team === "BLUE" ? 0x38bdf8 : 0xf43f5e;
      const chevronMat = new THREE.MeshBasicMaterial({ color: baseColor });
      const chevron = new THREE.Mesh(this.sharedChevronGeo, chevronMat);
      chevron.visible = false;

      const velPositions = new Float32Array(6);
      const velGeo = new THREE.BufferGeometry();
      velGeo.setAttribute("position", new THREE.BufferAttribute(velPositions, 3));
      const velMat = new THREE.LineBasicMaterial({
        color: ent.team === "BLUE" ? 0x7dd3fc : 0xfb7185,
        transparent: true,
        opacity: 0.85,
      });
      const velLine = new THREE.Line(velGeo, velMat);
      velLine.frustumCulled = false;
      velLine.visible = false;

      const rwrMat = new THREE.LineBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.9,
      });
      const rwrRing = new THREE.LineLoop(this.sharedRingGeo, rwrMat);
      rwrRing.visible = false;

      const trailPositions = new Float32Array(MAX_TRAIL_POINTS * 3);
      const trailGeo = new THREE.BufferGeometry();
      trailGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(trailPositions, 3),
      );
      trailGeo.setDrawRange(0, 0);
      const trailMat = new THREE.LineBasicMaterial({
        color: ent.team === "BLUE" ? 0x38bdf8 : 0xf87171,
        transparent: true,
        opacity: 0.45,
      });
      const trailLine = new THREE.Line(trailGeo, trailMat);
      trailLine.frustumCulled = false;
      trailLine.visible = false;

      this.scene.add(
        sprite,
        labelSprite,
        chevron,
        velLine,
        rwrRing,
        trailLine,
      );
      this.disposables.push(
        spriteMat,
        labelMat,
        chevronMat,
        velGeo,
        velMat,
        rwrMat,
        trailGeo,
        trailMat,
      );

      this.entityVisuals.set(ent.entity_id, {
        entityId: ent.entity_id,
        isStatic,
        sprite,
        spriteMat,
        labelSprite,
        labelMat,
        labelTex: null,
        lastLabelKey: "",
        chevron,
        chevronMat,
        velLine,
        velPositions,
        rwrRing,
        rwrMat,
        trailLine,
        trailPositions,
        trailCount: 0,
        lastTrailT: -Infinity,
        lastSymbolKey: symbolKey,
      });
    }

    this.selectionHighlight = new SelectionHighlight(true);
    this.selectionHighlight.setSelectedEntity(run, this.selectedEntityId);
    this.disposables.push(this.selectionHighlight);

    this.scene.add(
      this.trackGroup,
      this.commsGroup,
      this.esmGroup,
      this.isrGroup,
      this.selectionHighlight.group,
    );

    this.camera.position.set(0, 2400, 2600);
    this.camera.lookAt(0, 150, 0);
  }

  private getOrCreateSymbolTexture(
    sidc: string,
    alive: boolean,
    damaged: boolean,
  ): THREE.Texture {
    const key = `${sidc}|${alive ? 1 : 0}|${damaged ? 1 : 0}`;
    const existing = this.symbolTextureCache.get(key);
    if (existing) return existing;

    let tex: THREE.Texture;
    if (typeof document !== "undefined") {
      const sym = new ms.Symbol(normalizeSidc(sidc), {
        size: 42,
        ...(damaged && alive ? { combatEffectiveness: "DAM" } : {}),
        ...(!alive ? { monoColor: "#64748b", fillOpacity: 0.35 } : {}),
      });
      const canvas = sym.asCanvas();
      tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
    } else {
      tex = createFallbackTexture(alive ? [56, 189, 248, 255] : [100, 116, 139, 160]);
    }
    this.symbolTextureCache.set(key, tex);
    this.disposables.push(tex);
    return tex;
  }

  private updateLabelTexture(
    vis: EntityVisual,
    st: EntityFrameState,
  ): void {
    const alt = Math.round(st.posEnu.z);
    const spd = Math.round(st.velEnu.length());
    const statusTag = !st.alive
      ? "KIA"
      : st.gnssJammed
        ? "JAM"
        : st.rwrState === 2
          ? "LOCK"
          : "";
    const key = `${st.manifest.name}|${alt}|${spd}|${statusTag}`;
    if (key === vis.lastLabelKey) return;
    vis.lastLabelKey = key;

    if (typeof document === "undefined") {
      if (!vis.labelTex) {
        vis.labelTex = createFallbackTexture([226, 232, 240, 220]);
        vis.labelMat.map = vis.labelTex;
        vis.labelMat.needsUpdate = true;
        this.disposables.push(vis.labelTex);
      }
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(8, 13, 21, 0.78)";
    ctx.strokeStyle = !st.alive
      ? "rgba(100, 116, 139, 0.7)"
      : st.manifest.team === "BLUE"
        ? "rgba(56, 189, 248, 0.75)"
        : "rgba(244, 63, 94, 0.75)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(6, 6, 244, 52, 8);
    ctx.fill();
    ctx.stroke();

    ctx.font = "bold 18px ui-monospace, Menlo, monospace";
    ctx.fillStyle = st.alive ? "#f1f5f9" : "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText(st.manifest.name.slice(0, 22), 128, 27);

    ctx.font = "15px ui-monospace, Menlo, monospace";
    ctx.fillStyle = statusTag === "LOCK" || statusTag === "JAM" ? "#fbbf24" : "#94a3b8";
    const info = vis.isStatic
      ? `${alt}m ASL${statusTag ? ` [${statusTag}]` : ""}`
      : `${alt}m  ${spd}m/s${statusTag ? ` [${statusTag}]` : ""}`;
    ctx.fillText(info, 128, 48);

    if (vis.labelTex) {
      vis.labelTex.dispose();
    }
    vis.labelTex = new THREE.CanvasTexture(canvas);
    vis.labelTex.colorSpace = THREE.SRGBColorSpace;
    vis.labelTex.needsUpdate = true;
    vis.labelMat.map = vis.labelTex;
    vis.labelMat.needsUpdate = true;
  }

  private buildViewshedOverlays(
    run: LoadedRun,
    sharedTerrainGeometry: THREE.BufferGeometry,
  ): void {
    const sites = run.viewsheds;
    if (sites.length === 0) return;

    // Identify radar & SHORAD sites (primary active air-defense viewshed surfaces)
    const slotToEntity = new Map(run.meta.entities.map((e) => [e.slot, e]));
    const radarShoradSites: ViewshedSite[] = sites.filter((s) => {
      const ent = slotToEntity.get(s.siteSlot);
      return ent?.role === "RADAR_SITE" || ent?.role === "SHORAD_SITE";
    });
    const activeSites = radarShoradSites.length > 0 ? radarShoradSites : sites;

    const { nx, ny } = run.meta.terrain;
    const texData = new Uint8Array(nx * ny * 4);

    // Transpose (i, j) from heightmap[i * ny + j] to DataTexture[j * nx + i] (flipY=false)
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const hmIdx = i * ny + j;
        const elev = run.heightmap[hmIdx] ?? 0;
        let minClearance = Infinity;
        for (const site of activeSites) {
          if (site.nx === nx && site.ny === ny) {
            const alt = site.minVisibleAlt[hmIdx] ?? Infinity;
            const c = alt - elev;
            if (c < minClearance) minClearance = c;
          }
        }

        const texIdx = (j * nx + i) * 4;
        if (minClearance <= 45) {
          // Direct low-altitude radar/SHORAD illumination
          texData[texIdx] = 239;
          texData[texIdx + 1] = 52;
          texData[texIdx + 2] = 64;
          texData[texIdx + 3] = 88;
        } else if (minClearance <= 125) {
          // Marginal grazing zone
          texData[texIdx] = 239;
          texData[texIdx + 1] = 84;
          texData[texIdx + 2] = 64;
          texData[texIdx + 3] = 42;
        } else if (minClearance > 180) {
          // Terrain-masked blind corridor
          texData[texIdx] = 6;
          texData[texIdx + 1] = 12;
          texData[texIdx + 2] = 22;
          texData[texIdx + 3] = 96;
        } else {
          texData[texIdx] = 0;
          texData[texIdx + 1] = 0;
          texData[texIdx + 2] = 0;
          texData[texIdx + 3] = 0;
        }
      }
    }

    const viewshedTex = new THREE.DataTexture(
      texData,
      nx,
      ny,
      THREE.RGBAFormat,
    );
    viewshedTex.magFilter = THREE.LinearFilter;
    viewshedTex.minFilter = THREE.LinearFilter;
    viewshedTex.needsUpdate = true;

    const overlayMat = new THREE.MeshBasicMaterial({
      map: viewshedTex,
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
    });
    const overlayMesh = new THREE.Mesh(sharedTerrainGeometry, overlayMat);
    overlayMesh.position.y = 2.5;
    overlayMesh.renderOrder = 2;
    this.viewshedGroup.add(overlayMesh);
    this.disposables.push(viewshedTex, overlayMat);

    // 3D translucent red radar/SHORAD coverage volume domes & ground range rings
    for (const s of activeSites) {
      const ent = slotToEntity.get(s.siteSlot);
      const isShorad = ent?.role === "SHORAD_SITE";
      const radius = isShorad ? 1200 : 2200;
      const domeGeo = new THREE.SphereGeometry(
        radius,
        28,
        12,
        0,
        Math.PI * 2,
        0,
        Math.PI * 0.45,
      );
      const domeMat = new THREE.MeshBasicMaterial({
        color: isShorad ? 0xf59e0b : 0xef4444,
        wireframe: true,
        transparent: true,
        opacity: isShorad ? 0.14 : 0.08,
        depthWrite: false,
      });
      const dome = new THREE.Mesh(domeGeo, domeMat);
      enuPosToThree(s.siteX, s.siteY, s.siteZ, dome.position);
      this.viewshedGroup.add(dome);
      this.disposables.push(domeGeo, domeMat);
    }
  }

  private getOrCreateTrackVisual(index: number): TrackVisual {
    while (this.trackPool.length <= index) {
      const group = new THREE.Group();
      const ellipsoidMat = new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        wireframe: true,
        transparent: true,
        opacity: 0.45,
        depthWrite: false,
      });
      const ellipsoid = new THREE.Mesh(this.sharedEllipsoidGeo, ellipsoidMat);

      const ringMat = new THREE.LineBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.85,
      });
      const ring = new THREE.LineLoop(this.sharedRingGeo, ringMat);

      const assignPositions = new Float32Array(6);
      const assignGeo = new THREE.BufferGeometry();
      assignGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(assignPositions, 3),
      );
      const assignMat = new THREE.LineBasicMaterial({
        color: 0xf97316,
        transparent: true,
        opacity: 0.9,
      });
      const assignLine = new THREE.Line(assignGeo, assignMat);
      assignLine.frustumCulled = false;

      group.add(ellipsoid, ring);
      this.trackGroup.add(group, assignLine);
      this.disposables.push(ellipsoidMat, ringMat, assignGeo, assignMat);

      this.trackPool.push({
        group,
        ellipsoid,
        ellipsoidMat,
        ring,
        ringMat,
        assignLine,
        assignPositions,
        assignMat,
      });
    }
    return this.trackPool[index]!;
  }

  private getOrCreateCommsSlot(index: number): CommsLinkSlot {
    while (this.commsPool.length <= index) {
      const solidPositions = new Float32Array(6);
      const solidGeo = new THREE.BufferGeometry();
      solidGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(solidPositions, 3),
      );
      const solidMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.55,
      });
      const solidLine = new THREE.Line(solidGeo, solidMat);
      solidLine.frustumCulled = false;

      const dashedPositions = new Float32Array(6);
      const dashedGeo = new THREE.BufferGeometry();
      dashedGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(dashedPositions, 3),
      );
      const dashedMat = new THREE.LineDashedMaterial({
        color: 0xef4444,
        dashSize: 42,
        gapSize: 24,
        transparent: true,
        opacity: 0.92,
      });
      const dashedLine = new THREE.Line(dashedGeo, dashedMat);
      dashedLine.frustumCulled = false;

      this.commsGroup.add(solidLine, dashedLine);
      this.disposables.push(solidGeo, solidMat, dashedGeo, dashedMat);
      this.commsPool.push({
        solidLine,
        solidPositions,
        solidMat,
        dashedLine,
        dashedPositions,
        dashedMat,
      });
    }
    return this.commsPool[index]!;
  }

  private getOrCreateEsmLine(index: number) {
    while (this.esmLinePool.length <= index) {
      const positions = new Float32Array(6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.LineBasicMaterial({
        color: 0xfbbf24,
        transparent: true,
        opacity: 0.75,
      });
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      this.esmGroup.add(line);
      this.disposables.push(geo, mat);
      this.esmLinePool.push({ line, positions, mat });
    }
    return this.esmLinePool[index]!;
  }

  private getOrCreateIsrLine(index: number) {
    while (this.isrLinePool.length <= index) {
      const positions = new Float32Array(6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.LineBasicMaterial({
        color: 0x10b981,
        transparent: true,
        opacity: 0.78,
      });
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      this.isrGroup.add(line);
      this.disposables.push(geo, mat);
      this.isrLinePool.push({ line, positions, mat });
    }
    return this.isrLinePool[index]!;
  }

  private getOrCreateCmdLine(index: number) {
    while (this.cmdLinePool.length <= index) {
      const positions = new Float32Array(6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.LineBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.85,
      });
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      this.isrGroup.add(line);
      this.disposables.push(geo, mat);
      this.cmdLinePool.push({ line, positions, mat });
    }
    return this.cmdLinePool[index]!;
  }

  private resetTemporalBuffers(): void {
    this.swarmOrders.clear();
    this.esmRays.length = 0;
    this.isrBeams.length = 0;
    for (const vis of this.entityVisuals.values()) {
      vis.trailCount = 0;
      vis.lastTrailT = -Infinity;
      vis.trailLine.geometry.setDrawRange(0, 0);
    }
  }

  update(sample: FrameSample): void {
    const isBackwardOrJump =
      this.lastT !== null &&
      (sample.t < this.lastT - 1e-4 ||
        (sample.dt === 0 && Math.abs(sample.t - this.lastT) > 0.35));
    if (isBackwardOrJump) {
      this.resetTemporalBuffers();
    }
    this.lastT = sample.t;

    // Terrain safety clamp for Engineering camera too
    if (this.run) {
      const camGround = sampleTerrainElevation(
        this.run.heightmap,
        this.run.meta.terrain,
        this.camera.position.x,
        -this.camera.position.z,
      );
      if (this.camera.position.y < camGround + 15) {
        this.camera.position.y = camGround + 15;
      }
    }

    // 1. Update entities: milsymbol billboards, labels, chevrons, velocity vectors, trails, RWR rings
    const slotLookup = new Map<number, EntityFrameState>();
    for (const st of sample.entityList) {
      slotLookup.set(st.manifest.slot, st);
      const vis = this.entityVisuals.get(st.entityId);
      if (!vis) continue;

      vis.sprite.visible = st.visible;
      vis.labelSprite.visible = st.visible;
      vis.chevron.visible = st.visible && !vis.isStatic && st.alive;
      vis.velLine.visible = st.visible && !vis.isStatic && st.alive;
      vis.trailLine.visible = !vis.isStatic && vis.trailCount > 1;

      if (!st.visible) {
        vis.rwrRing.visible = false;
        continue;
      }

      const damaged = st.alive && st.hp < 0.75;
      const symKey = `${st.manifest.nato_sidc}|${st.alive ? 1 : 0}|${damaged ? 1 : 0}`;
      if (symKey !== vis.lastSymbolKey) {
        vis.lastSymbolKey = symKey;
        vis.spriteMat.map = this.getOrCreateSymbolTexture(
          st.manifest.nato_sidc,
          st.alive,
          damaged,
        );
        vis.spriteMat.needsUpdate = true;
      }

      const lift = vis.isStatic ? 36 : 24;
      vis.sprite.position.set(
        st.posThree.x,
        st.posThree.y + lift,
        st.posThree.z,
      );
      vis.labelSprite.position.set(
        st.posThree.x,
        st.posThree.y + lift - 32,
        st.posThree.z,
      );
      this.updateLabelTexture(vis, st);

      if (!vis.isStatic && st.alive) {
        vis.chevron.position.copy(st.posThree);
        vis.chevron.quaternion.copy(st.quatThree);
        vis.chevronMat.color.setHex(
          st.manifest.team === "BLUE"
            ? 0x38bdf8
            : st.gnssJammed
              ? 0xf59e0b
              : 0xf43f5e,
        );

        // Velocity vector (0.9 s lookahead)
        vis.velPositions[0] = st.posThree.x;
        vis.velPositions[1] = st.posThree.y;
        vis.velPositions[2] = st.posThree.z;
        vis.velPositions[3] = st.posThree.x + st.velThree.x * 0.9;
        vis.velPositions[4] = st.posThree.y + st.velThree.y * 0.9;
        vis.velPositions[5] = st.posThree.z + st.velThree.z * 0.9;
        (
          vis.velLine.geometry.getAttribute("position") as THREE.BufferAttribute
        ).needsUpdate = true;

        // Trail breadcrumbs (~5 Hz)
        if (sample.t - vis.lastTrailT >= 0.18) {
          vis.lastTrailT = sample.t;
          if (vis.trailCount < MAX_TRAIL_POINTS) {
            const p = vis.trailCount * 3;
            vis.trailPositions[p] = st.posThree.x;
            vis.trailPositions[p + 1] = st.posThree.y;
            vis.trailPositions[p + 2] = st.posThree.z;
            vis.trailCount++;
          } else {
            vis.trailPositions.copyWithin(0, 3);
            const p = (MAX_TRAIL_POINTS - 1) * 3;
            vis.trailPositions[p] = st.posThree.x;
            vis.trailPositions[p + 1] = st.posThree.y;
            vis.trailPositions[p + 2] = st.posThree.z;
          }
          vis.trailLine.geometry.setDrawRange(0, vis.trailCount);
          (
            vis.trailLine.geometry.getAttribute("position") as THREE.BufferAttribute
          ).needsUpdate = true;
          vis.trailLine.visible = vis.trailCount > 1;
        }
      }

      // RWR Lock / Search Rings around Red entities
      if (st.manifest.team === "RED" && st.alive && st.rwrState > 0) {
        vis.rwrRing.visible = true;
        vis.rwrRing.position.copy(st.posThree);
        if (st.rwrState === 2) {
          const pulse = 0.5 + 0.5 * Math.sin(sample.t * 14);
          const r = 28 + 14 * pulse;
          vis.rwrRing.scale.set(r, 1, r);
          vis.rwrMat.color.setHex(0xef4444);
          vis.rwrMat.opacity = 0.55 + 0.45 * pulse;
        } else {
          vis.rwrRing.scale.set(24, 1, 24);
          vis.rwrMat.color.setHex(0xf59e0b);
          vis.rwrMat.opacity = 0.7;
        }
      } else {
        vis.rwrRing.visible = false;
      }
    }

    // 2. Update EKF Track Uncertainty Ellipsoids & Assigned-Effector Lines
    const tracks = sample.tracks;
    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i]!;
      const tv = this.getOrCreateTrackVisual(i);
      tv.group.visible = true;
      tv.group.position.set(tr.estThree[0], tr.estThree[1], tr.estThree[2]);

      const rad = Math.max(14, Math.min(240, tr.covR));
      tv.ellipsoid.scale.set(rad, rad * 0.75, rad);
      tv.ring.scale.set(rad * 1.15, 1, rad * 1.15);

      const hex = tr.isFalseTrack
        ? 0xc084fc
        : tr.confirmed
          ? 0x22d3ee
          : 0xf59e0b;
      tv.ellipsoidMat.color.setHex(hex);
      tv.ringMat.color.setHex(hex);

      const effector =
        tr.assignedEffector >= 0
          ? (sample.entities.get(tr.assignedEffector) ??
            slotLookup.get(tr.assignedEffector))
          : undefined;

      if (effector && effector.visible && effector.alive) {
        tv.assignLine.visible = true;
        tv.assignPositions[0] = effector.posThree.x;
        tv.assignPositions[1] = effector.posThree.y;
        tv.assignPositions[2] = effector.posThree.z;
        tv.assignPositions[3] = tr.estThree[0];
        tv.assignPositions[4] = tr.estThree[1];
        tv.assignPositions[5] = tr.estThree[2];
        (
          tv.assignLine.geometry.getAttribute("position") as THREE.BufferAttribute
        ).needsUpdate = true;
      } else {
        tv.assignLine.visible = false;
      }
    }
    for (let i = tracks.length; i < this.trackPool.length; i++) {
      const tv = this.trackPool[i]!;
      tv.group.visible = false;
      tv.assignLine.visible = false;
    }

    // 3. Update ESM Bearing Rays (ingest new ESM_BEARING events, prune > 1.0s)
    for (const ev of sample.recentEvents) {
      if (
        ev.type === "ESM_BEARING" &&
        ev.slot !== undefined &&
        ev.slot !== null &&
        typeof ev.bearing_rad === "number"
      ) {
        const esmEnt =
          sample.entities.get(ev.slot) ?? slotLookup.get(ev.slot);
        if (esmEnt && esmEnt.visible && esmEnt.alive) {
          const az = ev.bearing_rad;
          const el = typeof ev.elevation_rad === "number" ? ev.elevation_rad : 0;
          const cosEl = Math.cos(el);
          const dxEnu = cosEl * Math.cos(az);
          const dyEnu = cosEl * Math.sin(az);
          const dzEnu = Math.sin(el);
          const dirThree = enuPosToThree(dxEnu, dyEnu, dzEnu).normalize();

          const origin = esmEnt.posThree.clone().add(new THREE.Vector3(0, 12, 0));
          const end = origin.clone().addScaledVector(dirThree, 4200);
          this.esmRays.push({
            createdAt: ev.t,
            origin,
            end,
            strength:
              typeof ev.signal_strength === "number" ? ev.signal_strength : 0.7,
          });
        }
      }
    }
    this.esmRays = this.esmRays.filter(
      (r) => sample.t - r.createdAt <= ESM_RAY_TTL_S && sample.t >= r.createdAt - 1e-4,
    );
    // Keep latest up to 48 active rays
    if (this.esmRays.length > 48) {
      this.esmRays.splice(0, this.esmRays.length - 48);
    }
    for (let i = 0; i < this.esmRays.length; i++) {
      const ray = this.esmRays[i]!;
      const slot = this.getOrCreateEsmLine(i);
      slot.line.visible = true;
      slot.positions[0] = ray.origin.x;
      slot.positions[1] = ray.origin.y;
      slot.positions[2] = ray.origin.z;
      slot.positions[3] = ray.end.x;
      slot.positions[4] = ray.end.y;
      slot.positions[5] = ray.end.z;
      (
        slot.line.geometry.getAttribute("position") as THREE.BufferAttribute
      ).needsUpdate = true;
      const ageFrac = Math.max(0, 1 - (sample.t - ray.createdAt) / ESM_RAY_TTL_S);
      slot.mat.opacity = 0.2 + 0.65 * ageFrac * Math.min(1, ray.strength + 0.3);
    }
    for (let i = this.esmRays.length; i < this.esmLinePool.length; i++) {
      this.esmLinePool[i]!.line.visible = false;
    }

    // 3b. Update Red ISR EO/IR target lock beams (bright emerald sightlines)
    for (const ev of sample.recentEvents) {
      if (
        ev.type === "DETECT" &&
        ev.sensor === "ISR_EOIR" &&
        typeof ev.slot === "number" &&
        typeof ev.other === "number"
      ) {
        const key = `${ev.slot}->${ev.other}`;
        const existing = this.isrBeams.find((b) => b.key === key);
        if (existing) {
          existing.createdAt = ev.t;
        } else {
          this.isrBeams.push({
            key,
            isrId: ev.slot,
            targetId: ev.other,
            createdAt: ev.t,
          });
        }
      }
    }
    this.isrBeams = this.isrBeams.filter(
      (b) => sample.t - b.createdAt <= ISR_BEAM_TTL_S && sample.t >= b.createdAt - 1e-4,
    );
    let isrVisIdx = 0;
    for (const beam of this.isrBeams) {
      const isrEnt = sample.entities.get(beam.isrId) ?? slotLookup.get(beam.isrId);
      const tgtEnt = sample.entities.get(beam.targetId) ?? slotLookup.get(beam.targetId);
      if (
        !isrEnt ||
        !isrEnt.visible ||
        !isrEnt.alive ||
        !tgtEnt ||
        !tgtEnt.visible ||
        !tgtEnt.alive
      ) {
        continue;
      }
      const lineSlot = this.getOrCreateIsrLine(isrVisIdx++);
      lineSlot.line.visible = true;
      lineSlot.positions[0] = isrEnt.posThree.x;
      lineSlot.positions[1] = isrEnt.posThree.y;
      lineSlot.positions[2] = isrEnt.posThree.z;
      lineSlot.positions[3] = tgtEnt.posThree.x;
      lineSlot.positions[4] = tgtEnt.posThree.y + 10;
      lineSlot.positions[5] = tgtEnt.posThree.z;
      (
        lineSlot.line.geometry.getAttribute("position") as THREE.BufferAttribute
      ).needsUpdate = true;
      const pulse = 0.55 + 0.35 * Math.sin(sample.t * 8.0);
      lineSlot.mat.opacity = Math.max(0.25, pulse);
    }
    for (let i = isrVisIdx; i < this.isrLinePool.length; i++) {
      this.isrLinePool[i]!.line.visible = false;
    }

    // 3c. ISR commander SWARM_ORDER lines (amber/gold) to commanded rally point
    for (const ev of sample.recentEvents) {
      if (
        ev.type === "COMMAND_NEGATION" &&
        ev.order_type === "SWARM_ORDER" &&
        typeof ev.slot === "number" &&
        Array.isArray(ev.target_xy)
      ) {
        const txy = ev.target_xy as number[];
        this.swarmOrders.set(ev.slot, {
          x: Number(txy[0] ?? 0),
          y: Number(txy[1] ?? 0),
          createdAt: ev.t,
        });
      }
    }
    let cmdIdx = 0;
    for (const [slot, ord] of [...this.swarmOrders]) {
      if (sample.t - ord.createdAt > SWARM_ORDER_TTL_S || sample.t < ord.createdAt - 1e-4) {
        this.swarmOrders.delete(slot);
        continue;
      }
      const cmdr = sample.entities.get(slot) ?? slotLookup.get(slot);
      if (!cmdr || !cmdr.visible || !cmdr.alive || !this.run) continue;
      const groundY = sampleTerrainElevation(
        this.run.heightmap,
        this.run.meta.terrain,
        ord.x,
        ord.y,
      );
      const cl = this.getOrCreateCmdLine(cmdIdx++);
      cl.line.visible = true;
      cl.positions[0] = cmdr.posThree.x;
      cl.positions[1] = cmdr.posThree.y;
      cl.positions[2] = cmdr.posThree.z;
      cl.positions[3] = ord.x;
      cl.positions[4] = groundY + 40;
      cl.positions[5] = -ord.y;
      (cl.line.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      cl.mat.opacity = Math.max(0.3, 1 - (sample.t - ord.createdAt) / SWARM_ORDER_TTL_S);
    }
    for (let i = cmdIdx; i < this.cmdLinePool.length; i++) {
      this.cmdLinePool[i]!.line.visible = false;
    }

    // 4. Update Comms Links (Blue HQ star + Red relay/swarm mesh; dashed red when jammed)
    let commsIdx = 0;
    const blueHub =
      sample.entityList.find(
        (e) =>
          e.visible &&
          e.alive &&
          e.manifest.team === "BLUE" &&
          e.manifest.role === "COMMAND_BUNKER",
      ) ??
      sample.entityList.find(
        (e) =>
          e.visible &&
          e.alive &&
          e.manifest.team === "BLUE" &&
          e.manifest.platform_type === "STATIC_SITE",
      );

    if (blueHub) {
      for (const e of sample.entityList) {
        if (
          !e.visible ||
          !e.alive ||
          e.entityId === blueHub.entityId ||
          e.manifest.team !== "BLUE" ||
          e.manifest.platform_type !== "STATIC_SITE"
        ) {
          continue;
        }
        const linked = blueHub.commsLinked && e.commsLinked;
        this.setCommsLinkSlot(
          commsIdx++,
          blueHub.posThree,
          e.posThree,
          linked,
          0x38bdf8,
          10,
        );
      }
    }

    const redRelays = sample.entityList.filter(
      (e) =>
        e.visible &&
        e.alive &&
        e.manifest.team === "RED" &&
        e.manifest.role === "RELAY",
    );

    if (redRelays.length > 0) {
      for (const relay of redRelays) {
        for (const e of sample.entityList) {
          if (
            !e.visible ||
            !e.alive ||
            e.entityId === relay.entityId ||
            e.manifest.team !== "RED"
          ) {
            continue;
          }
          const linked = relay.commsLinked && e.commsLinked;
          this.setCommsLinkSlot(
            commsIdx++,
            relay.posThree,
            e.posThree,
            linked,
            0x22d3ee,
            0,
          );
        }
      }
    } else {
      const redHub =
        sample.entityList.find(
          (e) =>
            e.visible &&
            e.alive &&
            e.manifest.team === "RED" &&
            e.manifest.role === "ISR" &&
            e.commsLinked,
        ) ??
        sample.entityList.find(
          (e) => e.visible && e.alive && e.manifest.team === "RED",
        );

      if (redHub) {
        for (const e of sample.entityList) {
          if (
            !e.visible ||
            !e.alive ||
            e.entityId === redHub.entityId ||
            e.manifest.team !== "RED"
          ) {
            continue;
          }
          const linked = redHub.commsLinked && e.commsLinked;
          this.setCommsLinkSlot(
            commsIdx++,
            redHub.posThree,
            e.posThree,
            linked,
            0x4ade80,
            0,
          );
        }
      }
    }

    for (let i = commsIdx; i < this.commsPool.length; i++) {
      this.commsPool[i]!.solidLine.visible = false;
      this.commsPool[i]!.dashedLine.visible = false;
    }

    this.selectionHighlight?.update(sample);
  }

  private setCommsLinkSlot(
    idx: number,
    a: THREE.Vector3,
    b: THREE.Vector3,
    linked: boolean,
    solidColorHex: number,
    yLift: number,
  ): void {
    const slot = this.getOrCreateCommsSlot(idx);
    if (linked) {
      slot.solidLine.visible = true;
      slot.dashedLine.visible = false;
      slot.solidMat.color.setHex(solidColorHex);
      slot.solidPositions[0] = a.x;
      slot.solidPositions[1] = a.y + yLift;
      slot.solidPositions[2] = a.z;
      slot.solidPositions[3] = b.x;
      slot.solidPositions[4] = b.y + yLift;
      slot.solidPositions[5] = b.z;
      (
        slot.solidLine.geometry.getAttribute("position") as THREE.BufferAttribute
      ).needsUpdate = true;
    } else {
      slot.solidLine.visible = false;
      slot.dashedLine.visible = true;
      slot.dashedPositions[0] = a.x;
      slot.dashedPositions[1] = a.y + yLift;
      slot.dashedPositions[2] = a.z;
      slot.dashedPositions[3] = b.x;
      slot.dashedPositions[4] = b.y + yLift;
      slot.dashedPositions[5] = b.z;
      (
        slot.dashedLine.geometry.getAttribute("position") as THREE.BufferAttribute
      ).needsUpdate = true;
      slot.dashedLine.computeLineDistances();
    }
  }

  onResize(width: number, height: number): void {
    this.camera.aspect = Math.max(0.1, width / Math.max(1, height));
    this.camera.updateProjectionMatrix();
  }

  setVisible(_visible: boolean): void {
    // Viewport scissoring controlled by main.ts
  }

  setSelectedEntity(entityId: number | null): void {
    this.selectedEntityId = entityId;
    this.selectionHighlight?.setSelectedEntity(this.run, entityId);
  }

  dispose(): void {
    this.selectionHighlight = undefined;
    for (const vis of this.entityVisuals.values()) {
      vis.labelTex?.dispose();
    }
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.entityVisuals.clear();
    this.symbolTextureCache.clear();
    this.trackPool.length = 0;
    this.commsPool.length = 0;
    this.esmLinePool.length = 0;
    this.esmRays.length = 0;
    this.isrLinePool.length = 0;
    this.isrBeams.length = 0;
    this.cmdLinePool.length = 0;
    this.swarmOrders.clear();
    this.scene.clear();
    this.trackGroup.clear();
    this.commsGroup.clear();
    this.esmGroup.clear();
    this.isrGroup.clear();
    this.viewshedGroup.clear();
  }
}
