import * as THREE from "three";
import { Sky } from "three/examples/jsm/objects/Sky.js";
import { BatchedRenderer } from "three.quarks";
import { sampleTerrainElevation } from "../loaders/terrainMesh";
import type { FrameSample, LoadedRun, ModeRenderer } from "../types";
import {
  createEntityAssetInstance,
  disposeAssetInstance,
  loadOptionalAssetManifest,
  loadVisualTextures,
  preloadManifestGlbTemplates,
  type AssetInstance,
} from "../vfx/assets";
import { BaseModel, type Ground } from "../world/baseMeshes";
import { StructureTimeline } from "../world/base";
import { StructureFireManager } from "../vfx/structureFire";
import { ExplosionVfxManager } from "../vfx/explosions";
import {
  computeTerrainElevationRange,
  createCinematicTerrainMaterial,
} from "../vfx/terrainShader";
import { TrailVfxManager } from "../vfx/trails";
import { SelectionHighlight } from "../vfx/selectionHighlight";

/**
 * Cinematic Mode Renderer:
 * - Rayleigh/Mie atmospheric Sky + FogExp2 mountain distance haze
 * - Procedural alpine meadow / scree / cliff rock / snow PBR terrain + sun shadows
 * - Normalized +Z-forward 3D PBR aircraft, interceptor, & Blue base-site meshes
 * - `three.quarks` BatchedRenderer velocity-aligned contrails, SHORAD airbursts,
 *   multi-stage explosions, and pooled PointLight flashes
 * - Terrain-clearance-clamped chase / overwatch camera safety
 */
interface CinematicIsrBeam {
  key: string;
  isrId: number;
  targetId: number;
  createdAt: number;
}

const CINEMATIC_ISR_TTL_S = 2.4;

export class CinematicMode implements ModeRenderer {
  readonly id = "cinematic" as const;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(48, 1, 5, 38000);

  private run?: LoadedRun;
  private assets = new Map<number, AssetInstance>();
  private batchedRenderer?: BatchedRenderer;
  private trails?: TrailVfxManager;
  private explosions?: ExplosionVfxManager;
  private isrBeams: CinematicIsrBeam[] = [];
  private isrLinePool: Array<{
    line: THREE.Line;
    positions: Float32Array;
    mat: THREE.LineBasicMaterial;
  }> = [];
  private isrGroup = new THREE.Group();
  private disposables: Array<{ dispose(): void }> = [];
  private tmpTarget = new THREE.Vector3();
  private selectedEntityId: number | null = null;
  private entityScale = 1.0;
  private selectionHighlight?: SelectionHighlight;
  private base: BaseModel | null = null;
  private baseTimeline: StructureTimeline | null = null;
  private structureFire?: StructureFireManager;

  async init(
    run: LoadedRun,
    sharedTerrainGeometry: THREE.BufferGeometry,
    renderer: THREE.WebGLRenderer,
  ): Promise<void> {
    this.dispose();
    this.run = run;

    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;

    // Mountain distance aerial-perspective haze
    this.scene.fog = new THREE.FogExp2(0x9bb5cf, 0.000145);

    // Physically based Rayleigh / Mie sky
    const sky = new Sky();
    sky.scale.setScalar(48000);
    const skyUniforms = sky.material.uniforms;
    skyUniforms["turbidity"]!.value = 4.2;
    skyUniforms["rayleigh"]!.value = 1.85;
    skyUniforms["mieCoefficient"]!.value = 0.005;
    skyUniforms["mieDirectionalG"]!.value = 0.82;

    const sunDir = new THREE.Vector3();
    const phi = THREE.MathUtils.degToRad(90 - 23);
    const theta = THREE.MathUtils.degToRad(132);
    sunDir.setFromSphericalCoords(1, phi, theta);
    skyUniforms["sunPosition"]!.value.copy(sunDir);
    this.scene.add(sky);

    // CC0 Poly Haven textures (main-branch visual layer) with procedural fallback.
    const textures = await loadVisualTextures();
    for (const tex of Object.values(textures)) {
      if (tex) this.disposables.push(tex);
    }

    // Alpine PBR terrain material (no geometry mutation)
    const { minElev, maxElev } = computeTerrainElevationRange(sharedTerrainGeometry);
    const terrainMat = createCinematicTerrainMaterial(minElev, maxElev, {
      grass: textures.grass,
      rock: textures.rock,
      snow: textures.snow,
      rockN: textures.rockN,
    });
    const terrainMesh = new THREE.Mesh(sharedTerrainGeometry, terrainMat);
    terrainMesh.receiveShadow = true;
    this.scene.add(terrainMesh);
    this.disposables.push(terrainMat);

    // M5 installation (main-branch FOB replays): real-scale pavements, structures, walls,
    // perimeter and damage timeline. Runs without an `installation` block (v2 MARL) skip it.
    if (run.installation) {
      const ground: Ground = (x, y) =>
        sampleTerrainElevation(run.heightmap, run.meta.terrain, x, y);
      this.base = new BaseModel(run.installation, ground, textures);
      this.scene.add(this.base.root);
      this.baseTimeline = new StructureTimeline(
        run.installation.structures.length,
        run.events,
      );
    }

    // Sun directional light with soft shadows + sky hemisphere + cool fill
    const hemi = new THREE.HemisphereLight(0xd8ecff, 0x3b4135, 0.85);
    const sunLight = new THREE.DirectionalLight(0xfff1d6, 2.35);
    sunLight.position.copy(sunDir).multiplyScalar(4200);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 200;
    sunLight.shadow.camera.far = 9500;
    const d = 2600;
    sunLight.shadow.camera.left = -d;
    sunLight.shadow.camera.right = d;
    sunLight.shadow.camera.top = d;
    sunLight.shadow.camera.bottom = -d;
    sunLight.shadow.bias = -0.0006;

    const fill = new THREE.DirectionalLight(0x9ec5ff, 0.45);
    fill.position.set(-2200, 1400, -1800);
    this.scene.add(hemi, sunLight, fill);

    // Load optional manifest .glb templates (never fetches missing .glb files -> 0 404s)
    const manifest = await loadOptionalAssetManifest();
    const glbTemplates = await preloadManifestGlbTemplates(manifest);

    // Build +Z-forward 3D PBR assets for every entity
    for (const ent of run.meta.entities) {
      const inst = createEntityAssetInstance(ent, glbTemplates);
      inst.root.visible = false;
      if (ent.platform_type !== "STATIC_SITE") {
        inst.root.scale.setScalar(this.entityScale);
      }
      this.scene.add(inst.root);
      this.assets.set(ent.entity_id, inst);
    }

    // Initialize shared three.quarks BatchedRenderer + Trails + Explosions
    this.batchedRenderer = new BatchedRenderer();
    this.scene.add(this.batchedRenderer);
    this.trails = new TrailVfxManager(this.scene, this.batchedRenderer);
    this.trails.initEntities(run.meta.entities);
    this.explosions = new ExplosionVfxManager(this.scene, this.batchedRenderer);
    if (this.base) {
      this.structureFire = new StructureFireManager(
        this.scene,
        this.batchedRenderer,
      );
    }
    this.scene.add(this.isrGroup);

    this.selectionHighlight = new SelectionHighlight(false);
    this.selectionHighlight.setSelectedEntity(run, this.selectedEntityId);
    this.scene.add(this.selectionHighlight.group);
    this.disposables.push(this.selectionHighlight);

    this.camera.position.set(-1400, 1200, 2200);
    this.camera.lookAt(0, 200, 0);
  }

  update(sample: FrameSample): void {
    // Prevent camera from clipping underground in chase/orbit/overwatch
    if (this.run) {
      const groundY = sampleTerrainElevation(
        this.run.heightmap,
        this.run.meta.terrain,
        this.camera.position.x,
        -this.camera.position.z,
      );
      if (this.camera.position.y < groundY + 15) {
        this.camera.position.y = groundY + 15;
      }
    }

    // Find nearest airborne Red threat for SHORAD turret visual slewing
    const primaryRed = sample.entityList.find(
      (e) =>
        e.visible &&
        e.alive &&
        e.manifest.team === "RED" &&
        e.manifest.platform_type !== "STATIC_SITE",
    );

    for (const st of sample.entityList) {
      const inst = this.assets.get(st.entityId);
      if (!inst) continue;

      inst.root.visible = st.visible;
      if (!st.visible) continue;

      inst.root.position.copy(st.posThree);
      inst.root.quaternion.copy(st.quatThree);

      // Update alive vs damaged/destroyed appearance
      if (!st.alive) {
        for (const mat of inst.primaryMaterials) {
          mat.color.setHex(0x27272a);
          mat.roughness = 0.92;
        }
        for (const glow of inst.emissiveGlows) {
          glow.emissiveIntensity = 0;
        }
      } else {
        for (let i = 0; i < inst.primaryMaterials.length; i++) {
          const mat = inst.primaryMaterials[i]!;
          const base = inst.baseColors[i] ?? 0x888888;
          mat.color.setHex(base);
          mat.roughness = 0.45;
        }
        for (const glow of inst.emissiveGlows) {
          glow.emissiveIntensity = 2.2;
        }

        // Deterministic animations from sample.t
        for (const rotor of inst.rotors) {
          rotor.rotation.y = sample.t * 34.0;
        }
        for (const prop of inst.propellers) {
          prop.rotation.z = sample.t * 42.0;
        }
        for (const dish of inst.radarDishes) {
          dish.rotation.y = sample.t * 1.9;
        }
        for (const turret of inst.turrets) {
          if (primaryRed) {
            this.tmpTarget.copy(primaryRed.posThree).sub(st.posThree);
            const yaw = Math.atan2(this.tmpTarget.x, this.tmpTarget.z);
            turret.rotation.y = yaw;
          } else {
            turret.rotation.y = Math.sin(sample.t * 0.7) * 0.8;
          }
        }
      }
    }

    // Installation damage (scorch -> collapse -> rubble) and persistent fire/smoke columns
    if (this.base && this.baseTimeline) {
      const { burning, smoldering } = this.base.update(
        this.baseTimeline,
        sample.t,
      );
      this.structureFire?.update(
        burning,
        smoldering,
        (st, out) => this.base!.top(st, out),
        sample.t,
      );
    }

    // Update three.quarks trails and explosion emitters, then step shared BatchedRenderer
    this.trails?.update(sample, false);
    this.explosions?.update(sample);
    this.updateIsrBeams(sample);

    if (
      this.batchedRenderer &&
      Number.isFinite(sample.dt) &&
      sample.dt > 0
    ) {
      this.batchedRenderer.update(Math.min(sample.dt, 0.1));
    }

    this.selectionHighlight?.update(sample);
  }

  private getOrCreateIsrLine(index: number) {
    while (this.isrLinePool.length <= index) {
      const positions = new Float32Array(6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const mat = new THREE.LineBasicMaterial({
        color: 0x34d399,
        transparent: true,
        opacity: 0.65,
      });
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      this.isrGroup.add(line);
      this.disposables.push(geo, mat);
      this.isrLinePool.push({ line, positions, mat });
    }
    return this.isrLinePool[index]!;
  }

  private updateIsrBeams(sample: FrameSample): void {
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
      (b) => sample.t - b.createdAt <= CINEMATIC_ISR_TTL_S && sample.t >= b.createdAt - 1e-4,
    );
    let idx = 0;
    for (const beam of this.isrBeams) {
      const isrEnt = sample.entities.get(beam.isrId);
      const tgtEnt = sample.entities.get(beam.targetId);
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
      const lineSlot = this.getOrCreateIsrLine(idx++);
      lineSlot.line.visible = true;
      lineSlot.positions[0] = isrEnt.posThree.x;
      lineSlot.positions[1] = isrEnt.posThree.y;
      lineSlot.positions[2] = isrEnt.posThree.z;
      lineSlot.positions[3] = tgtEnt.posThree.x;
      lineSlot.positions[4] = tgtEnt.posThree.y + 8;
      lineSlot.positions[5] = tgtEnt.posThree.z;
      (
        lineSlot.line.geometry.getAttribute("position") as THREE.BufferAttribute
      ).needsUpdate = true;
      lineSlot.mat.opacity = 0.35 + 0.35 * Math.sin(sample.t * 8.0 + idx);
    }
    for (let i = idx; i < this.isrLinePool.length; i++) {
      this.isrLinePool[i]!.line.visible = false;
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

  setEntityScale(scale: number): void {
    this.entityScale = Math.max(0.05, Math.min(3.0, Number(scale) || 1.0));
    if (!this.run) return;
    for (const ent of this.run.meta.entities) {
      if (ent.platform_type === "STATIC_SITE") continue;
      const inst = this.assets.get(ent.entity_id);
      if (inst) {
        inst.root.scale.setScalar(this.entityScale);
      }
    }
  }

  dispose(): void {
    this.selectionHighlight = undefined;
    this.structureFire?.dispose();
    this.structureFire = undefined;
    this.base = null;
    this.baseTimeline = null;
    this.trails?.dispose();
    this.explosions?.dispose();
    this.trails = undefined;
    this.explosions = undefined;
    this.batchedRenderer = undefined;
    this.isrLinePool.length = 0;
    this.isrBeams.length = 0;

    for (const inst of this.assets.values()) {
      disposeAssetInstance(inst);
    }
    this.assets.clear();

    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.isrGroup.clear();
    this.scene.clear();
  }
}
