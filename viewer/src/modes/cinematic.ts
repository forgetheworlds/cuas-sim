import * as THREE from "three";
import { Sky } from "three/examples/jsm/objects/Sky.js";
import { BatchedRenderer } from "three.quarks";
import { sampleTerrainElevation } from "../loaders/terrainMesh";
import type { FrameSample, LoadedRun, ModeRenderer } from "../types";
import {
  createEntityAssetInstance,
  disposeAssetInstance,
  loadOptionalAssetManifest,
  preloadManifestGlbTemplates,
  type AssetInstance,
} from "../vfx/assets";
import { ExplosionVfxManager } from "../vfx/explosions";
import {
  computeTerrainElevationRange,
  createCinematicTerrainMaterial,
} from "../vfx/terrainShader";
import { TrailVfxManager } from "../vfx/trails";

/**
 * Cinematic Mode Renderer:
 * - Rayleigh/Mie atmospheric Sky + FogExp2 mountain distance haze
 * - Procedural alpine meadow / scree / cliff rock / snow PBR terrain + sun shadows
 * - Normalized +Z-forward 3D PBR aircraft, interceptor, & Blue base-site meshes
 * - `three.quarks` BatchedRenderer velocity-aligned contrails, SHORAD airbursts,
 *   multi-stage explosions, and pooled PointLight flashes
 * - Terrain-clearance-clamped chase / overwatch camera safety
 */
export class CinematicMode implements ModeRenderer {
  readonly id = "cinematic" as const;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(48, 1, 5, 38000);

  private run?: LoadedRun;
  private assets = new Map<number, AssetInstance>();
  private batchedRenderer?: BatchedRenderer;
  private trails?: TrailVfxManager;
  private explosions?: ExplosionVfxManager;
  private disposables: Array<{ dispose(): void }> = [];
  private tmpTarget = new THREE.Vector3();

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

    // Alpine PBR-style terrain material (no geometry mutation)
    const { minElev, maxElev } = computeTerrainElevationRange(sharedTerrainGeometry);
    const terrainMat = createCinematicTerrainMaterial(minElev, maxElev);
    const terrainMesh = new THREE.Mesh(sharedTerrainGeometry, terrainMat);
    terrainMesh.receiveShadow = true;
    this.scene.add(terrainMesh);
    this.disposables.push(terrainMat);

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
      this.scene.add(inst.root);
      this.assets.set(ent.entity_id, inst);
    }

    // Initialize shared three.quarks BatchedRenderer + Trails + Explosions
    this.batchedRenderer = new BatchedRenderer();
    this.scene.add(this.batchedRenderer);
    this.trails = new TrailVfxManager(this.scene, this.batchedRenderer);
    this.trails.initEntities(run.meta.entities);
    this.explosions = new ExplosionVfxManager(this.scene, this.batchedRenderer);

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

    // Update three.quarks trails and explosion emitters, then step shared BatchedRenderer
    this.trails?.update(sample, false);
    this.explosions?.update(sample);

    if (
      this.batchedRenderer &&
      Number.isFinite(sample.dt) &&
      sample.dt > 0
    ) {
      this.batchedRenderer.update(Math.min(sample.dt, 0.1));
    }
  }

  onResize(width: number, height: number): void {
    this.camera.aspect = Math.max(0.1, width / Math.max(1, height));
    this.camera.updateProjectionMatrix();
  }

  setVisible(_visible: boolean): void {
    // Viewport scissoring controlled by main.ts
  }

  dispose(): void {
    this.trails?.dispose();
    this.explosions?.dispose();
    this.trails = undefined;
    this.explosions = undefined;
    this.batchedRenderer = undefined;

    for (const inst of this.assets.values()) {
      disposeAssetInstance(inst);
    }
    this.assets.clear();

    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.scene.clear();
  }
}
