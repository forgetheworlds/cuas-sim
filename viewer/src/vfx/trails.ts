import * as THREE from "three";
import {
  BatchedRenderer,
  Bezier,
  ColorOverLife,
  ColorRange,
  ConeEmitter,
  ConstantColor,
  ConstantValue,
  Gradient,
  IntervalValue,
  ParticleSystem,
  PiecewiseBezier,
  RenderMode,
  SizeOverLife,
  Vector3 as QuarksVector3,
  Vector4 as QuarksVector4,
} from "three.quarks";
import type { EntityManifestEntry, FrameSample } from "../types";

export function createRadialParticleTexture(
  coreHex = "rgba(255,255,255,1)",
  midHex = "rgba(255,255,255,0.45)",
  edgeHex = "rgba(255,255,255,0)",
): THREE.Texture {
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      const grad = ctx.createRadialGradient(32, 32, 1, 32, 32, 31);
      grad.addColorStop(0.0, coreHex);
      grad.addColorStop(0.4, midHex);
      grad.addColorStop(1.0, edgeHex);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 64, 64);
      const tex = new THREE.CanvasTexture(canvas);
      tex.needsUpdate = true;
      return tex;
    }
  }
  // Headless Node fallback for Vitest
  const data = new Uint8Array(16 * 16 * 4);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const dx = (x - 7.5) / 7.5;
      const dy = (y - 7.5) / 7.5;
      const alpha = Math.max(0, 1 - Math.hypot(dx, dy));
      const idx = (y * 16 + x) * 4;
      data[idx] = 255;
      data[idx + 1] = 255;
      data[idx + 2] = 255;
      data[idx + 3] = Math.round(alpha * alpha * 255);
    }
  }
  const tex = new THREE.DataTexture(data, 16, 16, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

interface TrailBinding {
  entityId: number;
  platformType: string;
  system: ParticleSystem;
  tailOffset: number;
  baseRate: number;
  smokeSystem?: ParticleSystem;
}

export class TrailVfxManager {
  readonly batchedRenderer: BatchedRenderer;
  readonly vfxGroup = new THREE.Group();

  private bindings = new Map<number, TrailBinding>();
  private smokeTex: THREE.Texture;
  private glowTex: THREE.Texture;
  private smokeMat: THREE.MeshBasicMaterial;
  private glowMat: THREE.MeshBasicMaterial;
  private lastT: number | null = null;
  private tmpForward = new THREE.Vector3();
  private tmpDir = new THREE.Vector3();
  private tmpTail = new THREE.Vector3();
  private tmpQuat = new THREE.Quaternion();
  private readonly zAxis = new THREE.Vector3(0, 0, 1);

  constructor(scene: THREE.Scene, sharedBatchedRenderer?: BatchedRenderer) {
    this.batchedRenderer = sharedBatchedRenderer ?? new BatchedRenderer();
    this.vfxGroup.name = "vfx_trails_group";
    scene.add(this.vfxGroup);
    if (!this.batchedRenderer.parent) {
      scene.add(this.batchedRenderer);
    }

    this.smokeTex = createRadialParticleTexture(
      "rgba(255,255,255,0.92)",
      "rgba(220,226,234,0.42)",
      "rgba(200,210,220,0)",
    );
    this.glowTex = createRadialParticleTexture(
      "rgba(255,255,240,1)",
      "rgba(255,175,70,0.65)",
      "rgba(255,90,0,0)",
    );

    this.smokeMat = new THREE.MeshBasicMaterial({
      map: this.smokeTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });
    this.glowMat = new THREE.MeshBasicMaterial({
      map: this.glowTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
  }

  initEntities(entities: EntityManifestEntry[]): void {
    this.clearBindings();

    for (const ent of entities) {
      if (ent.platform_type === "STATIC_SITE") continue;

      if (ent.platform_type === "AIR_INTERCEPTOR") {
        // Rocket motor flame core
        const flame = new ParticleSystem({
          duration: 600,
          looping: true,
          worldSpace: true,
          startLife: new IntervalValue(0.14, 0.24),
          startSpeed: new IntervalValue(32, 55),
          startSize: new IntervalValue(3.8, 6.2),
          startColor: new ColorRange(
            new QuarksVector4(1.0, 0.92, 0.65, 1.0),
            new QuarksVector4(1.0, 0.52, 0.14, 0.95),
          ),
          emissionOverTime: new ConstantValue(0),
          shape: new ConeEmitter({
            radius: 0.65,
            angle: 0.14,
            thickness: 1,
          }),
          material: this.glowMat,
          renderMode: RenderMode.BillBoard,
          renderOrder: 5,
          behaviors: [
            new SizeOverLife(
              new PiecewiseBezier([[new Bezier(1.0, 0.85, 0.4, 0.1), 0]]),
            ),
            new ColorOverLife(
              new Gradient(
                [
                  [new QuarksVector3(1.0, 0.95, 0.7), 0.0],
                  [new QuarksVector3(1.0, 0.42, 0.08), 0.6],
                  [new QuarksVector3(0.4, 0.15, 0.05), 1.0],
                ],
                [
                  [1.0, 0.0],
                  [0.0, 1.0],
                ],
              ),
            ),
          ],
        });

        // Lingering contrail smoke plume
        const smoke = new ParticleSystem({
          duration: 600,
          looping: true,
          worldSpace: true,
          startLife: new IntervalValue(1.4, 2.2),
          startSpeed: new IntervalValue(6, 16),
          startSize: new IntervalValue(4.5, 7.5),
          startColor: new ConstantColor(new QuarksVector4(0.92, 0.94, 0.97, 0.55)),
          emissionOverTime: new ConstantValue(0),
          shape: new ConeEmitter({
            radius: 1.0,
            angle: 0.22,
            thickness: 1,
          }),
          material: this.smokeMat,
          renderMode: RenderMode.BillBoard,
          renderOrder: 4,
          behaviors: [
            new SizeOverLife(
              new PiecewiseBezier([[new Bezier(0.65, 1.35, 2.2, 3.0), 0]]),
            ),
            new ColorOverLife(
              new Gradient(
                [
                  [new QuarksVector3(0.95, 0.95, 0.96), 0.0],
                  [new QuarksVector3(0.78, 0.80, 0.84), 1.0],
                ],
                [
                  [0.52, 0.0],
                  [0.24, 0.45],
                  [0.0, 1.0],
                ],
              ),
            ),
          ],
        });

        this.vfxGroup.add(flame.emitter, smoke.emitter);
        this.batchedRenderer.addSystem(flame);
        this.batchedRenderer.addSystem(smoke);
        this.bindings.set(ent.entity_id, {
          entityId: ent.entity_id,
          platformType: ent.platform_type,
          system: flame,
          smokeSystem: smoke,
          tailOffset: 7.2,
          baseRate: 48,
        });
      } else if (ent.platform_type === "AIR_FIXED_WING") {
        // Subtle aerodynamic contrail / exhaust plume
        const trailCol =
          ent.team === "RED"
            ? new QuarksVector4(0.84, 0.86, 0.9, 0.34)
            : new QuarksVector4(0.75, 0.88, 1.0, 0.34);
        const smoke = new ParticleSystem({
          duration: 600,
          looping: true,
          worldSpace: true,
          startLife: new IntervalValue(1.1, 1.7),
          startSpeed: new IntervalValue(3, 8),
          startSize: new IntervalValue(2.6, 4.4),
          startColor: new ConstantColor(trailCol),
          emissionOverTime: new ConstantValue(0),
          shape: new ConeEmitter({
            radius: 0.9,
            angle: 0.16,
            thickness: 1,
          }),
          material: this.smokeMat,
          renderMode: RenderMode.BillBoard,
          renderOrder: 4,
          behaviors: [
            new SizeOverLife(
              new PiecewiseBezier([[new Bezier(0.6, 1.15, 1.75, 2.3), 0]]),
            ),
            new ColorOverLife(
              new Gradient(
                [
                  [new QuarksVector3(0.88, 0.9, 0.94), 0.0],
                  [new QuarksVector3(0.65, 0.68, 0.72), 1.0],
                ],
                [
                  [0.32, 0.0],
                  [0.0, 1.0],
                ],
              ),
            ),
          ],
        });

        this.vfxGroup.add(smoke.emitter);
        this.batchedRenderer.addSystem(smoke);
        this.bindings.set(ent.entity_id, {
          entityId: ent.entity_id,
          platformType: ent.platform_type,
          system: smoke,
          tailOffset: 7.4,
          baseRate: 24,
        });
      } else if (ent.platform_type === "AIR_QUADCOPTER") {
        // Light tracer/jammed smoke indicator trail
        const smoke = new ParticleSystem({
          duration: 600,
          looping: true,
          worldSpace: true,
          startLife: new IntervalValue(0.6, 1.0),
          startSpeed: new IntervalValue(1.5, 4.5),
          startSize: new IntervalValue(2.0, 3.6),
          startColor: new ConstantColor(new QuarksVector4(0.76, 0.78, 0.82, 0.25)),
          emissionOverTime: new ConstantValue(0),
          shape: new ConeEmitter({
            radius: 1.4,
            angle: 0.35,
            thickness: 1,
          }),
          material: this.smokeMat,
          renderMode: RenderMode.BillBoard,
          renderOrder: 4,
          behaviors: [
            new SizeOverLife(
              new PiecewiseBezier([[new Bezier(0.7, 1.2, 1.6, 2.0), 0]]),
            ),
            new ColorOverLife(
              new Gradient(
                [
                  [new QuarksVector3(0.8, 0.8, 0.82), 0.0],
                  [new QuarksVector3(0.55, 0.56, 0.58), 1.0],
                ],
                [
                  [0.24, 0.0],
                  [0.0, 1.0],
                ],
              ),
            ),
          ],
        });

        this.vfxGroup.add(smoke.emitter);
        this.batchedRenderer.addSystem(smoke);
        this.bindings.set(ent.entity_id, {
          entityId: ent.entity_id,
          platformType: ent.platform_type,
          system: smoke,
          tailOffset: 3.5,
          baseRate: 12,
        });
      }
    }
  }

  reset(): void {
    for (const b of this.bindings.values()) {
      b.system.restart();
      (b.system.emissionOverTime as ConstantValue).value = 0;
      if (b.smokeSystem) {
        b.smokeSystem.restart();
        (b.smokeSystem.emissionOverTime as ConstantValue).value = 0;
      }
    }
    this.lastT = null;
  }

  update(sample: FrameSample, advanceBatch = true): void {
    const isBackwardJump =
      this.lastT !== null &&
      (sample.t < this.lastT - 1e-4 ||
        (sample.dt === 0 && Math.abs(sample.t - this.lastT) > 0.35));
    if (isBackwardJump) {
      this.reset();
    }
    this.lastT = sample.t;

    for (const st of sample.entityList) {
      const b = this.bindings.get(st.entityId);
      if (!b) continue;

      const speed = st.velThree.length();
      const active = st.visible && st.alive && speed > 1.0;

      if (!active) {
        (b.system.emissionOverTime as ConstantValue).value = 0;
        if (b.smokeSystem) {
          (b.smokeSystem.emissionOverTime as ConstantValue).value = 0;
        }
        continue;
      }

      // Orient emitter along velocity vector so exhaust streams aft (-velThree)
      this.tmpForward.set(0, 0, 1).applyQuaternion(st.quatThree).normalize();
      this.tmpTail
        .copy(st.posThree)
        .addScaledVector(this.tmpForward, -b.tailOffset);

      if (speed > 1.0) {
        this.tmpDir.copy(st.velThree).divideScalar(-speed); // -velThree aft direction
      } else {
        this.tmpDir.copy(this.tmpForward).negate();
      }
      this.tmpQuat.setFromUnitVectors(this.zAxis, this.tmpDir);

      b.system.emitter.position.copy(this.tmpTail);
      b.system.emitter.quaternion.copy(this.tmpQuat);
      b.system.emitter.updateMatrixWorld(true);

      const speedScale = Math.min(2.2, Math.max(0.4, speed / 45));
      (b.system.emissionOverTime as ConstantValue).value = b.baseRate * speedScale;

      if (b.smokeSystem) {
        b.smokeSystem.emitter.position.copy(this.tmpTail);
        b.smokeSystem.emitter.quaternion.copy(this.tmpQuat);
        b.smokeSystem.emitter.updateMatrixWorld(true);
        (b.smokeSystem.emissionOverTime as ConstantValue).value =
          36 * speedScale;
      }
    }

    if (advanceBatch && Number.isFinite(sample.dt) && sample.dt > 0) {
      const dtClamped = Math.min(sample.dt, 0.1);
      this.batchedRenderer.update(dtClamped);
    }
  }

  private clearBindings(): void {
    for (const b of this.bindings.values()) {
      b.system.dispose();
      b.smokeSystem?.dispose();
    }
    this.bindings.clear();
  }

  dispose(): void {
    this.clearBindings();
    this.smokeMat.dispose();
    this.glowMat.dispose();
    this.smokeTex.dispose();
    this.glowTex.dispose();
  }
}
