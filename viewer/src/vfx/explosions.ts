import * as THREE from "three";
import {
  ApplyForce,
  BatchedRenderer,
  Bezier,
  ColorOverLife,
  ColorRange,
  ConstantColor,
  ConstantValue,
  Gradient,
  IntervalValue,
  ParticleSystem,
  PiecewiseBezier,
  RenderMode,
  SizeOverLife,
  SphereEmitter,
  Vector3 as QuarksVector3,
  Vector4 as QuarksVector4,
} from "three.quarks";
import { enuPosToThree } from "../loaders/coords";
import type { FrameSample, SimEvent } from "../types";
import { createRadialParticleTexture } from "./trails";

interface ActiveFlash {
  light: THREE.PointLight;
  age: number;
  duration: number;
  peakIntensity: number;
}

interface ActiveTracer {
  line: THREE.Line;
  material: THREE.LineBasicMaterial;
  age: number;
  duration: number;
}

const EXPLOSION_EVENTS = new Set<string>([
  "DIRECT_IMPACT",
  "PROX_DETONATE",
  "CFIT",
  "ENTITY_DESTROYED",
]);

function toThreeVec(value: unknown): THREE.Vector3 | null {
  if (!Array.isArray(value) || value.length < 3) return null;
  const x = Number(value[0]);
  const y = Number(value[1]);
  const z = Number(value[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return null;
  }
  return enuPosToThree(x, y, z);
}

function eventId(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) ? value : null;
}

/**
 * Anchor an event to the point the audience should see the blast.
 *
 * `slot`/`other` are not consistent across event types: DIRECT_IMPACT logs the shooter in
 * `slot` and the target in `other`, while ENTITY_DESTROYED(due to BLAST) logs the victim in
 * `slot` and the blast source in `other`. A naive `slot ?? other` therefore puts strike
 * flashes on the attacker's last sample instead of on the structure that was hit. Explicit
 * sim-logged coordinates win; otherwise resolve per event/cause semantics.
 */
export function resolveBlastPosition(
  ev: SimEvent,
  sample: FrameSample,
): THREE.Vector3 | null {
  const explicit =
    toThreeVec(ev.pos) ??
    toThreeVec(ev.burst_pos) ??
    toThreeVec(ev.impact_pos) ??
    toThreeVec(ev.detonation_pos);
  if (explicit) return explicit;

  const slot = eventId(ev.slot);
  const other = eventId(ev.other);
  const destroyed = eventId(ev.entity_id);
  const posOf = (id: number | null): THREE.Vector3 | null =>
    id === null ? null : (sample.entities.get(id)?.posThree.clone() ?? null);

  if (ev.type === "DIRECT_IMPACT" || ev.type === "PROX_DETONATE") {
    // Shooter in `slot`, target in `other`: the burst belongs on the target.
    return posOf(other) ?? posOf(slot) ?? posOf(destroyed);
  }

  if (ev.cause === "BLAST") {
    // Victim in `slot`, blast source in `other`.
    return posOf(slot) ?? posOf(other) ?? posOf(destroyed);
  }

  if (ev.cause === "WARHEAD_DETONATION" || ev.cause === "PROX_DETONATE") {
    // Detonation against `other`; self-destructing effector is in `slot`.
    return posOf(other) ?? posOf(slot) ?? posOf(destroyed);
  }

  return posOf(slot) ?? posOf(other) ?? posOf(destroyed);
}

export class ExplosionVfxManager {
  readonly batchedRenderer: BatchedRenderer;
  readonly vfxGroup = new THREE.Group();

  private scene: THREE.Scene;
  private fireTex: THREE.Texture;
  private smokeTex: THREE.Texture;
  private fireMat: THREE.MeshBasicMaterial;
  private smokeMat: THREE.MeshBasicMaterial;

  private activeSystems: Set<ParticleSystem> = new Set();
  private lightPool: ActiveFlash[] = [];
  private tracers: ActiveTracer[] = [];
  private recentEntityBlastTime = new Map<number, number>();
  private lastT: number | null = null;

  constructor(scene: THREE.Scene, sharedBatchedRenderer?: BatchedRenderer) {
    this.scene = scene;
    this.batchedRenderer = sharedBatchedRenderer ?? new BatchedRenderer();
    this.vfxGroup.name = "vfx_explosions_group";
    scene.add(this.vfxGroup);
    if (!this.batchedRenderer.parent) {
      scene.add(this.batchedRenderer);
    }

    this.fireTex = createRadialParticleTexture(
      "rgba(255,255,240,1)",
      "rgba(255,140,30,0.75)",
      "rgba(180,30,0,0)",
    );
    this.smokeTex = createRadialParticleTexture(
      "rgba(60,58,56,0.92)",
      "rgba(42,42,44,0.55)",
      "rgba(25,25,28,0)",
    );

    this.fireMat = new THREE.MeshBasicMaterial({
      map: this.fireTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.smokeMat = new THREE.MeshBasicMaterial({
      map: this.smokeTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });

    // Pre-allocate fixed PointLight pool to avoid WebGL shader recompilations mid-flight
    for (let i = 0; i < 6; i++) {
      const light = new THREE.PointLight(0xff9d3b, 0, 500, 1.5);
      light.position.set(0, -5000, 0);
      scene.add(light);
      this.lightPool.push({
        light,
        age: 1,
        duration: 0.4,
        peakIntensity: 0,
      });
    }
  }

  private triggerLightFlash(pos: THREE.Vector3, colorHex: number, peakIntensity: number, duration: number): void {
    // Pick inactive or oldest light slot
    let best = this.lightPool[0]!;
    for (const slot of this.lightPool) {
      if (slot.age >= slot.duration) {
        best = slot;
        break;
      }
      if (slot.age / slot.duration > best.age / best.duration) {
        best = slot;
      }
    }
    best.light.position.copy(pos);
    best.light.color.setHex(colorHex);
    best.light.intensity = peakIntensity;
    best.peakIntensity = peakIntensity;
    best.duration = duration;
    best.age = 0;
  }

  private spawnSystem(ps: ParticleSystem, pos: THREE.Vector3): void {
    ps.emitter.position.copy(pos);
    ps.emitter.updateMatrixWorld(true);
    this.vfxGroup.add(ps.emitter);
    this.batchedRenderer.addSystem(ps);
    this.activeSystems.add(ps);
    ps.addEventListener("destroy", () => {
      this.activeSystems.delete(ps);
    });
  }

  spawnShoradAirburst(pos: THREE.Vector3, coneRadius: number, muzzlePos?: THREE.Vector3): void {
    const rad = Math.max(3, Math.min(18, coneRadius));

    // Hot tungsten spark & airburst flash
    const flash = new ParticleSystem({
      duration: 0.9,
      looping: false,
      autoDestroy: true,
      worldSpace: true,
      startLife: new IntervalValue(0.25, 0.55),
      startSpeed: new IntervalValue(24, 65),
      startSize: new IntervalValue(4.5, 9.0),
      startColor: new ColorRange(
        new QuarksVector4(1.0, 0.94, 0.72, 1.0),
        new QuarksVector4(1.0, 0.55, 0.12, 0.95),
      ),
      emissionOverTime: new ConstantValue(0),
      emissionBursts: [
        {
          time: 0,
          count: new ConstantValue(26),
          cycle: 1,
          interval: 0,
          probability: 1,
        },
      ],
      shape: new SphereEmitter({ radius: rad * 0.45 }),
      material: this.fireMat,
      renderMode: RenderMode.BillBoard,
      renderOrder: 8,
      behaviors: [
        new SizeOverLife(
          new PiecewiseBezier([[new Bezier(0.8, 1.4, 0.7, 0.05), 0]]),
        ),
        new ColorOverLife(
          new Gradient(
            [
              [new QuarksVector3(1.0, 0.95, 0.75), 0.0],
              [new QuarksVector3(1.0, 0.45, 0.1), 0.5],
              [new QuarksVector3(0.3, 0.12, 0.05), 1.0],
            ],
            [
              [1.0, 0.0],
              [0.0, 1.0],
            ],
          ),
        ),
      ],
    });

    // Flak smoke puff
    const flak = new ParticleSystem({
      duration: 1.6,
      looping: false,
      autoDestroy: true,
      worldSpace: true,
      startLife: new IntervalValue(0.9, 1.5),
      startSpeed: new IntervalValue(5, 16),
      startSize: new IntervalValue(8.0, 14.0),
      startColor: new ConstantColor(new QuarksVector4(0.28, 0.28, 0.3, 0.8)),
      emissionOverTime: new ConstantValue(0),
      emissionBursts: [
        {
          time: 0,
          count: new ConstantValue(16),
          cycle: 1,
          interval: 0,
          probability: 1,
        },
      ],
      shape: new SphereEmitter({ radius: rad * 0.65 }),
      material: this.smokeMat,
      renderMode: RenderMode.BillBoard,
      renderOrder: 6,
      behaviors: [
        new SizeOverLife(
          new PiecewiseBezier([[new Bezier(0.7, 1.5, 2.1, 2.5), 0]]),
        ),
        new ColorOverLife(
          new Gradient(
            [
              [new QuarksVector3(0.32, 0.31, 0.3), 0.0],
              [new QuarksVector3(0.2, 0.21, 0.23), 1.0],
            ],
            [
              [0.78, 0.0],
              [0.32, 0.5],
              [0.0, 1.0],
            ],
          ),
        ),
      ],
    });

    this.spawnSystem(flash, pos);
    this.spawnSystem(flak, pos);
    this.triggerLightFlash(pos, 0xffb347, 5200, 0.28);

    if (muzzlePos) {
      const geo = new THREE.BufferGeometry().setFromPoints([
        muzzlePos.clone().add(new THREE.Vector3(0, 8, 0)),
        pos.clone(),
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: 0xfbbf24,
        transparent: true,
        opacity: 0.9,
      });
      const line = new THREE.Line(geo, mat);
      this.scene.add(line);
      this.tracers.push({
        line,
        material: mat,
        age: 0,
        duration: 0.22,
      });
    }
  }

  spawnExplosion(pos: THREE.Vector3, scale = 1.0): void {
    // Stage 1: Fireball core
    const fireball = new ParticleSystem({
      duration: 1.1,
      looping: false,
      autoDestroy: true,
      worldSpace: true,
      startLife: new IntervalValue(0.35, 0.72),
      startSpeed: new IntervalValue(14 * scale, 48 * scale),
      startSize: new IntervalValue(9 * scale, 18 * scale),
      startColor: new ColorRange(
        new QuarksVector4(1.0, 0.95, 0.78, 1.0),
        new QuarksVector4(1.0, 0.45, 0.1, 1.0),
      ),
      emissionOverTime: new ConstantValue(0),
      emissionBursts: [
        {
          time: 0,
          count: new ConstantValue(38),
          cycle: 1,
          interval: 0,
          probability: 1,
        },
      ],
      shape: new SphereEmitter({ radius: 3.0 * scale }),
      material: this.fireMat,
      renderMode: RenderMode.BillBoard,
      renderOrder: 9,
      behaviors: [
        new SizeOverLife(
          new PiecewiseBezier([[new Bezier(0.6, 1.65, 1.85, 0.4), 0]]),
        ),
        new ColorOverLife(
          new Gradient(
            [
              [new QuarksVector3(1.0, 0.96, 0.8), 0.0],
              [new QuarksVector3(1.0, 0.48, 0.08), 0.4],
              [new QuarksVector3(0.45, 0.12, 0.04), 1.0],
            ],
            [
              [1.0, 0.0],
              [0.85, 0.35],
              [0.0, 1.0],
            ],
          ),
        ),
      ],
    });

    // Stage 2: Rising dark smoke & debris plume
    const smoke = new ParticleSystem({
      duration: 2.4,
      looping: false,
      autoDestroy: true,
      worldSpace: true,
      startLife: new IntervalValue(1.3, 2.2),
      startSpeed: new IntervalValue(8 * scale, 26 * scale),
      startSize: new IntervalValue(10 * scale, 18 * scale),
      startColor: new ConstantColor(new QuarksVector4(0.22, 0.21, 0.2, 0.88)),
      emissionOverTime: new ConstantValue(0),
      emissionBursts: [
        {
          time: 0.05,
          count: new ConstantValue(28),
          cycle: 1,
          interval: 0,
          probability: 1,
        },
      ],
      shape: new SphereEmitter({ radius: 4.5 * scale }),
      material: this.smokeMat,
      renderMode: RenderMode.BillBoard,
      renderOrder: 7,
      behaviors: [
        new ApplyForce(new QuarksVector3(0, 1, 0), new ConstantValue(14)),
        new SizeOverLife(
          new PiecewiseBezier([[new Bezier(0.6, 1.4, 2.2, 2.8), 0]]),
        ),
        new ColorOverLife(
          new Gradient(
            [
              [new QuarksVector3(0.32, 0.24, 0.18), 0.0],
              [new QuarksVector3(0.16, 0.16, 0.18), 0.4],
              [new QuarksVector3(0.22, 0.22, 0.24), 1.0],
            ],
            [
              [0.88, 0.0],
              [0.55, 0.45],
              [0.0, 1.0],
            ],
          ),
        ),
      ],
    });

    this.spawnSystem(fireball, pos);
    this.spawnSystem(smoke, pos);
    this.triggerLightFlash(pos, 0xff8c2b, 9500 * scale, 0.48);
  }

  private resolveEventPos(ev: SimEvent, sample: FrameSample): THREE.Vector3 | null {
    return resolveBlastPosition(ev, sample);
  }

  reset(): void {
    for (const ps of Array.from(this.activeSystems)) {
      ps.dispose();
    }
    this.activeSystems.clear();
    for (const slot of this.lightPool) {
      slot.light.intensity = 0;
      slot.age = slot.duration;
    }
    for (const tr of this.tracers) {
      this.scene.remove(tr.line);
      tr.line.geometry.dispose();
      tr.material.dispose();
    }
    this.tracers.length = 0;
    this.recentEntityBlastTime.clear();
    this.lastT = null;
  }

  update(sample: FrameSample): void {
    const isBackwardJump =
      this.lastT !== null &&
      (sample.t < this.lastT - 1e-4 ||
        (sample.dt === 0 && Math.abs(sample.t - this.lastT) > 0.35));
    if (isBackwardJump) {
      this.reset();
    }
    this.lastT = sample.t;

    // Trigger VFX for newly emitted events
    for (const ev of sample.recentEvents) {
      if (ev.type === "SHORAD_BURST") {
        const burstPos = this.resolveEventPos(ev, sample);
        if (burstPos) {
          const muzzle =
            ev.slot !== undefined && ev.slot !== null
              ? sample.entities.get(ev.slot)?.posThree
              : undefined;
          this.spawnShoradAirburst(
            burstPos,
            Number(ev.cone_radius_m ?? 6),
            muzzle,
          );
        }
      } else if (EXPLOSION_EVENTS.has(ev.type)) {
        const keySlot = ev.slot ?? ev.other ?? -1;
        const prevBlast = this.recentEntityBlastTime.get(keySlot);
        if (prevBlast !== undefined && Math.abs(ev.t - prevBlast) < 0.18) {
          continue;
        }
        const pos = this.resolveEventPos(ev, sample);
        if (pos) {
          this.recentEntityBlastTime.set(keySlot, ev.t);
          const isStatic =
            keySlot >= 0 &&
            sample.entities.get(keySlot)?.manifest.platform_type === "STATIC_SITE";
          this.spawnExplosion(pos, isStatic ? 1.55 : 1.0);
        }
      }
    }

    // Decay pooled point lights and tracer lines when dt > 0
    const dt = Number.isFinite(sample.dt) && sample.dt > 0 ? Math.min(sample.dt, 0.1) : 0;
    if (dt > 0) {
      for (const slot of this.lightPool) {
        if (slot.age < slot.duration) {
          slot.age += dt;
          const k = Math.max(0, 1 - slot.age / slot.duration);
          slot.light.intensity = slot.peakIntensity * k * k;
        } else {
          slot.light.intensity = 0;
        }
      }

      for (let i = this.tracers.length - 1; i >= 0; i--) {
        const tr = this.tracers[i]!;
        tr.age += dt;
        if (tr.age >= tr.duration) {
          this.scene.remove(tr.line);
          tr.line.geometry.dispose();
          tr.material.dispose();
          this.tracers.splice(i, 1);
        } else {
          tr.material.opacity = 0.9 * (1 - tr.age / tr.duration);
        }
      }
    }
  }

  dispose(): void {
    this.reset();
    for (const slot of this.lightPool) {
      this.scene.remove(slot.light);
    }
    this.lightPool.length = 0;
    this.fireMat.dispose();
    this.smokeMat.dispose();
    this.fireTex.dispose();
    this.smokeTex.dispose();
  }
}
