import * as THREE from "three";
import {
  ApplyForce,
  BatchedRenderer,
  Bezier,
  ColorOverLife,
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
import type { BaseStructure } from "../world/baseMeshes";
import { createRadialParticleTexture } from "./trails";

interface ActiveStructureFx {
  mode: "fire" | "smolder";
  systems: ParticleSystem[];
  obj: THREE.Object3D;
}

/**
 * Persistent fire / smoke columns over damaged installation structures.
 *
 * Ported from the main-branch `vfx/effects.ts::structureFx`, but kept separate from the
 * v2 explosion manager so event-driven blasts and long-lived structure fires share the
 * same shared `three.quarks` BatchedRenderer without stepping on each other.
 */
export class StructureFireManager {
  private readonly fx = new Map<string, ActiveStructureFx>();
  private readonly fireLights: THREE.PointLight[] = [];
  private readonly fireMat: THREE.MeshBasicMaterial;
  private readonly smokeMat: THREE.MeshBasicMaterial;

  constructor(
    private readonly scene: THREE.Scene,
    private readonly batch: BatchedRenderer,
  ) {
    const fireTex = createRadialParticleTexture(
      "rgba(255,255,235,1)",
      "rgba(255,155,45,0.8)",
      "rgba(190,40,0,0)",
    );
    const smokeTex = createRadialParticleTexture(
      "rgba(70,68,64,0.9)",
      "rgba(45,44,46,0.5)",
      "rgba(24,24,27,0)",
    );
    this.fireMat = new THREE.MeshBasicMaterial({
      map: fireTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.smokeMat = new THREE.MeshBasicMaterial({
      map: smokeTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });
  }

  update(
    burning: BaseStructure[],
    smoldering: BaseStructure[],
    top: (st: BaseStructure, out?: THREE.Vector3) => THREE.Vector3,
    t: number,
  ): void {
    const live = new Set<string>();
    const pos = new THREE.Vector3();

    for (const st of burning) {
      const key = `b${st.info.id}`;
      live.add(key);
      this.ensure(key, "fire", top(st, pos), Math.max(st.info.L, st.info.W));
    }
    for (const st of smoldering) {
      const key = `b${st.info.id}`;
      live.add(key);
      this.ensure(key, "smolder", top(st, pos), Math.max(st.info.L, st.info.W));
    }

    for (const [key, entry] of this.fx) {
      if (!live.has(key)) {
        this.stop(entry);
        this.fx.delete(key);
      }
    }

    // Up to two flickering fire lights, deterministic from playback time.
    const burningEntries = [...this.fx.entries()].filter(
      ([, e]) => e.mode === "fire",
    );
    for (let i = 0; i < 2; i++) {
      let light = this.fireLights[i];
      if (!light) {
        light = new THREE.PointLight(0xff8a3a, 0, 260, 1.4);
        this.scene.add(light);
        this.fireLights[i] = light;
      }
      const entry = burningEntries[i];
      if (!entry) {
        light.intensity = 0;
        continue;
      }
      const st = entry[1];
      st.obj.getWorldPosition(pos);
      light.position.copy(pos).add(new THREE.Vector3(0, 6, 0));
      light.intensity =
        2200 * (0.8 + 0.2 * Math.sin(t * 23 + i) * Math.sin(t * 7.3 + 2 * i));
    }
  }

  private ensure(
    key: string,
    mode: "fire" | "smolder",
    position: THREE.Vector3,
    size: number,
  ): void {
    const existing = this.fx.get(key);
    if (existing?.mode === mode) return;
    if (existing) {
      this.stop(existing);
      this.fx.delete(key);
    }

    const obj = new THREE.Object3D();
    obj.position.copy(position);
    this.scene.add(obj);
    const k = Math.min(3.5, Math.max(1.0, size / 10));
    const systems: ParticleSystem[] = [];

    if (mode === "fire") {
      systems.push(
        new ParticleSystem({
          duration: 1,
          looping: true,
          worldSpace: true,
          startLife: new IntervalValue(0.6, 1.4),
          startSpeed: new IntervalValue(3 * k, 8 * k),
          startSize: new IntervalValue(7 * k, 14 * k),
          startColor: new ConstantColor(
            new QuarksVector4(1, 0.55, 0.18, 0.95),
          ),
          emissionOverTime: new ConstantValue(60),
          shape: new SphereEmitter({ radius: 3 * k, thickness: 1 }),
          material: this.fireMat,
          renderMode: RenderMode.BillBoard,
          renderOrder: 9,
          behaviors: [
            new SizeOverLife(
              new PiecewiseBezier([[new Bezier(0.8, 1.0, 1.0, 0.2), 0]]),
            ),
            new ColorOverLife(
              new Gradient(
                [
                  [new QuarksVector3(1, 0.85, 0.5), 0],
                  [new QuarksVector3(1, 0.4, 0.1), 0.5],
                  [new QuarksVector3(0.5, 0.1, 0.03), 1],
                ],
                [
                  [1, 0],
                  [0.8, 0.5],
                  [0, 1],
                ],
              ),
            ),
            new ApplyForce(new QuarksVector3(0, 1, 0), new ConstantValue(6)),
          ],
        }),
      );
    }

    systems.push(
      new ParticleSystem({
        duration: 1,
        looping: true,
        worldSpace: true,
        startLife: new IntervalValue(8, 14),
        startSpeed: new IntervalValue(2, 5),
        startSize: new IntervalValue(14 * k, 24 * k),
        startColor: new ConstantColor(
          mode === "fire"
            ? new QuarksVector4(0.09, 0.085, 0.08, 0.6)
            : new QuarksVector4(0.3, 0.29, 0.28, 0.45),
        ),
        emissionOverTime: new ConstantValue(mode === "fire" ? 12 : 4),
        shape: new SphereEmitter({ radius: 3 * k, thickness: 1 }),
        material: this.smokeMat,
        renderMode: RenderMode.BillBoard,
        renderOrder: 7,
        behaviors: [
          new SizeOverLife(
            new PiecewiseBezier([[new Bezier(0.5, 1.6, 2.6, 3.2), 0]]),
          ),
          new ColorOverLife(
            new Gradient(
              [
                [new QuarksVector3(0.28, 0.24, 0.2), 0],
                [new QuarksVector3(0.14, 0.14, 0.16), 0.45],
                [new QuarksVector3(0.24, 0.24, 0.26), 1],
              ],
              [
                [0.7, 0],
                [0.45, 0.4],
                [0, 1],
              ],
            ),
          ),
          new ApplyForce(
            new QuarksVector3(0.3, 1, -0.08).normalize(),
            new ConstantValue(mode === "fire" ? 7 : 3),
          ),
        ],
      }),
    );

    for (const system of systems) {
      obj.add(system.emitter);
      this.batch.addSystem(system);
    }
    this.fx.set(key, { mode, systems, obj });
  }

  private stop(entry: ActiveStructureFx): void {
    for (const system of entry.systems) {
      try {
        system.dispose();
      } catch {
        /* already destroyed */
      }
    }
    this.scene.remove(entry.obj);
  }

  dispose(): void {
    for (const entry of this.fx.values()) this.stop(entry);
    this.fx.clear();
    for (const light of this.fireLights) this.scene.remove(light);
    this.fireLights.length = 0;
    this.fireMat.dispose();
    this.smokeMat.dispose();
  }
}
