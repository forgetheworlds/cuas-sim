/**
 * three.quarks VFX for Cinematic mode, all event-driven from events.jsonl:
 *  - velocity-aligned interceptor trails (RenderMode.Trail) + billowing smoke (emission over distance)
 *  - faint Red UAV trails
 *  - SHORAD tracers (StretchedBillBoard rounds muzzle -> burst point over t_tof) and airburst puffs + sparks
 *  - explosions: flash billboard + fireball + smoke + debris (debris spawn smoke via EmitSubParticleSystem sub-emitters)
 *    and a PointLight flash; persistent smoke columns over destroyed sites
 * Math.random is replaced by a seeded PRNG (util/rng.ts), so a given time sequence renders identically.
 */
import * as THREE from 'three';
import {
  BatchedRenderer, ParticleSystem, ConstantValue, IntervalValue, ConstantColor, ColorOverLife, Gradient, SizeOverLife,
  PiecewiseBezier, Bezier, SphereEmitter, PointEmitter, ConeEmitter, RenderMode, ApplyForce, EmitSubParticleSystem,
  Vector3 as QVector3, Vector4 as QVector4,
} from 'three.quarks';
import type { Sampler } from '../world/sampler';
import { shoradBurstPoint } from '../world/sampler';
import { enuToThree } from '../loaders/coords';

function softTex(kind: 'glow' | 'smoke'): THREE.Texture {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d')!;
  if (kind === 'glow') {
    const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.25, 'rgba(255,255,255,0.8)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  } else {
    // deterministic lumpy puff
    let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 26; i++) {
      const x = 64 + (rnd() - 0.5) * 50, y = 64 + (rnd() - 0.5) * 50, r = 18 + rnd() * 26;
      const gr = g.createRadialGradient(x, y, 0, x, y, r);
      gr.addColorStop(0, 'rgba(255,255,255,0.35)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = gr; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
    }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

// quarks.core ships its own math classes (structurally distinct from three's)
const v4 = (r: number, g: number, b: number, a: number) => new QVector4(r, g, b, a);
const v3 = (r: number, g: number, b: number) => new QVector3(r, g, b);
const fade = (a0 = 1) => new Gradient([[v3(1, 1, 1), 0], [v3(1, 1, 1), 1]], [[a0, 0], [a0 * 0.8, 0.3], [0, 1]]);
const grow = (a: number, b: number) => new PiecewiseBezier([[new Bezier(a, a + (b - a) * 0.6, b * 0.95, b), 0]]);
const burst = (n: number) => [{ time: 0, count: new ConstantValue(n), cycle: 1, interval: 0.01, probability: 1 }];

interface Trigger { t: number; kind: string; pos: THREE.Vector3; dir?: THREE.Vector3; speed?: number; life?: number; scale?: number; key: string }

export class Effects {
  batch = new BatchedRenderer();
  private glow = softTex('glow');
  private smoke = softTex('smoke');
  private matAdd: THREE.MeshBasicMaterial;
  private matSmoke: THREE.MeshBasicMaterial;
  private triggers: Trigger[] = [];
  private oneShots: ParticleSystem[] = [];
  private persistent = new Map<string, { sys: ParticleSystem[]; obj: THREE.Object3D }>();
  private lights: { light: THREE.PointLight; t0: number; peak: number }[] = [];
  private flashes: { spr: THREE.Sprite; t0: number; size: number; dur: number }[] = [];
  private prevT = -Infinity;
  private destroyedSites: { e: number; t: number }[] = [];

  constructor(private scene: THREE.Scene, private s: Sampler) {
    scene.add(this.batch);
    this.matAdd = new THREE.MeshBasicMaterial({ map: this.glow, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false });
    this.matSmoke = new THREE.MeshBasicMaterial({ map: this.smoke, transparent: true, depthWrite: false, color: 0xffffff });
    for (let i = 0; i < 3; i++) { const l = new THREE.PointLight(0xffaa55, 0, 900, 1.2); scene.add(l); this.lights.push({ light: l, t0: -1e9, peak: 0 }); }
    this.buildTriggers();
  }

  private buildTriggers() {
    const s = this.s, r = s.r, tr = this.triggers, seen = new Set<string>();
    const P = (p: [number, number, number]) => enuToThree(p[0], p[1], p[2]);
    for (const ev of r.events) {
      if (ev.type === 'SHORAD_BURST') {
        const se = s.idx(ev.entity_id), bp = shoradBurstPoint(s, ev); if (se < 0 || !bp) continue;
        const site = s.enu(se, ev.t), muzzle = P([site[0], site[1], site[2] + 7]), b = P(bp);
        const tof = ev.t_tof ?? 0.5;
        tr.push({ t: ev.t, kind: 'tracer', pos: muzzle, dir: b.clone().sub(muzzle).normalize(), speed: muzzle.distanceTo(b) / tof, life: tof, key: `tr${ev.t}` });
        tr.push({ t: ev.t + tof, kind: 'airburst', pos: b, key: `ab${ev.t}` });
      } else if (ev.type === 'INTERCEPTOR_LAUNCH') {
        const e = s.idx(ev.entity_id); if (e < 0) continue;
        tr.push({ t: ev.t, kind: 'launch', pos: s.pos(e, ev.t + 0.02), key: `la${ev.t}${e}` });
      } else if (ev.type === 'WARHEAD_DETONATION' || ev.type === 'DIRECT_IMPACT') {
        const p = ev.pos ? P(ev.pos) : s.pos(Math.max(0, s.idx(ev.entity_id)), ev.t);
        tr.push({ t: ev.t, kind: 'bigboom', pos: p, scale: 1.6, key: `wd${ev.entity_id}` }); seen.add(`die${ev.entity_id}`);
      } else if (ev.type === 'PROX_DETONATE' && ev.effector_id !== undefined && s.r.entities[s.idx(ev.effector_id)]?.platform_type === 'INTERCEPTOR') {
        const e = s.idx(ev.effector_id); if (e < 0) continue;
        tr.push({ t: ev.t, kind: 'boom', pos: s.pos(e, ev.t), scale: ev.killed ? 1.0 : 0.6, key: `px${ev.t}` });
        seen.add(`die${ev.effector_id}`);
      } else if (ev.type === 'SECONDARY_DETONATION' && ev.pos) {
        tr.push({ t: ev.t, kind: 'bigboom', pos: P(ev.pos), scale: 4.0, key: `sd${ev.structure_id}` });
      } else if (ev.type === 'CFIT') {
        const e = s.idx(ev.entity_id); if (e < 0) continue;
        tr.push({ t: ev.t, kind: 'boom', pos: s.pos(e, ev.t - 0.02), scale: 0.8, key: `cf${ev.entity_id}` }); seen.add(`die${ev.entity_id}`);
      }
    }
    for (const ev of r.events) if (ev.type === 'ENTITY_DESTROYED') {
      const e = s.idx(ev.entity_id); if (e < 0) continue;
      const ent = r.entities[e];
      if (ent.platform_type === 'STATIC') { this.destroyedSites.push({ e, t: ev.t }); continue; }
      if (seen.has(`die${ev.entity_id}`)) continue;
      tr.push({ t: ev.t, kind: 'boom', pos: s.pos(e, ev.t - 0.02), scale: 1.0, key: `de${ev.entity_id}` });
    }
    tr.sort((a, b) => a.t - b.t);
  }

  private add(sys: ParticleSystem, pos: THREE.Vector3, oneShot = true) {
    sys.emitter.position.copy(pos);
    this.scene.add(sys.emitter);
    this.batch.addSystem(sys);
    if (oneShot) this.oneShots.push(sys);
    return sys;
  }

  private fire(tg: Trigger) {
    const k = tg.scale ?? 1;
    if (tg.kind === 'tracer') {
      const sys = new ParticleSystem({
        duration: 0.35, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new ConstantValue(tg.life!), startSpeed: new ConstantValue(tg.speed!), startSize: new ConstantValue(1.6),
        startColor: new ConstantColor(v4(1, 0.75, 0.35, 1)), emissionOverTime: new ConstantValue(22),
        shape: new ConeEmitter({ radius: 0.3, angle: 0.004, thickness: 1 }), material: this.matAdd,
        renderMode: RenderMode.StretchedBillBoard, rendererEmitterSettings: { speedFactor: 0.045, lengthFactor: 1 },
      });
      sys.emitter.lookAt(tg.pos.clone().add(tg.dir!));
      this.add(sys, tg.pos);
      sys.emitter.lookAt(tg.pos.clone().add(tg.dir!));
    } else if (tg.kind === 'airburst') {
      this.add(new ParticleSystem({
        duration: 0.1, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(1.8, 3.2), startSpeed: new IntervalValue(2, 9), startSize: new IntervalValue(5, 9),
        startColor: new ConstantColor(v4(0.22, 0.22, 0.22, 0.85)), emissionOverTime: new ConstantValue(0), emissionBursts: burst(9),
        shape: new SphereEmitter({ radius: 5, thickness: 1 }), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.6, 2.2)), new ColorOverLife(fade(0.85))],
      }), tg.pos);
      this.add(new ParticleSystem({
        duration: 0.05, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(0.12, 0.3), startSpeed: new IntervalValue(40, 120), startSize: new IntervalValue(1.5, 3),
        startColor: new ConstantColor(v4(1, 0.85, 0.5, 1)), emissionOverTime: new ConstantValue(0), emissionBursts: burst(20),
        shape: new PointEmitter(), material: this.matAdd, renderMode: RenderMode.StretchedBillBoard,
        rendererEmitterSettings: { speedFactor: 0.03, lengthFactor: 1 },
      }), tg.pos);
      this.flash(tg.pos, 14, 0.12, tg.t, 0);
    } else if (tg.kind === 'launch') {
      this.add(new ParticleSystem({
        duration: 0.2, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(2.5, 4.5), startSpeed: new IntervalValue(4, 14), startSize: new IntervalValue(6, 12),
        startColor: new ConstantColor(v4(0.8, 0.78, 0.74, 0.7)), emissionOverTime: new ConstantValue(0), emissionBursts: burst(16),
        shape: new SphereEmitter({ radius: 3, thickness: 1 }), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.5, 2.5)), new ColorOverLife(fade(0.7))],
      }), tg.pos);
      this.flash(tg.pos, 18, 0.25, tg.t, 0.4);
    } else if (tg.kind === 'boom' || tg.kind === 'bigboom') {
      const big = tg.kind === 'bigboom';
      // fireball
      this.add(new ParticleSystem({
        duration: 0.15, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(0.5 * k, 1.1 * k), startSpeed: new IntervalValue(5 * k, 22 * k), startSize: new IntervalValue(9 * k, 18 * k),
        startColor: new ConstantColor(v4(1, 0.62, 0.25, 1)), emissionOverTime: new ConstantValue(0), emissionBursts: burst(big ? 26 : 16),
        shape: new SphereEmitter({ radius: 3 * k, thickness: 1 }), material: this.matAdd, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.4, 1.8)), new ColorOverLife(new Gradient([[v3(1, 0.9, 0.6), 0], [v3(1, 0.45, 0.12), 0.4], [v3(0.4, 0.1, 0.05), 1]], [[1, 0], [0.9, 0.35], [0, 1]]))],
      }), tg.pos);
      // smoke
      this.add(new ParticleSystem({
        duration: 0.6, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(4 * k, 8 * k), startSpeed: new IntervalValue(2, 10 * k), startSize: new IntervalValue(10 * k, 20 * k),
        startColor: new ConstantColor(v4(0.16, 0.15, 0.14, 0.8)), emissionOverTime: new ConstantValue(big ? 50 : 24),
        shape: new SphereEmitter({ radius: 4 * k, thickness: 1 }), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.5, 2.6)), new ColorOverLife(fade(0.8)), new ApplyForce(v3(0, 1, 0), new ConstantValue(3))],
      }), tg.pos);
      // debris sparks that each spawn a short smoke wisp (sub-emitter)
      const wisp = new ParticleSystem({
        duration: 1, looping: true, worldSpace: true, startLife: new IntervalValue(0.6, 1.2), startSpeed: new ConstantValue(0),
        startSize: new IntervalValue(1.5 * k, 3 * k), startColor: new ConstantColor(v4(0.3, 0.28, 0.26, 0.6)),
        emissionOverTime: new ConstantValue(30), shape: new PointEmitter(), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.5, 2)), new ColorOverLife(fade(0.6))], onlyUsedByOther: true,
      });
      const debris = new ParticleSystem({
        duration: 0.05, looping: false, autoDestroy: true, worldSpace: true,
        startLife: new IntervalValue(1.0, 2.2), startSpeed: new IntervalValue(25 * k, 70 * k), startSize: new IntervalValue(0.8, 1.6),
        startColor: new ConstantColor(v4(1, 0.8, 0.45, 1)), emissionOverTime: new ConstantValue(0), emissionBursts: burst(big ? 18 : 10),
        shape: new SphereEmitter({ radius: 1, thickness: 1 }), material: this.matAdd, renderMode: RenderMode.BillBoard,
        behaviors: [new ApplyForce(v3(0, -1, 0), new ConstantValue(9.8))],
      });
      this.add(wisp, tg.pos);
      debris.addBehavior(new EmitSubParticleSystem(debris, true, wisp.emitter, 0 as any, 1));
      this.add(debris, tg.pos);
      this.flash(tg.pos, big ? 120 : 55 * k, big ? 0.45 : 0.3, tg.t, big ? 1 : 0.6);
    }
  }

  private flash(pos: THREE.Vector3, size: number, dur: number, t0: number, light: number) {
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.glow, color: 0xffd9a0, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false }));
    spr.position.copy(pos); spr.scale.setScalar(size); this.scene.add(spr);
    this.flashes.push({ spr, t0, size, dur });
    if (light > 0) {
      const L = this.lights.reduce((a, b) => (a.t0 < b.t0 ? a : b));
      L.light.position.copy(pos).add(new THREE.Vector3(0, 15, 0)); L.t0 = t0; L.peak = 4.0e3 * light;
    }
  }

  /** Persistent per-entity trails (interceptor smoke + exhaust trail, faint Red UAV trail). */
  private trail(key: string, kind: 'ix' | 'red'): { sys: ParticleSystem[]; obj: THREE.Object3D } {
    let p = this.persistent.get(key);
    if (p) return p;
    const obj = new THREE.Object3D(); this.scene.add(obj);
    const sys: ParticleSystem[] = [];
    if (kind === 'ix') {
      sys.push(new ParticleSystem({
        duration: 1, looping: true, worldSpace: true, startLife: new IntervalValue(3.5, 6), startSpeed: new IntervalValue(0, 2),
        startSize: new IntervalValue(3, 5), startColor: new ConstantColor(v4(0.92, 0.92, 0.9, 0.55)), emissionOverTime: new ConstantValue(0),
        emissionOverDistance: new ConstantValue(0.35), shape: new PointEmitter(), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.6, 3.0)), new ColorOverLife(fade(0.55))],
      }));
      sys.push(new ParticleSystem({
        duration: 1, looping: true, worldSpace: true, startLife: new ConstantValue(0.5), startSpeed: new ConstantValue(0),
        startSize: new ConstantValue(2.2), startColor: new ConstantColor(v4(1, 0.85, 0.55, 1)), emissionOverTime: new ConstantValue(0),
        emissionBursts: burst(1), shape: new PointEmitter(), material: this.matAdd, renderMode: RenderMode.Trail,
        rendererEmitterSettings: { startLength: new ConstantValue(28), followLocalOrigin: true },
        behaviors: [new ColorOverLife(new Gradient([[v3(1, 1, 1), 0], [v3(1, 0.6, 0.3), 1]], [[1, 0], [0, 1]]))],
      }));
    } else {
      sys.push(new ParticleSystem({
        duration: 1, looping: true, worldSpace: true, startLife: new ConstantValue(2.5), startSpeed: new ConstantValue(0),
        startSize: new ConstantValue(1.2), startColor: new ConstantColor(v4(1, 1, 1, 0.35)), emissionOverTime: new ConstantValue(0),
        emissionOverDistance: new ConstantValue(0.25), shape: new PointEmitter(), material: this.matSmoke, renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(1, 4)), new ColorOverLife(fade(0.35))],
      }));
    }
    for (const x of sys) { obj.add(x.emitter); this.batch.addSystem(x); }
    p = { sys, obj }; this.persistent.set(key, p);
    return p;
  }

  private siteSmoke(e: number) {
    const key = `site${e}`; if (this.persistent.has(key)) return;
    const obj = new THREE.Object3D(); obj.position.copy(this.s.pos(e, 0)).add(new THREE.Vector3(0, 4, 0)); this.scene.add(obj);
    const sys = new ParticleSystem({
      duration: 1, looping: true, worldSpace: true, startLife: new IntervalValue(6, 10), startSpeed: new IntervalValue(1, 4),
      startSize: new IntervalValue(8, 14), startColor: new ConstantColor(v4(0.12, 0.11, 0.1, 0.7)), emissionOverTime: new ConstantValue(6),
      shape: new SphereEmitter({ radius: 4, thickness: 1 }), material: this.matSmoke, renderMode: RenderMode.BillBoard,
      behaviors: [new SizeOverLife(grow(0.5, 3.5)), new ColorOverLife(fade(0.7)), new ApplyForce(v3(0.35, 1, -0.1).normalize(), new ConstantValue(4))],
    });
    obj.add(sys.emitter); this.batch.addSystem(sys);
    this.persistent.set(key, { sys: [sys], obj });
  }

  /** M5 installation fire / smoke (driven by world/base.ts state): looping flames + black smoke, or smoulder. */
  private sfx = new Map<string, { mode: string; sys: ParticleSystem[]; obj: THREE.Object3D }>();
  private fireLights: THREE.PointLight[] = [];
  structureFx(key: string, pos: THREE.Vector3, size: number, mode: 'fire' | 'smolder', t: number) {
    let e = this.sfx.get(key);
    if (e && e.mode !== mode) { this.stopSfx(e); this.sfx.delete(key); e = undefined; }
    if (!e) {
      const obj = new THREE.Object3D(); obj.position.copy(pos); this.scene.add(obj);
      const k = Math.min(3.5, Math.max(1.0, size / 10)), sys: ParticleSystem[] = [];
      if (mode === 'fire') {
        sys.push(new ParticleSystem({
          duration: 1, looping: true, worldSpace: true, startLife: new IntervalValue(0.6, 1.4), startSpeed: new IntervalValue(3 * k, 8 * k),
          startSize: new IntervalValue(7 * k, 14 * k), startColor: new ConstantColor(v4(1, 0.55, 0.18, 0.95)), emissionOverTime: new ConstantValue(60),
          shape: new SphereEmitter({ radius: 3 * k, thickness: 1 }), material: this.matAdd, renderMode: RenderMode.BillBoard,
          behaviors: [new SizeOverLife(grow(0.8, 0.2)), new ColorOverLife(new Gradient([[v3(1, 0.85, 0.5), 0], [v3(1, 0.4, 0.1), 0.5], [v3(0.5, 0.1, 0.03), 1]], [[1, 0], [0.8, 0.5], [0, 1]])), new ApplyForce(v3(0, 1, 0), new ConstantValue(6))],
        }));
      }
      sys.push(new ParticleSystem({
        duration: 1, looping: true, worldSpace: true, startLife: new IntervalValue(8, 14), startSpeed: new IntervalValue(2, 5),
        startSize: new IntervalValue(14 * k, 24 * k), startColor: new ConstantColor(mode === 'fire' ? v4(0.09, 0.085, 0.08, 0.6) : v4(0.3, 0.29, 0.28, 0.45)),
        emissionOverTime: new ConstantValue(mode === 'fire' ? 12 : 4), shape: new SphereEmitter({ radius: 3 * k, thickness: 1 }), material: this.matSmoke,
        renderMode: RenderMode.BillBoard,
        behaviors: [new SizeOverLife(grow(0.5, 3.2)), new ColorOverLife(fade(0.6)), new ApplyForce(v3(0.3, 1, -0.08).normalize(), new ConstantValue(mode === 'fire' ? 7 : 3))],
      }));
      for (const x of sys) { obj.add(x.emitter); this.batch.addSystem(x); }
      e = { mode, sys, obj }; this.sfx.set(key, e);
    }
    if (mode === 'fire') {
      // up to 2 flickering fire lights (deterministic flicker from t)
      const i = [...this.sfx.entries()].filter(([, v]) => v.mode === 'fire').findIndex(([k]) => k === key);
      if (i >= 0 && i < 2) {
        while (this.fireLights.length <= i) { const L = new THREE.PointLight(0xff8a3a, 0, 260, 1.4); this.scene.add(L); this.fireLights.push(L); }
        const L = this.fireLights[i]; L.position.copy(pos).add(new THREE.Vector3(0, 6, 0));
        L.intensity = 2200 * (0.8 + 0.2 * Math.sin(t * 23 + i) * Math.sin(t * 7.3 + 2 * i));
      }
    }
  }
  structureFxRetain(live: Set<string>) {
    for (const [k, e] of this.sfx) if (!live.has(k)) { this.stopSfx(e); this.sfx.delete(k); }
    const nFire = [...this.sfx.values()].filter((v) => v.mode === 'fire').length;
    this.fireLights.forEach((L, i) => { if (i >= nFire) L.intensity = 0; });
  }
  private stopSfx(e: { sys: ParticleSystem[]; obj: THREE.Object3D }) {
    for (const x of e.sys) { try { x.dispose(); } catch { /* already gone */ } }
    this.scene.remove(e.obj);
  }

  reset() {
    for (const e of this.sfx.values()) this.stopSfx(e);
    this.sfx.clear();
    for (const s of this.oneShots) { try { s.dispose(); } catch { /* already destroyed */ } }
    this.oneShots = [];
    for (const [, p] of this.persistent) { for (const s of p.sys) { try { s.dispose(); } catch { /* */ } } this.scene.remove(p.obj); }
    this.persistent.clear();
    for (const f of this.flashes) this.scene.remove(f.spr);
    this.flashes = [];
  }

  update(t: number, dt: number, jumped: boolean) {
    const s = this.s, r = s.r;
    if (jumped) { this.reset(); this.prevT = t - 1e-6; }
    // trigger events crossed in (prevT, t]
    if (t > this.prevT) for (const tg of this.triggers) { if (tg.t > this.prevT && tg.t <= t) this.fire(tg); if (tg.t > t) break; }
    this.prevT = t;
    // persistent trails follow their entity
    r.entities.forEach((ent, e) => {
      const flying = ent.platform_type === 'INTERCEPTOR' ? s.alive(e, t) && (s.mode(e, t) === 4 || s.mode(e, t) === 5) : ent.team === 'RED' && s.alive(e, t);
      const key = `${ent.platform_type === 'INTERCEPTOR' ? 'ix' : 'red'}${e}`;
      if (!flying) { const p = this.persistent.get(key); if (p) for (const x of p.sys) { x.emissionOverDistance = new ConstantValue(0); x.emissionOverTime = new ConstantValue(0); } return; }
      const p = this.trail(key, ent.platform_type === 'INTERCEPTOR' ? 'ix' : 'red');
      s.pos(e, t, p.obj.position);
    });
    for (const d of this.destroyedSites) if (t >= d.t) this.siteSmoke(d.e);
    // flashes + lights
    this.flashes = this.flashes.filter((f) => {
      const a = (t - f.t0) / f.dur;
      if (a > 1 || a < 0) { this.scene.remove(f.spr); f.spr.material.dispose(); return false; }
      f.spr.material.opacity = 1 - a; f.spr.scale.setScalar(f.size * (0.6 + 0.8 * a)); return true;
    });
    for (const L of this.lights) { const age = t - L.t0; L.light.intensity = age >= 0 && age < 2 ? L.peak * Math.exp(-age * 5) : 0; }
    if (dt > 0) this.batch.update(dt);
  }
}
