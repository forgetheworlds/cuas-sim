import { describe, it, expect } from 'vitest';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import * as THREE from 'three';
import { loadReplay } from '../src/loaders/replay';
import { Sampler } from '../src/world/sampler';
import { enuQuatToThree, enuToThree } from '../src/loaders/coords';

const RUNS = path.resolve(import.meta.dirname, '../../runs/m2_gauntlet/replays');
const fetcherFor = (d: string) => async (n: string) => { const b = await readFile(path.join(RUNS, d, n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; };

for (const run of ['gen01', 'champion']) {
  describe(`replay ${run}`, async () => {
    const r = await loadReplay(run, fetcherFor(run));
    it('decodes a dense 50 Hz (t, entity) grid that matches the sidecar manifest', () => {
      expect(r.frames.dt).toBeCloseTo(0.02, 6);
      expect(r.frames.nSteps).toBe(6000);
      expect(r.frames.ids).toEqual(r.entities.map((e) => e.slot));
      expect(r.heightmap.length).toBe(r.terrain.nx * r.terrain.ny);
    });
    it('aircraft noses (glTF +Z through R_3js) point along the velocity vector, never inverted', () => {
      const F = r.frames, q = new THREE.Quaternion(), fwd = new THREE.Vector3(), up = new THREE.Vector3(), v = new THREE.Vector3();
      const errs: number[] = [];
      for (let s = 0; s < F.nSteps; s += 5) for (let e = 0; e < F.nEnt; e++) {
        const k = s * F.nEnt + e, ent = r.entities[e];
        if (!F.alive[k] || ent.platform_type === 'STATIC') continue;
        enuToThree(F.vel[k * 3], F.vel[k * 3 + 1], F.vel[k * 3 + 2], v);
        if (v.length() < 15) continue;
        enuQuatToThree(F.quat[k * 4], F.quat[k * 4 + 1], F.quat[k * 4 + 2], F.quat[k * 4 + 3], q);
        fwd.set(0, 0, 1).applyQuaternion(q);
        up.set(0, 1, 0).applyQuaternion(q);
        if (ent.platform_type === 'QUAD') continue; // quads fly with body tilt, not nose-on-velocity
        errs.push(THREE.MathUtils.radToDeg(fwd.angleTo(v.normalize())));
        expect(up.y).toBeGreaterThan(0); // not inverted
      }
      errs.sort((a, b) => a - b);
      const med = errs[Math.floor(errs.length / 2)], p95 = errs[Math.floor(errs.length * 0.95)];
      console.log(`${run}: nose-vs-velocity n=${errs.length} median=${med.toFixed(2)}deg p95=${p95.toFixed(2)}deg`);
      expect(errs.length).toBeGreaterThan(100);
      expect(med).toBeLessThan(5);
      expect(p95).toBeLessThan(20);
    });
    it('quads (display-corrected) tilt their thrust axis toward the direction of travel and are never inverted', () => {
      const S = new Sampler(r, true), q = new THREE.Quaternion(), up = new THREE.Vector3(), v = new THREE.Vector3();
      const dots: number[] = [];
      r.entities.forEach((ent, e) => {
        if (ent.platform_type !== 'QUAD') return;
        for (let t = r.frames.t0; t < 120; t += 0.5) {
          if (!S.alive(e, t)) continue;
          S.vel(e, t, v); v.y = 0; if (v.length() < 10) continue;
          S.quat(e, t, q); up.set(0, 1, 0).applyQuaternion(q);
          expect(up.y).toBeGreaterThan(0);
          dots.push(up.dot(v.normalize()));
        }
      });
      if (!dots.length) return; // gen01 has no quads
      dots.sort((a, b) => a - b);
      console.log(`${run}: quad thrust-axis . v_hat median=${dots[dots.length >> 1].toFixed(3)} n=${dots.length}`);
      expect(dots[dots.length >> 1]).toBeGreaterThan(0.2);
    });
  });
}
