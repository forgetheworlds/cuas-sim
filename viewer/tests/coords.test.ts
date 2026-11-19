import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { B, R_GLTF_ALIGN, det3, apply3, enuToThree, threeToEnu, rpyToMatEnu, enuRotToThree, enuQuatToThree, mat3ToThree, mul3, transpose3, type Mat3 } from '../src/loaders/coords';

const close = (a: number[], b: number[], eps = 1e-9) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 9));
const GLTF_FWD: [number, number, number] = [0, 0, 1];
const GLTF_UP: [number, number, number] = [0, 1, 0];
const GLTF_LEFT: [number, number, number] = [1, 0, 0];

// Reference: yaw/pitch/roll -> ENU quaternion identical to cuas_sim.core.coords.rpy_to_quat
function rpyToQuatEnu(r: number, p: number, y: number): [number, number, number, number] {
  const hr = r / 2, hp = -p / 2, hy = y / 2;
  const cr = Math.cos(hr), sr = Math.sin(hr), cp = Math.cos(hp), sp = Math.sin(hp), cy = Math.cos(hy), sy = Math.sin(hy);
  return [cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * cr + sy * sp * sr];
}

describe('basis B (SPEC §2.4)', () => {
  it('is a proper rotation: det(B) = +1 and B B^T = I', () => {
    expect(det3(B)).toBe(1);
    close(mul3(B, transpose3(B)), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect(det3(R_GLTF_ALIGN)).toBe(1);
  });
  it('maps ENU East -> +X, North -> -Z, Up -> +Y', () => {
    close(apply3(B, [1, 0, 0]), [1, 0, 0]);
    close(apply3(B, [0, 1, 0]), [0, 0, -1]);
    close(apply3(B, [0, 0, 1]), [0, 1, 0]);
    const v = enuToThree(10, 20, 30);
    close([v.x, v.y, v.z], [10, 30, -20]);
    close(threeToEnu(v), [10, 20, 30]);
  });
});

describe('yaw convention and asset alignment', () => {
  const fwdOf = (r: number, p: number, y: number) => apply3(enuRotToThree(rpyToMatEnu(r, p, y)), GLTF_FWD);
  it('yaw 0 points the glTF nose along +East (+X three)', () => close(fwdOf(0, 0, 0), [1, 0, 0]));
  it('yaw +90deg (CCW) points the nose North (-Z three)', () => close(fwdOf(0, 0, Math.PI / 2), [0, 0, -1]));
  it('yaw +45deg lies between East and North (CCW from East)', () => close(fwdOf(0, 0, Math.PI / 4), [Math.SQRT1_2, 0, -Math.SQRT1_2]));
  it('yaw 180deg points West (-X)', () => close(fwdOf(0, 0, Math.PI), [-1, 0, 0]));
  it('positive pitch raises the nose (+Y three)', () => close(fwdOf(0, 0.3, 0), [Math.cos(0.3), Math.sin(0.3), 0]));
  it('glTF up stays up and glTF left (+X asset) maps to North-side when flying East', () => {
    const R = enuRotToThree(rpyToMatEnu(0, 0, 0));
    close(apply3(R, GLTF_UP), [0, 1, 0]);
    close(apply3(R, GLTF_LEFT), [0, 0, -1]); // left of an east-bound aircraft is North = -Z
  });
  it('positive roll lowers the right wing (sim convention)', () => {
    const R = enuRotToThree(rpyToMatEnu(0.5, 0, 0));
    const right = apply3(R, [-1, 0, 0]); // asset right = -X_asset
    expect(right[1]).toBeLessThan(0);
  });
  it('resulting orientation is never inverted (det +1, up has +Y for |roll|,|pitch| < 90deg)', () => {
    for (let k = 0; k < 50; k++) {
      const r = (Math.random() - 0.5) * 2.8, p = (Math.random() - 0.5) * 2.8, y = (Math.random() - 0.5) * 6.2;
      const R = enuRotToThree(rpyToMatEnu(r, p, y));
      expect(det3(R)).toBeCloseTo(1, 9);
      expect(apply3(R, GLTF_UP)[1]).toBeGreaterThan(0);
    }
  });
});

describe('quaternion hot path matches matrix reference', () => {
  it('enuQuatToThree == B R_ENU B^T R_align for random attitudes', () => {
    for (let k = 0; k < 100; k++) {
      const r = (Math.random() - 0.5) * 3, p = (Math.random() - 0.5) * 3, y = (Math.random() - 0.5) * 6.2;
      const [qx, qy, qz, qw] = rpyToQuatEnu(r, p, y);
      const q = enuQuatToThree(qx, qy, qz, qw);
      const fromQuat = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
      const ref = mat3ToThree(enuRotToThree(rpyToMatEnu(r, p, y))).elements;
      for (let i = 0; i < 16; i++) expect(fromQuat[i]).toBeCloseTo(ref[i], 9);
      // The Python reference quaternion is consistent with the matrix convention too
      const qe = new THREE.Quaternion(qx, qy, qz, qw);
      const mE = new THREE.Matrix4().makeRotationFromQuaternion(qe).elements;
      const R: Mat3 = rpyToMatEnu(r, p, y);
      const col = [R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0];
      for (let i = 0; i < 12; i++) expect(mE[i]).toBeCloseTo(col[i], 9);
    }
  });
});

import { quadDisplayRpy, quatEnuToRpy, rpyToQuatEnu as rq } from '../src/loaders/coords';
describe('quadcopter display correction (kernel world-frame tilt)', () => {
  const kernelRaw = (aE: number, aN: number, k = 9.81) => [Math.atan2(-aN, k), Math.atan2(aE, k)]; // [phi, theta] as logged
  it('round-trips rpy <-> quaternion', () => {
    const [r, p, y] = quatEnuToRpy(...rq(0.3, -0.2, 1.1));
    close([r, p, y], [0.3, -0.2, 1.1]);
  });
  it('forward acceleration pitches the nose DOWN for any heading', () => {
    for (const yaw of [0, Math.PI / 2, 2.5, -2]) {
      const [phi, th] = kernelRaw(4 * Math.cos(yaw), 4 * Math.sin(yaw));
      const [r, p] = quadDisplayRpy(phi, th, yaw);
      expect(p).toBeCloseTo(-Math.atan(4 / 9.81), 9);
      expect(r).toBeCloseTo(0, 9);
    }
  });
  it('leftward acceleration lowers the left wing (negative roll in the sim convention)', () => {
    const yaw = 0.7, [phi, th] = kernelRaw(-3 * Math.sin(yaw), 3 * Math.cos(yaw));
    const [r, p] = quadDisplayRpy(phi, th, yaw);
    expect(r).toBeCloseTo(-Math.atan(3 / 9.81), 9);
    expect(p).toBeCloseTo(0, 9);
  });
});
