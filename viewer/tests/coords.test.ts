import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  B_ENU_TO_THREE,
  B_ENU_TO_THREE_T,
  R_GLTF_ALIGN,
  enuPosToThree,
  enuQuatToThree,
  enuRpyToMatrix3,
  enuRpyToQuatXyzw,
  enuRpyToThreeQuat,
  matrixEnuToThree,
  threePosToEnu,
} from "../src/loaders/coords";

describe("SO(3) ENU-to-Three.js basis transform", () => {
  it("satisfies det(B) === +1 and B^T * B === I", () => {
    expect(B_ENU_TO_THREE.determinant()).toBeCloseTo(1, 12);
    expect(R_GLTF_ALIGN.determinant()).toBeCloseTo(1, 12);

    const prod = new THREE.Matrix3().copy(B_ENU_TO_THREE_T).multiply(B_ENU_TO_THREE);
    const e = prod.elements;
    const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (let i = 0; i < 9; i++) {
      expect(e[i]).toBeCloseTo(identity[i]!, 12);
    }
  });

  it("transforms ENU positions (x, y, z) -> (x, z, -y) and round-trips", () => {
    const p3 = enuPosToThree(10, 20, 30);
    expect(p3.x).toBe(10);
    expect(p3.y).toBe(30);
    expect(p3.z).toBe(-20);

    const pEnu = threePosToEnu(p3.x, p3.y, p3.z);
    expect(pEnu.x).toBeCloseTo(10, 12);
    expect(pEnu.y).toBeCloseTo(20, 12);
    expect(pEnu.z).toBeCloseTo(30, 12);
  });

  it("aligns glTF +Z forward axis to [cos(psi)*cos(theta), sin(theta), -sin(psi)*cos(theta)] across yaw/pitch/roll", () => {
    const yaws = [0, Math.PI / 2, Math.PI, -Math.PI / 2, 0.73, -2.1];
    const pitches = [0, 0.35, -0.25];
    const rolls = [0, 0.4, -0.5];

    for (const psi of yaws) {
      for (const theta of pitches) {
        for (const phi of rolls) {
          const q3 = enuRpyToThreeQuat(phi, theta, psi, true);
          const forward3 = new THREE.Vector3(0, 0, 1).applyQuaternion(q3);

          const expectedX = Math.cos(psi) * Math.cos(theta);
          const expectedY = Math.sin(theta);
          const expectedZ = -Math.sin(psi) * Math.cos(theta);

          expect(forward3.x).toBeCloseTo(expectedX, 10);
          expect(forward3.y).toBeCloseTo(expectedY, 10);
          expect(forward3.z).toBeCloseTo(expectedZ, 10);
        }
      }
    }
  });

  it("maps psi=0 to +X (East), psi=pi/2 to -Z (North), psi=pi to -X (West), psi=-pi/2 to +Z (South)", () => {
    const fwd = (psi: number) =>
      new THREE.Vector3(0, 0, 1).applyQuaternion(enuRpyToThreeQuat(0, 0, psi, true));

    const f0 = fwd(0);
    expect(f0.x).toBeCloseTo(1, 10);
    expect(f0.y).toBeCloseTo(0, 10);
    expect(f0.z).toBeCloseTo(0, 10);

    const fNorth = fwd(Math.PI / 2);
    expect(fNorth.x).toBeCloseTo(0, 10);
    expect(fNorth.y).toBeCloseTo(0, 10);
    expect(fNorth.z).toBeCloseTo(-1, 10);

    const fWest = fwd(Math.PI);
    expect(fWest.x).toBeCloseTo(-1, 10);
    expect(fWest.y).toBeCloseTo(0, 10);
    expect(fWest.z).toBeCloseTo(0, 10);

    const fSouth = fwd(-Math.PI / 2);
    expect(fSouth.x).toBeCloseTo(0, 10);
    expect(fSouth.y).toBeCloseTo(0, 10);
    expect(fSouth.z).toBeCloseTo(1, 10);
  });

  it("rotates nose UP (+Y_3js) for positive pitch and drops right wing (-Y_3js) for positive roll", () => {
    // Nose-up pitch theta = +30 deg, heading East (psi = 0)
    const theta = Math.PI / 6;
    const qPitch = enuRpyToThreeQuat(0, theta, 0, true);
    const fwdPitch = new THREE.Vector3(0, 0, 1).applyQuaternion(qPitch);
    const upPitch = new THREE.Vector3(0, 1, 0).applyQuaternion(qPitch);
    expect(fwdPitch.x).toBeCloseTo(Math.cos(theta), 10);
    expect(fwdPitch.y).toBeCloseTo(Math.sin(theta), 10);
    expect(upPitch.y).toBeCloseTo(Math.cos(theta), 10);
    expect(upPitch.x).toBeCloseTo(-Math.sin(theta), 10);

    // Right-wing-down roll phi = +30 deg, heading East (psi = 0):
    // In glTF (+Z forward, +Y up, +X left), right wing is -X_local.
    const phi = Math.PI / 6;
    const qRoll = enuRpyToThreeQuat(phi, 0, 0, true);
    const rightWing3 = new THREE.Vector3(-1, 0, 0).applyQuaternion(qRoll);
    const leftWing3 = new THREE.Vector3(1, 0, 0).applyQuaternion(qRoll);
    expect(rightWing3.y).toBeCloseTo(-Math.sin(phi), 10);
    expect(leftWing3.y).toBeCloseTo(Math.sin(phi), 10);
    expect(rightWing3.z).toBeCloseTo(Math.cos(phi), 10);
  });

  it("matches explicit matrix transform B * R_ENU * B^T * R_gltf_align to 1e-12", () => {
    const cases: Array<[number, number, number]> = [
      [0, 0, 0],
      [0.31, -0.18, 1.24],
      [-0.52, 0.42, -2.35],
      [0.85, 0.15, Math.PI],
    ];

    for (const [roll, pitch, yaw] of cases) {
      const [qx, qy, qz, qw] = enuRpyToQuatXyzw(roll, pitch, yaw);
      const qThree = enuQuatToThree(qx, qy, qz, qw, true);
      const mFromQuat4 = new THREE.Matrix4().makeRotationFromQuaternion(qThree);
      const mFromQuat = new THREE.Matrix3().setFromMatrix4(mFromQuat4);

      const rEnu = enuRpyToMatrix3(roll, pitch, yaw);
      const mFromMatrix = matrixEnuToThree(rEnu, true);

      for (let i = 0; i < 9; i++) {
        expect(mFromQuat.elements[i]).toBeCloseTo(mFromMatrix.elements[i]!, 11);
      }
    }
  });

  it("matches Python core/coords.py rpy_to_quat_xyzw reference outputs bit-for-bit within float tolerance", () => {
    const q1 = enuRpyToQuatXyzw(0.31, -0.18, 1.24);
    expect(q1[0]).toBeCloseTo(0.07354158320264077, 12);
    expect(q1[1]).toBeCloseTo(0.16161048065896497, 12);
    expect(q1[2]).toBeCloseTo(0.5604530886685568, 12);
    expect(q1[3]).toBeCloseTo(0.8089289359907349, 12);

    const q2 = enuRpyToQuatXyzw(-0.52, 0.42, -2.35);
    expect(q2[0]).toBeCloseTo(-0.2828172974812, 12);
    expect(q2[1]).toBeCloseTo(0.1543253986489245, 12);
    expect(q2[2]).toBeCloseTo(-0.8927504918168534, 12);
    expect(q2[3]).toBeCloseTo(0.3149517533496955, 12);
  });
});
