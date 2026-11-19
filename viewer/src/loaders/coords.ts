/**
 * ENU -> Three.js / glTF basis conversion (SPEC §2.4). This is the ONLY place the viewer converts frames.
 *
 * Sim world frame: right-handed local ENU (+X East, +Y North, +Z Up), metres.
 * Yaw psi = 0 points +East, CCW positive toward +North. Body: +X fwd, +Y left, +Z up.
 * Three.js world: right-handed, +Y up. glTF assets: +Z forward, +Y up, +X left.
 *
 *   B = [[1,0,0],[0,0,1],[0,-1,0]],  det(B) = +1
 *   p_3js = B p_ENU = (east, up, -north)
 *   R_3js = B R_ENU B^T R_gltf_align
 *
 * R_gltf_align maps the asset frame (+Z fwd, +Y up, +X left) onto the B-conjugated body frame
 * (body fwd -> B e_x = +X, body up -> B e_z = +Y, body left -> B e_y = -Z): a +90 deg rotation about +Y.
 */
import * as THREE from 'three';

export type Mat3 = [number, number, number, number, number, number, number, number, number]; // row-major

export const B: Mat3 = [1, 0, 0, 0, 0, 1, 0, -1, 0];
export const R_GLTF_ALIGN: Mat3 = [0, 0, 1, 0, 1, 0, -1, 0, 0];

export function det3(m: Mat3): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}
export function mul3(a: Mat3, b: Mat3): Mat3 {
  const r = new Array(9).fill(0) as Mat3;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return r;
}
export function transpose3(a: Mat3): Mat3 {
  return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
}
export function apply3(m: Mat3, v: [number, number, number]): [number, number, number] {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
}

/** p_3js = B p_ENU */
export function enuToThree(x: number, y: number, z: number, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(x, z, -y);
}
/**
 * Heading of a ground object (ENU yaw psi, CCW from +East about +Up) -> Three.js rotation about +Y.
 * B maps East -> +X and North -> -Z, so (cos psi, sin psi, 0)_ENU -> (cos psi, 0, -sin psi)_3js, which is exactly a
 * +psi rotation about +Y.  Used for static installation structures (local +X = the structure's long axis).
 */
export function enuYawToThreeY(psi: number): number {
  return psi;
}
/** inverse: p_ENU = B^T p_3js */
export function threeToEnu(v: THREE.Vector3): [number, number, number] {
  return [v.x, -v.z, v.y];
}

/** ENU rotation matrix from the sim's locked rpy convention: R = Rz(yaw) Ry(-pitch) Rx(roll). */
export function rpyToMatEnu(roll: number, pitch: number, yaw: number): Mat3 {
  const rz = (a: number): Mat3 => [Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1];
  const ry = (a: number): Mat3 => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
  const rx = (a: number): Mat3 => [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
  return mul3(rz(yaw), mul3(ry(-pitch), rx(roll)));
}

/** R_3js = B R_ENU B^T R_gltf_align (matrix form, reference implementation). */
export function enuRotToThree(rEnu: Mat3, align: Mat3 = R_GLTF_ALIGN): Mat3 {
  return mul3(B, mul3(rEnu, mul3(transpose3(B), align)));
}

const Q_ALIGN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
const _q = new THREE.Quaternion();

/**
 * Quaternion form used on the hot path. ENU body->world quaternion [qx,qy,qz,qw] -> Three.js object quaternion.
 * Conjugating by the rotation B rotates the vector part: (qx,qy,qz) -> B(qx,qy,qz) = (qx, qz, -qy).
 * Then right-multiply by the asset alignment (+90 deg about +Y).
 */
export function enuQuatToThree(qx: number, qy: number, qz: number, qw: number, out = new THREE.Quaternion(), align = true): THREE.Quaternion {
  _q.set(qx, qz, -qy, qw);
  out.copy(_q);
  if (align) out.multiply(Q_ALIGN);
  return out;
}

export function mat3ToThree(m: Mat3): THREE.Matrix4 {
  return new THREE.Matrix4().set(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1);
}

/** ENU quaternion from the sim's rpy (identical to cuas_sim.core.coords.rpy_to_quat): q = qz(yaw) qy(-pitch) qx(roll). */
export function rpyToQuatEnu(roll: number, pitch: number, yaw: number): [number, number, number, number] {
  const hr = roll / 2, hp = -pitch / 2, hy = yaw / 2;
  const cr = Math.cos(hr), sr = Math.sin(hr), cp = Math.cos(hp), sp = Math.sin(hp), cy = Math.cos(hy), sy = Math.sin(hy);
  return [cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * cr + sy * sp * sr];
}
/** Inverse of rpyToQuatEnu: [roll, pitch_noseup, yaw_ccw]. */
export function quatEnuToRpy(x: number, y: number, z: number, w: number): [number, number, number] {
  const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  const pitch = -Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x))));
  const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  return [roll, pitch, yaw];
}

/**
 * DISPLAY CORRECTION for AIR_QUADCOPTER telemetry (kernel issue, src/cuas_sim/platforms/quadcopter.py, read-only in M3):
 * the kernel writes  theta = atan2(a_east, g + a_z),  phi = atan2(-a_north, g + a_z)  — world-frame axes and a nose-UP
 * sign for forward acceleration — so a cruising quad (thrust tilted forward against drag) is logged ~40 deg nose-up.
 * The commanded tilt is recoverable exactly from the logged angles (a_e/k = tan theta, a_n/k = -tan phi, k = g + a_z);
 * we rotate it into the body frame with the logged yaw and apply the sim's convention (forward accel => nose DOWN,
 * leftward accel => left wing down => negative roll). Disable with ?quadfix=0 to see the raw logged attitude.
 */
export function quadDisplayRpy(rawRoll: number, rawPitch: number, yaw: number): [number, number, number] {
  const ae = Math.tan(rawPitch), an = -Math.tan(rawRoll);
  const fwd = ae * Math.cos(yaw) + an * Math.sin(yaw);
  const left = -ae * Math.sin(yaw) + an * Math.cos(yaw);
  return [-Math.atan(left), -Math.atan(fwd), yaw];
}
