import * as THREE from "three";

/**
 * Proper right-handed basis change B in SO(3) (det(B) = +1, B^T * B = I)
 * mapping ENU (+X East, +Y North, +Z Up) into Three.js Y-up (+X East, +Y Up, +Z South).
 *
 * Matches Python `src/cuas_sim/core/coords.py`:
 *   B = [[1, 0, 0],
 *        [0, 0, 1],
 *        [0, -1, 0]]
 *   p_3js = B @ p_ENU = (x_east, z_up, -y_north)^T
 */
export const B_ENU_TO_THREE_ROWS: readonly [
  readonly [number, number, number],
  readonly [number, number, number],
  readonly [number, number, number],
] = [
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
];

export const B_ENU_TO_THREE = new THREE.Matrix3().set(
  1, 0, 0,
  0, 0, 1,
  0, -1, 0,
);

export const B_ENU_TO_THREE_T = new THREE.Matrix3().set(
  1, 0, 0,
  0, 0, -1,
  0, 1, 0,
);

/**
 * Alignment rotation R_gltf_align = Ry(+pi/2) mapping glTF 2.0 +Z_local forward
 * onto body +X_body forward in Three.js while keeping +Y_up invariant:
 *   R_gltf_align * (0, 0, 1)^T = (1, 0, 0)^T  (+X_3js)
 *   R_gltf_align * (0, 1, 0)^T = (0, 1, 0)^T  (+Y_3js)
 *   R_gltf_align * (1, 0, 0)^T = (0, 0, -1)^T (-Z_3js = Left)
 */
export const R_GLTF_ALIGN = new THREE.Matrix3().set(
  0, 0, 1,
  0, 1, 0,
  -1, 0, 0,
);

/** Quaternion equivalent to R_GLTF_ALIGN = Ry(+pi/2). */
export const Q_GLTF_ALIGN = new THREE.Quaternion(0, Math.SQRT1_2, 0, Math.SQRT1_2);

/**
 * Transform an ENU position (x_east, y_north, z_up) into Three.js coordinates (x, z, -y).
 */
export function enuPosToThree(
  x: number,
  y: number,
  z: number,
  out: THREE.Vector3 = new THREE.Vector3(),
): THREE.Vector3 {
  return out.set(x, z, -y);
}

/**
 * Alias used by the installation/mesh builders ported from the main-branch studio.
 * p_3js = B p_ENU = (east, up, -north).
 */
export function enuToThree(
  x: number,
  y: number,
  z: number,
  out: THREE.Vector3 = new THREE.Vector3(),
): THREE.Vector3 {
  return enuPosToThree(x, y, z, out);
}

/**
 * Heading of a ground object (ENU yaw psi, CCW from +East about +Up) -> Three.js rotation about +Y.
 * B maps East -> +X and North -> -Z, so (cos psi, sin psi, 0)_ENU -> (cos psi, 0, -sin psi)_3js,
 * which is exactly a +psi rotation about +Y.
 */
export function enuYawToThreeY(psi: number): number {
  return psi;
}

/**
 * Inverse transform from Three.js coordinates (x_3js, y_3js, z_3js) back to ENU (x, -z, y).
 */
export function threePosToEnu(
  x: number,
  y: number,
  z: number,
  out: THREE.Vector3 = new THREE.Vector3(),
): THREE.Vector3 {
  return out.set(x, -z, y);
}

/**
 * Convert ENU [roll, pitch, yaw] (radians, +X East, CCW + toward +North)
 * to ENU body->world quaternion [qx, qy, qz, qw] matching Python `rpy_to_quat_xyzw`.
 */
export function enuRpyToQuatXyzw(
  roll: number,
  pitch: number,
  yaw: number,
): [number, number, number, number] {
  const hx = 0.5 * roll;
  const hy = 0.5 * pitch;
  const hz = 0.5 * yaw;

  const cx = Math.cos(hx);
  const sx = Math.sin(hx);
  const cy = Math.cos(hy);
  const sy = Math.sin(hy);
  const cz = Math.cos(hz);
  const sz = Math.sin(hz);

  // q = qz(yaw) * qy(-pitch) * qx(roll)
  let qx = cz * cy * sx + sz * sy * cx;
  let qy = sz * cy * sx - cz * sy * cx;
  let qz = cz * sx * sy + sz * cy * cx;
  let qw = cz * cy * cx - sz * sx * sy;

  const norm = Math.hypot(qx, qy, qz, qw);
  if (norm > 0) {
    qx /= norm;
    qy /= norm;
    qz /= norm;
    qw /= norm;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }
  return [qx, qy, qz, qw];
}

/**
 * Transform an ENU body->world quaternion [qx, qy, qz, qw] into a Three.js quaternion.
 *
 * Since B in SO(3) (det(B) = +1), conjugation B * R_ENU * B^T transforms the
 * quaternion's vector part by B and leaves the scalar part invariant:
 *   q_basis = (qx, qz, -qy, qw).
 *
 * When `gltfAlignForwardPlusZ` is true (default), post-multiplies by Q_GLTF_ALIGN
 * so a glTF asset whose nose points along +Z_local faces the ENU +X_body direction.
 */
export function enuQuatToThree(
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  gltfAlignForwardPlusZ = true,
  out: THREE.Quaternion = new THREE.Quaternion(),
): THREE.Quaternion {
  const norm = Math.hypot(qx, qy, qz, qw);
  if (norm > 0) {
    const inv = 1 / norm;
    out.set(qx * inv, qz * inv, -qy * inv, qw * inv);
  } else {
    out.set(0, 0, 0, 1);
  }
  if (gltfAlignForwardPlusZ) {
    out.multiply(Q_GLTF_ALIGN);
  }
  return out.normalize();
}

/**
 * Convenience helper converting ENU [roll, pitch, yaw] directly to a Three.js Quaternion.
 */
export function enuRpyToThreeQuat(
  roll: number,
  pitch: number,
  yaw: number,
  gltfAlignForwardPlusZ = true,
  out: THREE.Quaternion = new THREE.Quaternion(),
): THREE.Quaternion {
  const [qx, qy, qz, qw] = enuRpyToQuatXyzw(roll, pitch, yaw);
  return enuQuatToThree(qx, qy, qz, qw, gltfAlignForwardPlusZ, out);
}

/**
 * Transform a 3x3 ENU rotation matrix R_ENU via B * R_ENU * B^T (* R_gltf_align).
 */
export function matrixEnuToThree(
  rEnu: THREE.Matrix3,
  gltfAlignForwardPlusZ = true,
  out: THREE.Matrix3 = new THREE.Matrix3(),
): THREE.Matrix3 {
  out.copy(B_ENU_TO_THREE).multiply(rEnu).multiply(B_ENU_TO_THREE_T);
  if (gltfAlignForwardPlusZ) {
    out.multiply(R_GLTF_ALIGN);
  }
  return out;
}

/**
 * Convert ENU [roll, pitch, yaw] to a 3x3 ENU rotation matrix R_body->ENU = Rz(yaw)*Ry(-pitch)*Rx(roll).
 */
export function enuRpyToMatrix3(
  roll: number,
  pitch: number,
  yaw: number,
  out: THREE.Matrix3 = new THREE.Matrix3(),
): THREE.Matrix3 {
  const cphi = Math.cos(roll);
  const sphi = Math.sin(roll);
  const cth = Math.cos(pitch);
  const sth = Math.sin(pitch);
  const cpsi = Math.cos(yaw);
  const spsi = Math.sin(yaw);

  return out.set(
    cpsi * cth, -cpsi * sth * sphi - spsi * cphi, -cpsi * sth * cphi + spsi * sphi,
    spsi * cth, -spsi * sth * sphi + cpsi * cphi, -spsi * sth * cphi - cpsi * sphi,
    sth,        cth * sphi,                       cth * cphi,
  );
}
