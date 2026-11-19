"""ENU conventions, locked yaw convention and the glTF/Three.js basis helper (SPEC §2.4).

World frame: right-handed local ENU (+X East, +Y North, +Z Up), meters.
Yaw psi = 0 points +East, increasing counter-clockwise toward +North.
Body frame: +X_body forward, +Y_body left, +Z_body up.

Attitude storage convention (``rpy`` columns):
  roll  phi   : right-handed rotation about +X_body. phi > 0 lowers the RIGHT wing
                (left wing up), which produces a clockwise (rightward) turn, so for a
                coordinated turn  psi_dot = -g * tan(phi) / v  in the CCW yaw convention.
  pitch theta : flight-path / nose-up angle, positive nose UP (gamma).  Because a
                right-handed rotation about +Y_body (left) pitches the nose DOWN, the
                rotation matrix uses Ry(-theta).
  yaw   psi   : CCW from East.
  R_ENU_from_body = Rz(psi) @ Ry(-theta) @ Rx(phi)
"""

from __future__ import annotations

import numpy as np

# Proper rotation (det = +1) mapping ENU vectors into the Three.js / glTF Y-up frame.
B_ENU_TO_THREE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def wrap_pi(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def heading_from_vec(v) -> np.ndarray:
    """Yaw (CCW from +East) of horizontal component of ENU vector(s)."""
    v = np.asarray(v, dtype=float)
    return np.arctan2(v[..., 1], v[..., 0])


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(-pitch) @ rot_x(roll)


def rpy_to_quat(rpy: np.ndarray) -> np.ndarray:
    """Vectorized (N,3) [roll, pitch_noseup, yaw_ccw] -> (N,4) quaternion [qx,qy,qz,qw] (ENU, body->world).

    Composition q = qz(yaw) * qy(-pitch) * qx(roll).
    """
    rpy = np.atleast_2d(np.asarray(rpy, dtype=float))
    hr, hp, hy = rpy[:, 0] * 0.5, -rpy[:, 1] * 0.5, rpy[:, 2] * 0.5
    cr, sr = np.cos(hr), np.sin(hr)
    cp, sp = np.cos(hp), np.sin(hp)
    cy, sy = np.cos(hy), np.sin(hy)
    qw = cy * cp * cr + sy * sp * sr
    qx = cy * cp * sr - sy * sp * cr
    qy = cy * sp * cr + sy * cp * sr
    qz = sy * cp * cr - cy * sp * sr
    return np.stack([qx, qy, qz, qw], axis=1)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def enu_to_three(p: np.ndarray) -> np.ndarray:
    """p_3js = B p_ENU = (x_east, z_up, -y_north). Reference for viewer/src/loaders/coords.ts."""
    return np.asarray(p, dtype=float) @ B_ENU_TO_THREE.T


def enu_rot_to_three(r_enu: np.ndarray, r_gltf_align: np.ndarray | None = None) -> np.ndarray:
    """R_3js = B R_ENU B^T R_gltf_align."""
    align = np.eye(3) if r_gltf_align is None else r_gltf_align
    return B_ENU_TO_THREE @ r_enu @ B_ENU_TO_THREE.T @ align
