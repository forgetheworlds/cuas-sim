"""Coordinate frame conventions, SO(3) rotations, and ENU <-> Three.js/glTF helpers.

Locked conventions (SPEC §2.4):
- World frame: Right-handed local ENU (+X = East, +Y = North, +Z = Up, meters).
- Body frame: Right-handed FLU (+X_body = Forward, +Y_body = Left, +Z_body = Up).
- Yaw (psi): psi = 0 points +East (+X), increasing counter-clockwise toward +North (+Y).
- Pitch (theta): nose-up positive, corresponding to -rotation about +Y_body (FLU).
- Roll (phi): right-hand rotation about +X_body (FLU), positive = right wing down.
- Rotation matrix:
      R_body->ENU = Rz(psi) @ Ry(-theta) @ Rx(phi)
  and coordinated turn:
      psi_dot = -g * tan(phi) / v
- Three.js / glTF basis transform B in SO(3) (det(B) = +1):
      B = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
      p_3js = B @ p_ENU = (x_east, z_up, -y_north)^T
      R_3js = B @ R_ENU @ B^T @ R_gltf_align
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

G0: float = 9.80665

B_ENU_TO_THREE: NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
B_ENU_TO_THREE.setflags(write=False)


def wrap_pi(angle: float | ArrayLike) -> float | NDArray[np.float64]:
    """Wrap angle(s) in radians to the half-open interval (-pi, pi]."""
    arr = np.asarray(angle, dtype=np.float64)
    wrapped = (arr + np.pi) % (2.0 * np.pi) - np.pi
    wrapped = np.where(wrapped <= -np.pi, wrapped + 2.0 * np.pi, wrapped)
    if np.ndim(angle) == 0:
        return float(wrapped)
    return wrapped


def heading_unit(psi: float | ArrayLike) -> NDArray[np.float64]:
    """Return ENU horizontal unit vector(s) for heading psi (psi=0 -> +East, CCW +)."""
    arr = np.asarray(psi, dtype=np.float64)
    c = np.cos(arr)
    s = np.sin(arr)
    z = np.zeros_like(arr)
    if arr.ndim == 0:
        return np.array([float(c), float(s), 0.0], dtype=np.float64)
    return np.stack([c, s, z], axis=-1)


def rpy_to_matrix(rpy: ArrayLike) -> NDArray[np.float64]:
    """Convert [roll, pitch, yaw] to R_body->ENU = Rz(psi) @ Ry(-theta) @ Rx(phi).

    Supports shape (3,) -> (3, 3) and shape (N, 3) -> (N, 3, 3).
    """
    arr = np.asarray(rpy, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (3,):
            raise ValueError(f"Expected shape (3,) or (N, 3), got {arr.shape}")
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (3,) or (N, 3), got {arr.shape}")

    phi = arr[:, 0]
    theta = arr[:, 1]
    psi = arr[:, 2]

    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)

    # R = Rz(psi) @ Ry(-theta) @ Rx(phi)
    # Ry(-theta) = [[cth, 0, -sth], [0, 1, 0], [sth, 0, cth]]
    # Ry(-theta) @ Rx(phi) =
    #   [[cth, -sth*sphi, -sth*cphi],
    #    [0,    cphi,     -sphi],
    #    [sth,  cth*sphi,  cth*cphi]]
    n = arr.shape[0]
    r = np.empty((n, 3, 3), dtype=np.float64)

    r[:, 0, 0] = cpsi * cth
    r[:, 0, 1] = -cpsi * sth * sphi - spsi * cphi
    r[:, 0, 2] = -cpsi * sth * cphi + spsi * sphi

    r[:, 1, 0] = spsi * cth
    r[:, 1, 1] = -spsi * sth * sphi + cpsi * cphi
    r[:, 1, 2] = -spsi * sth * cphi - cpsi * sphi

    r[:, 2, 0] = sth
    r[:, 2, 1] = cth * sphi
    r[:, 2, 2] = cth * cphi

    return r[0] if single else r


def rpy_to_quat_xyzw(rpy: ArrayLike) -> NDArray[np.float64]:
    """Convert [roll, pitch, yaw] to unit quaternion [qx, qy, qz, qw] for R_body->ENU.

    Supports shape (3,) -> (4,) and shape (N, 3) -> (N, 4).
    """
    arr = np.asarray(rpy, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (3,):
            raise ValueError(f"Expected shape (3,) or (N, 3), got {arr.shape}")
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (3,) or (N, 3), got {arr.shape}")

    half = 0.5 * arr
    cx, sx = np.cos(half[:, 0]), np.sin(half[:, 0])
    cy, sy = np.cos(half[:, 1]), np.sin(half[:, 1])
    cz, sz = np.cos(half[:, 2]), np.sin(half[:, 2])

    # q = qz(psi) * qy(-theta) * qx(phi)
    qx = cz * cy * sx + sz * sy * cx
    qy = sz * cy * sx - cz * sy * cx
    qz = cz * sx * sy + sz * cy * cx
    qw = cz * cy * cx - sz * sx * sy

    q = np.stack([qx, qy, qz, qw], axis=-1)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norms > 0.0, q / norms, np.array([0.0, 0.0, 0.0, 1.0]))
    return q[0] if single else q


def quat_xyzw_to_matrix(quat: ArrayLike) -> NDArray[np.float64]:
    """Convert unit quaternion(s) [qx, qy, qz, qw] to 3x3 rotation matrix(es)."""
    arr = np.asarray(quat, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        if arr.shape != (4,):
            raise ValueError(f"Expected shape (4,) or (N, 4), got {arr.shape}")
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected shape (4,) or (N, 4), got {arr.shape}")

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    q = arr / np.where(norms > 0.0, norms, 1.0)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    r[:, 0, 1] = 2.0 * (xy - wz)
    r[:, 0, 2] = 2.0 * (xz + wy)

    r[:, 1, 0] = 2.0 * (xy + wz)
    r[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    r[:, 1, 2] = 2.0 * (yz - wx)

    r[:, 2, 0] = 2.0 * (xz - wy)
    r[:, 2, 1] = 2.0 * (yz + wx)
    r[:, 2, 2] = 1.0 - 2.0 * (xx + yy)

    return r[0] if single else r


def enu_to_three(p: ArrayLike) -> NDArray[np.float64]:
    """Transform ENU position(s) (..., 3) into Three.js right-handed Y-up coordinates."""
    arr = np.asarray(p, dtype=np.float64)
    return arr @ B_ENU_TO_THREE.T


def matrix_enu_to_three(
    r_enu: ArrayLike,
    r_gltf_align: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Transform ENU rotation matrix(es) to Three.js via B @ R_ENU @ B^T (@ R_gltf_align)."""
    r_arr = np.asarray(r_enu, dtype=np.float64)
    out = B_ENU_TO_THREE @ r_arr @ B_ENU_TO_THREE.T
    if r_gltf_align is not None:
        out = out @ np.asarray(r_gltf_align, dtype=np.float64)
    return out
