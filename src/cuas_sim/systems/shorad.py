"""SHORAD turret ballistic lead, analytic AHEAD airburst, and MC dispersion (SPEC §5.5)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def ballistic_lead_point(
    target_pos: ArrayLike,
    target_vel: ArrayLike,
    gun_pos: ArrayLike,
    shell_speed_mps: float,
    wind_vec: ArrayLike | None = None,
    n_iter: int = 4,
) -> tuple[NDArray[np.float64], float]:
    """Iterative time-of-flight ballistic lead solver with optional wind compensation.

    Computes aim point p_lead = p_0 + (v_0 - w) * t_tof where wind w pushes the shell
    by +w * t_tof during flight, so aiming at p_lead makes the shell intercept p_0 + v_0 * t_tof.

    Returns:
        (p_lead, t_tof)
    """
    v_shell = float(shell_speed_mps)
    if v_shell <= 0.0:
        raise ValueError(f"shell_speed_mps must be positive, got {shell_speed_mps}")

    p0 = np.asarray(target_pos, dtype=np.float64)
    v0 = np.asarray(target_vel, dtype=np.float64)
    g = np.asarray(gun_pos, dtype=np.float64)
    w = (
        np.zeros(3, dtype=np.float64)
        if wind_vec is None
        else np.asarray(wind_vec, dtype=np.float64)
    )

    t_tof = float(np.linalg.norm(p0 - g)) / v_shell
    p_lead = p0 + (v0 - w) * t_tof

    for _ in range(max(1, int(n_iter))):
        p_lead = p0 + (v0 - w) * t_tof
        t_tof = float(np.linalg.norm(p_lead - g)) / v_shell

    p_lead = p0 + (v0 - w) * t_tof
    return p_lead, float(t_tof)


def airburst_pk_analytic(
    target_pos: ArrayLike,
    burst_pos: ArrayLike,
    burst_axis: ArrayLike,
    n_sub: int | float,
    cone_radius_m: float,
    target_area_m2: float,
    cone_depth_m: float = 150.0,
) -> float:
    """Geometric AHEAD airburst kill probability (SPEC §5.5).

    Models a forward submunition cloud along burst_axis over axial range [0, cone_depth_m]
    and cross-sectional radius cone_radius_m:
        rho_frag = N_sub / (pi * r_cone^2)
        lambda = rho_frag * A_proj
        P_k = 1 - exp(-lambda)   (0.0 outside the forward cone/disk).
    """
    if n_sub <= 0 or cone_radius_m <= 0.0 or target_area_m2 <= 0.0 or cone_depth_m < 0.0:
        return 0.0

    axis = np.asarray(burst_axis, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12:
        return 0.0
    axis_hat = axis / axis_norm

    rel = np.asarray(target_pos, dtype=np.float64) - np.asarray(burst_pos, dtype=np.float64)
    axial = float(np.dot(rel, axis_hat))
    if axial < -1e-6 or axial > float(cone_depth_m):
        return 0.0

    radial_vec = rel - axial * axis_hat
    radial_dist = float(np.linalg.norm(radial_vec))
    if radial_dist > float(cone_radius_m):
        return 0.0

    rho_frag = float(n_sub) / (math.pi * float(cone_radius_m) ** 2)
    lam = rho_frag * float(target_area_m2)
    return float(1.0 - math.exp(-lam))


def _orthonormal_basis(
    axis_hat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(axis_hat, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(axis_hat, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis_hat, u)
    v /= np.linalg.norm(v)
    return u, v


def _rodrigues_rotate_batch(
    vecs: NDArray[np.float64],
    k_axes: NDArray[np.float64],
    angles: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotate vector(s) around unit axis k_axes (N, 3) by angles (N,) using Rodrigues' formula."""
    ca = np.cos(angles)[:, None]
    sa = np.sin(angles)[:, None]
    k_dot_v = np.sum(k_axes * vecs, axis=-1, keepdims=True)
    return vecs * ca + np.cross(k_axes, vecs) * sa + k_axes * k_dot_v * (1.0 - ca)


def simulate_airburst_mc(
    target_pos: ArrayLike,
    burst_pos_nominal: ArrayLike,
    burst_axis: ArrayLike,
    n_sub: int | float,
    cone_radius_m: float,
    target_area_m2: float,
    sigma_disp_rad: float,
    gun_pos: ArrayLike,
    rng: np.random.Generator,
    n_trials: int = 2000,
    cone_depth_m: float = 150.0,
) -> float:
    """Monte Carlo AHEAD airburst P_k under 2D Gaussian ballistic angular dispersion."""
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}")
    if n_sub <= 0 or cone_radius_m <= 0.0 or target_area_m2 <= 0.0 or cone_depth_m < 0.0:
        return 0.0

    t_pos = np.asarray(target_pos, dtype=np.float64)
    b_nom = np.asarray(burst_pos_nominal, dtype=np.float64)
    g_pos = np.asarray(gun_pos, dtype=np.float64)
    b_axis = np.asarray(burst_axis, dtype=np.float64)

    b_axis_norm = float(np.linalg.norm(b_axis))
    if b_axis_norm <= 1e-12:
        return 0.0
    b_axis_hat = b_axis / b_axis_norm

    nom_vec = b_nom - g_pos
    slant_range = float(np.linalg.norm(nom_vec))
    nom_dir = nom_vec / slant_range if slant_range > 1e-9 else b_axis_hat

    rho_frag = float(n_sub) / (math.pi * float(cone_radius_m) ** 2)
    pk_inside = 1.0 - math.exp(-rho_frag * float(target_area_m2))

    sigma = max(0.0, float(sigma_disp_rad))
    if sigma == 0.0:
        return airburst_pk_analytic(
            t_pos,
            b_nom,
            b_axis_hat,
            n_sub,
            cone_radius_m,
            target_area_m2,
            cone_depth_m=cone_depth_m,
        )

    u, v = _orthonormal_basis(nom_dir)
    du = rng.normal(0.0, sigma, size=n_trials)
    dv = rng.normal(0.0, sigma, size=n_trials)
    # Angular perturbation vector in tangent plane: cross(nom_dir, offset) gives rotation axis
    ang_vec = du[:, None] * u[None, :] + dv[:, None] * v[None, :]
    theta = np.linalg.norm(ang_vec, axis=-1)
    rot_axis_raw = np.cross(nom_dir[None, :], ang_vec)
    rot_norm = np.linalg.norm(rot_axis_raw, axis=-1, keepdims=True)
    safe_denom = np.where(rot_norm > 1e-12, rot_norm, 1.0)
    safe_axis = np.where(rot_norm > 1e-12, rot_axis_raw / safe_denom, u[None, :])

    dirs = _rodrigues_rotate_batch(np.broadcast_to(nom_dir, (n_trials, 3)), safe_axis, theta)
    axes = _rodrigues_rotate_batch(np.broadcast_to(b_axis_hat, (n_trials, 3)), safe_axis, theta)

    burst_positions = g_pos[None, :] + slant_range * dirs
    rel = t_pos[None, :] - burst_positions
    axial = np.sum(rel * axes, axis=-1)
    # Compensate geometric sphere sagitta R*(1 - cos(theta)) when burst_pos_nominal == target_pos
    sagitta = np.maximum(0.0, -np.sum((b_nom[None, :] - burst_positions) * axes, axis=-1))
    radial_vec = rel - axial[:, None] * axes
    radial_dist = np.linalg.norm(radial_vec, axis=-1)

    in_cone = (
        (axial + sagitta >= -1e-6)
        & (axial <= float(cone_depth_m))
        & (radial_dist <= float(cone_radius_m))
    )
    return float(np.mean(np.where(in_cone, pk_inside, 0.0)))
