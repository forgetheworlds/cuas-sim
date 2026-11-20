"""Vectorized CV-EKF tracker, M-of-N confirmation, and sampled C2 latency (SPEC §5.1, §2.2).

TRUTH ISOLATION: This module does NOT import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.picture import TacticalPicture
from cuas_sim.command.schemas import C2LatencyConfig
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import EpisodeContext
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import CompiledScenario

# 99% chi-squared threshold for 3 degrees of freedom (spherical measurement gating)
CHI2_3_99: float = 11.34486673014437
_HAS_ESM_BEARINGS_FIELD: bool = "esm_bearings" in TacticalPicture.__dataclass_fields__


@dataclass(frozen=True)
class CartesianPlot:
    """Cartesian 3D measurement plot (e.g. triangulated ESM or EO/IR)."""

    t: float
    sensor_slot: int
    pos_enu: NDArray[np.float64]
    cov_pos: NDArray[np.float64]
    is_false_plot: bool = False
    est_rcs_m2: float = 0.05


def triangulate_esm_bearings(
    bearings: Sequence[Any],
    sensor_positions: Mapping[int, NDArray[np.float64]],
    *,
    min_cross_angle_deg: float = 5.0,
    max_range_m: float = 25000.0,
    gate_chi2: float = 16.0,
) -> list[CartesianPlot]:
    """Triangulate compatible bearing lines from >= 2 distinct ESM receivers.

    Solves weighted 3D least-squares line intersection ``A p = b`` with weights
    ``w_k = 1 / (r_k * sigma_k)^2``, returning Cartesian plots with covariance ``A^-1``.
    """
    if len(bearings) < 2:
        return []

    valid_items: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64], float, float]] = []
    distinct_receivers: set[int] = set()
    for idx, b in enumerate(bearings):
        rslot = int(b.receiver_slot)
        if rslot not in sensor_positions:
            continue
        s_pos = np.asarray(sensor_positions[rslot], dtype=np.float64)
        az = float(b.bearing_rad)
        el = float(b.elevation_rad)
        sigma = max(float(b.sigma_rad), 1e-4)
        ce = math.cos(el)
        u = np.array([ce * math.cos(az), ce * math.sin(az), math.sin(el)], dtype=np.float64)
        valid_items.append((idx, rslot, s_pos, u, sigma, float(b.t)))
        distinct_receivers.add(rslot)

    if len(distinct_receivers) < 2 or len(valid_items) < 2:
        return []

    sin_min_sq = math.sin(math.radians(float(min_cross_angle_deg))) ** 2
    n_valid = len(valid_items)
    cand_pairs: list[tuple[float, int, int, NDArray[np.float64]]] = []

    for a in range(n_valid):
        _, r_a, s_a, u_a, sig_a, _ = valid_items[a]
        for b_idx in range(a + 1, n_valid):
            _, r_b, s_b, u_b, sig_b, _ = valid_items[b_idx]
            if r_a == r_b:
                continue
            b_dot = float(np.dot(u_a, u_b))
            denom = 1.0 - b_dot * b_dot
            if denom < sin_min_sq:
                continue

            w0 = s_a - s_b
            d_a = float(np.dot(u_a, w0))
            e_b = float(np.dot(u_b, w0))
            t_a = (b_dot * e_b - d_a) / denom
            t_b = (e_b - b_dot * d_a) / denom
            if t_a < 10.0 or t_b < 10.0 or t_a > max_range_m or t_b > max_range_m:
                continue

            p_a = s_a + t_a * u_a
            p_b = s_b + t_b * u_b
            p_mid = 0.5 * (p_a + p_b)

            v_a = p_mid - s_a
            v_b = p_mid - s_b
            ra = float(np.linalg.norm(v_a))
            rb = float(np.linalg.norm(v_b))
            if ra < 10.0 or rb < 10.0:
                continue
            err_a = math.acos(float(np.clip(np.dot(v_a / ra, u_a), -1.0, 1.0)))
            err_b = math.acos(float(np.clip(np.dot(v_b / rb, u_b), -1.0, 1.0)))
            chi2 = (err_a / sig_a) ** 2 + (err_b / sig_b) ** 2
            if chi2 <= gate_chi2:
                cand_pairs.append((chi2, a, b_idx, p_mid))

    if not cand_pairs:
        return []

    cand_pairs.sort(key=lambda item: item[0])
    used = np.zeros(n_valid, dtype=bool)
    out: list[CartesianPlot] = []
    eye3 = np.eye(3, dtype=np.float64)

    for _, a, b_idx, p_mid in cand_pairs:
        if used[a] or used[b_idx]:
            continue
        members = [a, b_idx]
        used_rec = {valid_items[a][1], valid_items[b_idx][1]}

        # Greedily associate additional compatible receivers for >2-receiver fixes
        for c_idx in range(n_valid):
            if used[c_idx] or c_idx in members:
                continue
            _, r_c, s_c, u_c, sig_c, _ = valid_items[c_idx]
            if r_c in used_rec:
                continue
            v_c = p_mid - s_c
            rc = float(np.linalg.norm(v_c))
            if rc < 10.0 or rc > max_range_m:
                continue
            err_c = math.acos(float(np.clip(np.dot(v_c / rc, u_c), -1.0, 1.0)))
            if (err_c / sig_c) ** 2 <= 0.5 * gate_chi2:
                members.append(c_idx)
                used_rec.add(r_c)

        # Two-pass weighted 3D line-intersection least squares
        p_est = p_mid.copy()
        a_mat = np.zeros((3, 3), dtype=np.float64)
        valid_fix = True
        for _ in range(2):
            a_mat.fill(0.0)
            b_vec = np.zeros(3, dtype=np.float64)
            for m_idx in members:
                _, _, s_m, u_m, sig_m, _ = valid_items[m_idx]
                r_m = max(float(np.linalg.norm(p_est - s_m)), 10.0)
                w_m = 1.0 / max((r_m * sig_m) ** 2, 1.0)
                proj = eye3 - np.outer(u_m, u_m)
                a_mat += w_m * proj
                b_vec += w_m * (proj @ s_m)
            eigvals = np.linalg.eigvalsh(a_mat)
            if float(eigvals[0]) <= 1e-12:
                valid_fix = False
                break
            p_est = np.linalg.solve(a_mat, b_vec)

        if not valid_fix or not np.all(np.isfinite(p_est)):
            continue

        # Validate forward-ray constraint and residual after refinement
        chi2_sum = 0.0
        for m_idx in members:
            _, _, s_m, u_m, sig_m, _ = valid_items[m_idx]
            v_m = p_est - s_m
            r_m = float(np.linalg.norm(v_m))
            if r_m < 10.0 or r_m > max_range_m or float(np.dot(v_m, u_m)) <= 0.0:
                valid_fix = False
                break
            err_m = math.acos(float(np.clip(np.dot(v_m / r_m, u_m), -1.0, 1.0)))
            chi2_sum += (err_m / sig_m) ** 2
        if not valid_fix or (chi2_sum / len(members)) > (0.75 * gate_chi2):
            continue

        cov = np.linalg.inv(a_mat)
        cov = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1.0, 1e8)
        cov = (vecs * vals) @ vecs.T
        cov = 0.5 * (cov + cov.T)

        for m_idx in members:
            used[m_idx] = True

        out.append(
            CartesianPlot(
                t=valid_items[members[0]][5],
                sensor_slot=-1,
                pos_enu=p_est,
                cov_pos=cov,
                is_false_plot=False,
                est_rcs_m2=0.05,
            )
        )

    return out


def cv_transition_matrix(dt: float) -> NDArray[np.float64]:
    """Build 6x6 Constant-Velocity state transition matrix ``F(dt)``."""
    f = np.eye(6, dtype=np.float64)
    f[0, 3] = dt
    f[1, 4] = dt
    f[2, 5] = dt
    return f


def cv_process_noise(
    dt: float,
    sigma_a: float,
    model: Literal["cwna", "dwna"] = "cwna",
) -> NDArray[np.float64]:
    """Build 6x6 process noise covariance ``Q(dt, sigma_a)`` for CWNA or DWNA."""
    q_var = float(sigma_a) * float(sigma_a)
    dt2 = dt * dt
    q = np.zeros((6, 6), dtype=np.float64)
    if model == "cwna":
        c_pp = (dt2 * dt) / 3.0 * q_var
        c_pv = 0.5 * dt2 * q_var
        c_vv = dt * q_var
    elif model == "dwna":
        c_pp = 0.25 * (dt2 * dt2) * q_var
        c_pv = 0.5 * (dt2 * dt) * q_var
        c_vv = dt2 * q_var
    else:
        raise ValueError(f"Unknown process noise model: {model!r}")

    idx = np.arange(3)
    q[idx, idx] = c_pp
    q[idx, idx + 3] = c_pv
    q[idx + 3, idx] = c_pv
    q[idx + 3, idx + 3] = c_vv
    return q


def spherical_measurement(
    x: NDArray[np.float64],
    sensor_pos: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute spherical measurement ``h(x) = [r, az, el]`` relative to ``sensor_pos``.

    Supports shape ``(6,)`` -> ``(3,)`` or ``(K, 6)`` -> ``(K, 3)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    single = x_arr.ndim == 1
    if single:
        x_arr = x_arr[None, :]
    s = np.zeros(3, dtype=np.float64) if sensor_pos is None else np.asarray(sensor_pos, float)
    if s.ndim == 1:
        s = s[None, :]

    d = x_arr[:, :3] - s
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    rho = np.hypot(dx, dy)
    r = np.maximum(np.sqrt(rho * rho + dz * dz), 1e-6)
    az = np.arctan2(dy, dx)
    el = np.arctan2(dz, np.maximum(rho, 1e-6))
    out = np.stack([r, az, el], axis=-1)
    return out[0] if single else out


def spherical_jacobian(
    x: NDArray[np.float64],
    sensor_pos: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Analytical 3x6 spherical measurement Jacobian ``H = dh/dx``.

    Supports shape ``(6,)`` -> ``(3, 6)`` or ``(K, 6)`` -> ``(K, 3, 6)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    single = x_arr.ndim == 1
    if single:
        x_arr = x_arr[None, :]
    s = np.zeros(3, dtype=np.float64) if sensor_pos is None else np.asarray(sensor_pos, float)
    if s.ndim == 1:
        s = s[None, :]

    d = x_arr[:, :3] - s
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    rho2 = dx * dx + dy * dy
    rho_raw = np.sqrt(rho2)
    rho = np.maximum(rho_raw, 1e-6)
    rho2_safe = rho * rho
    r2 = rho2 + dz * dz
    r = np.maximum(np.sqrt(r2), 1e-6)
    r2_safe = r * r

    k = x_arr.shape[0]
    h = np.zeros((k, 3, 6), dtype=np.float64)
    h[:, 0, 0] = dx / r
    h[:, 0, 1] = dy / r
    h[:, 0, 2] = dz / r

    # Near the zenith/nadir pole (rho < 1e-2 m or cos(el) < 1e-3), azimuth is
    # singular/unobservable; skip the azimuth row so S remains well-conditioned.
    pole_mask = (rho_raw < 1e-2) | (rho_raw < 1e-3 * r)
    az_valid = ~pole_mask
    if np.any(az_valid):
        h[az_valid, 1, 0] = -dy[az_valid] / rho2_safe[az_valid]
        h[az_valid, 1, 1] = dx[az_valid] / rho2_safe[az_valid]

    denom_el = rho * r2_safe
    h[:, 2, 0] = -(dx * dz) / denom_el
    h[:, 2, 1] = -(dy * dz) / denom_el
    h[:, 2, 2] = rho / r2_safe
    return h[0] if single else h


def spherical_to_cartesian_cov(
    r: float,
    az: float,
    el: float,
    r_sph: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Transform 3x3 spherical measurement covariance to ENU Cartesian covariance."""
    el_safe = max(-0.499 * math.pi, min(0.499 * math.pi, float(el)))
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el_safe), math.sin(el_safe)
    j = np.array(
        [
            [ce * ca, -r * ce * sa, -r * se * ca],
            [ce * sa, r * ce * ca, -r * se * sa],
            [se, 0.0, r * ce],
        ],
        dtype=np.float64,
    )
    cov = j @ r_sph @ j.T
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[0]) < 1e-9:
        eigvals = np.maximum(eigvals, 1e-9)
        cov = (eigvecs * eigvals) @ eigvecs.T
        cov = 0.5 * (cov + cov.T)
    return cov


def _joseph_update_batch(
    x: NDArray[np.float64],
    p: NDArray[np.float64],
    nu: NDArray[np.float64],
    h: NDArray[np.float64],
    r_mat: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized Joseph-form EKF update for ``B`` tracks."""
    b = x.shape[0]
    hp = np.einsum("bij,bjk->bik", h, p)  # (B, 3, 6)
    s = np.einsum("bik,bjk->bij", hp, h) + r_mat  # (B, 3, 3)
    k_gain = np.linalg.solve(s, hp).swapaxes(-1, -2)  # (B, 6, 3)
    x_upd = x + np.einsum("bij,bj->bi", k_gain, nu)

    eye6 = np.eye(6, dtype=np.float64)[None, :, :]
    i_kh = eye6 - np.einsum("bij,bjk->bik", k_gain, h)  # (B, 6, 6)
    p_upd = (
        np.einsum("bij,bjk,blk->bil", i_kh, p, i_kh)
        + np.einsum("bij,bjk,blk->bil", k_gain, r_mat, k_gain)
    )
    p_upd = 0.5 * (p_upd + np.swapaxes(p_upd, -1, -2))
    eigvals = np.linalg.eigvalsh(p_upd)
    if float(np.min(eigvals)) < 1e-9:
        vals, vecs = np.linalg.eigh(p_upd)
        bad = vals[:, 0] < 1e-9
        if np.any(bad):
            vals_b = np.maximum(vals[bad], 1e-9)
            p_fixed = np.einsum("bij,bj,bkj->bik", vecs[bad], vals_b, vecs[bad])
            p_upd[bad] = 0.5 * (p_fixed + np.swapaxes(p_fixed, -1, -2))
    assert p_upd.shape == (b, 6, 6)
    return x_upd, p_upd


class CvEkfTracker:
    """Vectorized 6-state Constant-Velocity EKF multi-target tracker (SPEC §5.1).

    Preallocates fixed track buffers up to ``max_tracks`` and supports both
    standalone EKF predict/update calls (spherical or Cartesian) and full
    scan-based plot association, M-of-N confirmation, coasting, and C2 latency.
    """

    def __init__(
        self,
        max_tracks: int = 128,
        sigma_a: float = 6.0,
        process_noise_model: Literal["cwna", "dwna"] = "cwna",
        gate_chi2: float = CHI2_3_99,
        m_confirm: int = 3,
        n_window: int = 5,
        max_coast_scans: int = 4,
        coast_timeout_s: float = 3.0,
        init_vel_sigma_mps: float = 40.0,
        c2_latency_mu: float = 0.0,
        c2_latency_sigma: float = 0.35,
        c2_min_s: float = 0.0,
        c2_max_s: float = 4.0,
        c2_latency_cfg: C2LatencyConfig | None = None,
        decoy_rcs_threshold_m2: float = 0.0,
        rcs_ema_alpha: float = 0.3,
    ) -> None:
        self.max_tracks = int(max_tracks)
        self.sigma_a = float(sigma_a)
        self.process_noise_model: Literal["cwna", "dwna"] = process_noise_model
        self.gate_chi2 = float(gate_chi2)
        self.m_confirm = int(m_confirm)
        self.n_window = int(max(n_window, m_confirm))
        self.max_coast_scans = int(max_coast_scans)
        self.coast_timeout_s = float(coast_timeout_s)
        self.init_vel_sigma_mps = float(init_vel_sigma_mps)

        self.c2_latency_mu = float(c2_latency_mu)
        self.c2_latency_sigma = float(c2_latency_sigma)
        self.c2_min_s = float(c2_min_s)
        self.c2_max_s = float(c2_max_s)
        self.c2_latency_cfg = c2_latency_cfg
        self.decoy_rcs_threshold_m2 = float(decoy_rcs_threshold_m2)
        self.rcs_ema_alpha = float(np.clip(rcs_ema_alpha, 0.0, 1.0))

        # Preallocated track arrays
        n = self.max_tracks
        self.active: NDArray[np.bool_] = np.zeros(n, dtype=np.bool_)
        self.track_id: NDArray[np.int32] = np.zeros(n, dtype=np.int32)
        self.x: NDArray[np.float64] = np.zeros((n, 6), dtype=np.float64)
        self.P: NDArray[np.float64] = np.zeros((n, 6, 6), dtype=np.float64)
        self.hit_history: NDArray[np.uint32] = np.zeros(n, dtype=np.uint32)
        self.confirmed: NDArray[np.bool_] = np.zeros(n, dtype=np.bool_)
        self.coast_scans: NDArray[np.int32] = np.zeros(n, dtype=np.int32)
        self.last_update_t: NDArray[np.float64] = np.zeros(n, dtype=np.float64)
        self.t_authorized: NDArray[np.float64] = np.zeros(n, dtype=np.float64)
        self.is_false_track: NDArray[np.bool_] = np.zeros(n, dtype=np.bool_)
        self.est_rcs_m2: NDArray[np.float64] = np.zeros(n, dtype=np.float64)

        self._next_track_id: int = 1
        self._last_predict_t: float = 0.0

    def reset(self) -> None:
        """Deterministically zero all track slots, IDs, bit histories, covariances, and timers."""
        self.active.fill(False)
        self.track_id.fill(0)
        self.x.fill(0.0)
        self.P.fill(0.0)
        self.hit_history.fill(0)
        self.confirmed.fill(False)
        self.coast_scans.fill(0)
        self.last_update_t.fill(0.0)
        self.t_authorized.fill(0.0)
        self.is_false_track.fill(False)
        self.est_rcs_m2.fill(0.0)
        self._next_track_id = 1
        self._last_predict_t = 0.0

    @property
    def num_active(self) -> int:
        return int(np.count_nonzero(self.active))

    def _clear_slot(self, slot: int) -> None:
        self.active[slot] = False
        self.track_id[slot] = 0
        self.x[slot].fill(0.0)
        self.P[slot].fill(0.0)
        self.hit_history[slot] = 0
        self.confirmed[slot] = False
        self.coast_scans[slot] = 0
        self.last_update_t[slot] = 0.0
        self.t_authorized[slot] = 0.0
        self.is_false_track[slot] = False
        self.est_rcs_m2[slot] = 0.0

    def _sample_c2_delay(self, c2_rng: np.random.Generator | None) -> float:
        if self.c2_latency_cfg is not None:
            cfg = self.c2_latency_cfg
            if cfg.max_s <= 0.0:
                return 0.0
            if c2_rng is None:
                raw = math.exp(cfg.mu_log)
            else:
                raw = float(c2_rng.lognormal(mean=cfg.mu_log, sigma=cfg.sigma_log))
            return float(np.clip(raw, cfg.min_s, cfg.max_s))

        if self.c2_latency_mu <= 0.0:
            return 0.0
        if c2_rng is None:
            raw = self.c2_latency_mu
        else:
            raw = float(
                c2_rng.lognormal(mean=math.log(self.c2_latency_mu), sigma=self.c2_latency_sigma)
            )
        return float(np.clip(raw, self.c2_min_s, self.c2_max_s))

    def initiate_track(
        self,
        x0: NDArray[np.float64],
        p0: NDArray[np.float64],
        t: float = 0.0,
        c2_rng: np.random.Generator | None = None,
        is_false: bool = False,
        confirmed_override: bool | None = None,
        est_rcs_m2: float = 0.0,
    ) -> int:
        """Allocate and initialize a track slot directly. Returns slot index or ``-1``."""
        free = np.flatnonzero(~self.active)
        if free.size == 0:
            return -1
        slot = int(free[0])
        self.active[slot] = True
        self.track_id[slot] = self._next_track_id
        self._next_track_id += 1
        self.x[slot] = np.asarray(x0, dtype=np.float64)
        p_arr = np.asarray(p0, dtype=np.float64)
        self.P[slot] = 0.5 * (p_arr + p_arr.T)
        self.hit_history[slot] = 1
        self.coast_scans[slot] = 0
        self.last_update_t[slot] = float(t)
        self.is_false_track[slot] = bool(is_false)
        self.est_rcs_m2[slot] = max(0.0, float(est_rcs_m2))

        is_conf = (self.m_confirm <= 1) if confirmed_override is None else bool(confirmed_override)
        self.confirmed[slot] = is_conf
        if is_conf:
            self.t_authorized[slot] = float(t) + self._sample_c2_delay(c2_rng)
        else:
            self.t_authorized[slot] = np.inf
        return slot

    def predict(
        self,
        dt: float,
        sigma_a: float | None = None,
        q_override: NDArray[np.float64] | None = None,
    ) -> None:
        """Vectorized CV prediction across all active track slots."""
        if dt <= 0.0:
            return
        act = np.flatnonzero(self.active)
        if act.size == 0:
            return

        f = cv_transition_matrix(dt)
        q = (
            np.asarray(q_override, dtype=np.float64)
            if q_override is not None
            else cv_process_noise(
                dt,
                self.sigma_a if sigma_a is None else float(sigma_a),
                model=self.process_noise_model,
            )
        )
        self.x[act] = self.x[act] @ f.T
        p_pred = f @ self.P[act] @ f.T + q[None, :, :]
        self.P[act] = 0.5 * (p_pred + np.swapaxes(p_pred, -1, -2))

    def update_tracks_batch(
        self,
        slots: NDArray[np.int32] | list[int],
        z: NDArray[np.float64],
        r_mat: NDArray[np.float64],
        sensor_pos: NDArray[np.float64] | None = None,
        meas_space: Literal["spherical", "cartesian"] = "spherical",
        t: float | None = None,
    ) -> None:
        """Vectorized Joseph-form measurement update for a batch of track slots."""
        slot_arr = np.asarray(slots, dtype=np.int32)
        b = slot_arr.shape[0]
        if b == 0:
            return

        z_arr = np.asarray(z, dtype=np.float64)
        r_arr = np.asarray(r_mat, dtype=np.float64)
        if r_arr.ndim == 2:
            r_arr = np.broadcast_to(r_arr[None, :, :], (b, 3, 3)).copy()

        x_sub = self.x[slot_arr]
        p_sub = self.P[slot_arr]

        if meas_space == "spherical":
            s_arr = (
                np.zeros((b, 3), dtype=np.float64)
                if sensor_pos is None
                else np.asarray(sensor_pos, dtype=np.float64)
            )
            if s_arr.ndim == 1:
                s_arr = np.broadcast_to(s_arr[None, :], (b, 3))
            z_pred = spherical_measurement(x_sub, s_arr)
            h_sub = spherical_jacobian(x_sub, s_arr)
            nu = z_arr - z_pred
            nu[:, 1] = wrap_pi(nu[:, 1])
            nu[:, 2] = wrap_pi(nu[:, 2])
            d_sub = x_sub[:, :3] - s_arr
            rho_sub = np.hypot(d_sub[:, 0], d_sub[:, 1])
            r_sub = np.maximum(np.sqrt(rho_sub * rho_sub + d_sub[:, 2] ** 2), 1e-6)
            pole_sub = (rho_sub < 1e-2) | (rho_sub < 1e-3 * r_sub)
            if np.any(pole_sub):
                nu[pole_sub, 1] = 0.0
        elif meas_space == "cartesian":
            h_sub = np.zeros((b, 3, 6), dtype=np.float64)
            h_sub[:, 0, 0] = 1.0
            h_sub[:, 1, 1] = 1.0
            h_sub[:, 2, 2] = 1.0
            nu = z_arr - x_sub[:, :3]
        else:
            raise ValueError(f"Unknown measurement space: {meas_space!r}")

        x_upd, p_upd = _joseph_update_batch(x_sub, p_sub, nu, h_sub, r_arr)
        self.x[slot_arr] = x_upd
        self.P[slot_arr] = p_upd
        if t is not None:
            self.last_update_t[slot_arr] = float(t)

    def update_track(
        self,
        slot: int,
        z: NDArray[np.float64],
        r_mat: NDArray[np.float64],
        sensor_pos: NDArray[np.float64] | None = None,
        meas_space: Literal["spherical", "cartesian"] = "spherical",
        t: float | None = None,
    ) -> None:
        """Single-track Joseph-form EKF measurement update."""
        self.update_tracks_batch(
            slots=np.array([slot], dtype=np.int32),
            z=np.asarray(z, dtype=np.float64)[None, :],
            r_mat=np.asarray(r_mat, dtype=np.float64)[None, :, :],
            sensor_pos=sensor_pos,
            meas_space=meas_space,
            t=t,
        )

    def step_scan(
        self,
        t: float,
        plots: list[Any],
        c2_rng: np.random.Generator | None = None,
        *,
        min_coast_dt_s: float = 0.0,
    ) -> list[tuple[int, int]]:
        """Run one scan cycle: predict, Mahalanobis gate, GNN, update, M-of-N, coast, initiate.

        Returns list of ``(track_id, track_slot)`` newly confirmed on this scan.
        """
        dt = max(0.0, float(t) - self._last_predict_t)
        if dt > 0.0:
            self.predict(dt)
        self._last_predict_t = float(t)

        act_slots = np.flatnonzero(self.active)
        k_act = int(act_slots.size)
        m_plots = len(plots)

        matched_track_local: list[int] = []
        matched_plot_idx: list[int] = []
        unmatched_plots = set(range(m_plots))

        if k_act > 0 and m_plots > 0:
            x_act = self.x[act_slots]
            p_act = self.P[act_slots]

            s_pos = np.stack([np.asarray(p.sensor_pos, dtype=np.float64) for p in plots], axis=0)
            z_meas = np.array(
                [[p.range_m, p.az_rad, p.el_rad] for p in plots],
                dtype=np.float64,
            )
            r_meas = np.zeros((m_plots, 3, 3), dtype=np.float64)
            r_meas[:, 0, 0] = [float(p.sigma_r_m) ** 2 for p in plots]
            r_meas[:, 1, 1] = [float(p.sigma_az_rad) ** 2 for p in plots]
            r_meas[:, 2, 2] = [float(p.sigma_el_rad) ** 2 for p in plots]

            # Pairwise spherical prediction & Jacobian (K, M, ...)
            d = x_act[:, None, :3] - s_pos[None, :, :]
            dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
            rho2 = dx * dx + dy * dy
            rho_raw = np.sqrt(rho2)
            rho = np.maximum(rho_raw, 1e-6)
            rho2_safe = rho * rho
            r2 = rho2 + dz * dz
            r = np.maximum(np.sqrt(r2), 1e-6)
            r2_safe = r * r

            z_pred = np.stack(
                [r, np.arctan2(dy, dx), np.arctan2(dz, rho)],
                axis=-1,
            )
            h_pair = np.zeros((k_act, m_plots, 3, 6), dtype=np.float64)
            h_pair[..., 0, 0] = dx / r
            h_pair[..., 0, 1] = dy / r
            h_pair[..., 0, 2] = dz / r
            pole_mask = (rho_raw < 1e-2) | (rho_raw < 1e-3 * r)
            az_valid = ~pole_mask
            if np.any(az_valid):
                h_pair[az_valid, 1, 0] = -dy[az_valid] / rho2_safe[az_valid]
                h_pair[az_valid, 1, 1] = dx[az_valid] / rho2_safe[az_valid]
            denom_el = rho * r2_safe
            h_pair[..., 2, 0] = -(dx * dz) / denom_el
            h_pair[..., 2, 1] = -(dy * dz) / denom_el
            h_pair[..., 2, 2] = rho / r2_safe

            nu_pair = z_meas[None, :, :] - z_pred
            nu_pair[..., 1] = wrap_pi(nu_pair[..., 1])
            nu_pair[..., 2] = wrap_pi(nu_pair[..., 2])
            if np.any(pole_mask):
                nu_pair[pole_mask, 1] = 0.0

            hp_pair = np.einsum("kmij,kjl->kmil", h_pair, p_act)
            s_pair = np.einsum("kmil,kmjl->kmij", hp_pair, h_pair) + r_meas[None, :, :, :]
            s_inv_nu = np.linalg.solve(s_pair, nu_pair[..., None])[..., 0]
            d2 = np.sum(nu_pair * s_inv_nu, axis=-1)

            cost = np.where(d2 <= self.gate_chi2, d2, np.inf)
            max_pairs = min(k_act, m_plots)
            for _ in range(max_pairs):
                flat_idx = int(np.argmin(cost))
                ki, mj = divmod(flat_idx, m_plots)
                if not math.isfinite(float(cost[ki, mj])):
                    break
                matched_track_local.append(ki)
                matched_plot_idx.append(mj)
                unmatched_plots.discard(mj)
                cost[ki, :] = np.inf
                cost[:, mj] = np.inf

            if matched_track_local:
                ki_arr = np.asarray(matched_track_local, dtype=np.int32)
                mj_arr = np.asarray(matched_plot_idx, dtype=np.int32)
                upd_slots = act_slots[ki_arr]
                x_upd, p_upd = _joseph_update_batch(
                    x=x_act[ki_arr],
                    p=p_act[ki_arr],
                    nu=nu_pair[ki_arr, mj_arr],
                    h=h_pair[ki_arr, mj_arr],
                    r_mat=r_meas[mj_arr],
                )
                self.x[upd_slots] = x_upd
                self.P[upd_slots] = p_upd

        # Update M-of-N histories & track confirmations
        newly_confirmed: list[tuple[int, int]] = []
        bit_mask = (1 << self.n_window) - 1
        local_to_plot = dict(zip(matched_track_local, matched_plot_idx, strict=True))

        for local_i, slot in enumerate(act_slots):
            slot_i = int(slot)
            if local_i in local_to_plot:
                plot_idx = local_to_plot[local_i]
                plot = plots[plot_idx]
                self.hit_history[slot_i] = ((int(self.hit_history[slot_i]) << 1) | 1) & bit_mask
                self.coast_scans[slot_i] = 0
                self.last_update_t[slot_i] = float(t)
                if not bool(getattr(plot, "is_false_plot", False)):
                    self.is_false_track[slot_i] = False
                plot_rcs = max(0.0, float(getattr(plot, "rcs_est_m2", 0.0)))
                if self.est_rcs_m2[slot_i] <= 0.0:
                    self.est_rcs_m2[slot_i] = plot_rcs
                elif plot_rcs > 0.0:
                    alpha = self.rcs_ema_alpha
                    self.est_rcs_m2[slot_i] = (
                        (1.0 - alpha) * self.est_rcs_m2[slot_i] + alpha * plot_rcs
                    )

                if not self.confirmed[slot_i]:
                    hits = int(self.hit_history[slot_i]).bit_count()
                    if hits >= self.m_confirm:
                        self.confirmed[slot_i] = True
                        self.t_authorized[slot_i] = float(t) + self._sample_c2_delay(c2_rng)
                        newly_confirmed.append((int(self.track_id[slot_i]), slot_i))
            else:
                if min_coast_dt_s <= 0.0 or (
                    float(t) - float(self.last_update_t[slot_i]) >= min_coast_dt_s - 1e-9
                ):
                    self.hit_history[slot_i] = (int(self.hit_history[slot_i]) << 1) & bit_mask
                    self.coast_scans[slot_i] += 1
                    if (
                        self.coast_scans[slot_i] > self.max_coast_scans
                        or (float(t) - float(self.last_update_t[slot_i])) > self.coast_timeout_s
                    ):
                        self._clear_slot(slot_i)

        # Initiate tracks on unassociated plots
        vel_var = self.init_vel_sigma_mps * self.init_vel_sigma_mps
        for mj in sorted(unmatched_plots):
            plot = plots[mj]
            pos_enu = np.asarray(plot.pos_enu, dtype=np.float64)
            x0 = np.array([pos_enu[0], pos_enu[1], pos_enu[2], 0.0, 0.0, 0.0], dtype=np.float64)

            r_sph = np.diag(
                [
                    float(plot.sigma_r_m) ** 2,
                    float(plot.sigma_az_rad) ** 2,
                    float(plot.sigma_el_rad) ** 2,
                ]
            )
            p_pos = spherical_to_cartesian_cov(
                float(plot.range_m),
                float(plot.az_rad),
                float(plot.el_rad),
                r_sph,
            )
            p0 = np.zeros((6, 6), dtype=np.float64)
            p0[:3, :3] = p_pos
            p0[3, 3] = vel_var
            p0[4, 4] = vel_var
            p0[5, 5] = vel_var

            slot_new = self.initiate_track(
                x0=x0,
                p0=p0,
                t=t,
                c2_rng=c2_rng,
                is_false=bool(getattr(plot, "is_false_plot", False)),
                est_rcs_m2=max(0.0, float(getattr(plot, "rcs_est_m2", 0.0))),
            )
            if slot_new >= 0 and self.confirmed[slot_new]:
                newly_confirmed.append((int(self.track_id[slot_new]), slot_new))

        return newly_confirmed

    def step_cartesian_plots(
        self,
        t: float,
        plots: Sequence[Any],
        *,
        c2_rng: np.random.Generator | None = None,
        coast_unmatched: bool = False,
    ) -> list[tuple[int, int]]:
        """Fuse Cartesian 3D plots (EO/IR or triangulated ESM) into CV-EKF tracks."""
        dt = max(0.0, float(t) - self._last_predict_t)
        if dt > 0.0:
            self.predict(dt)
        self._last_predict_t = float(t)

        act_slots = np.flatnonzero(self.active)
        k_act = int(act_slots.size)
        m_plots = len(plots)

        matched_track_local: list[int] = []
        matched_plot_idx: list[int] = []
        unmatched_plots = set(range(m_plots))

        if k_act > 0 and m_plots > 0:
            x_act = self.x[act_slots]
            p_act = self.P[act_slots]
            z_meas = np.stack([np.asarray(p.pos_enu, dtype=np.float64) for p in plots], axis=0)
            r_meas = np.stack([np.asarray(p.cov_pos, dtype=np.float64) for p in plots], axis=0)

            nu_pair = z_meas[None, :, :] - x_act[:, None, :3]  # (K, M, 3)
            s_pair = p_act[:, None, :3, :3] + r_meas[None, :, :, :]  # (K, M, 3, 3)
            s_inv_nu = np.linalg.solve(s_pair, nu_pair[..., None])[..., 0]
            d2 = np.sum(nu_pair * s_inv_nu, axis=-1)

            cost = np.where(d2 <= self.gate_chi2, d2, np.inf)
            max_pairs = min(k_act, m_plots)
            for _ in range(max_pairs):
                flat_idx = int(np.argmin(cost))
                ki, mj = divmod(flat_idx, m_plots)
                if not math.isfinite(float(cost[ki, mj])):
                    break
                matched_track_local.append(ki)
                matched_plot_idx.append(mj)
                unmatched_plots.discard(mj)
                cost[ki, :] = np.inf
                cost[:, mj] = np.inf

            if matched_track_local:
                ki_arr = np.asarray(matched_track_local, dtype=np.int32)
                mj_arr = np.asarray(matched_plot_idx, dtype=np.int32)
                upd_slots = act_slots[ki_arr]
                self.update_tracks_batch(
                    slots=upd_slots,
                    z=z_meas[mj_arr],
                    r_mat=r_meas[mj_arr],
                    meas_space="cartesian",
                    t=t,
                )

        newly_confirmed: list[tuple[int, int]] = []
        bit_mask = (1 << self.n_window) - 1
        local_to_plot = dict(zip(matched_track_local, matched_plot_idx, strict=True))

        for local_i, slot in enumerate(act_slots):
            slot_i = int(slot)
            if local_i in local_to_plot:
                plot = plots[local_to_plot[local_i]]
                self.hit_history[slot_i] = ((int(self.hit_history[slot_i]) << 1) | 1) & bit_mask
                self.coast_scans[slot_i] = 0
                self.last_update_t[slot_i] = float(t)
                if not bool(getattr(plot, "is_false_plot", False)):
                    self.is_false_track[slot_i] = False
                if self.est_rcs_m2[slot_i] <= 0.0:
                    plot_rcs = max(0.0, float(getattr(plot, "est_rcs_m2", 0.0)))
                    if plot_rcs > 0.0:
                        self.est_rcs_m2[slot_i] = plot_rcs

                if not self.confirmed[slot_i]:
                    hits = int(self.hit_history[slot_i]).bit_count()
                    if hits >= self.m_confirm:
                        self.confirmed[slot_i] = True
                        self.t_authorized[slot_i] = float(t) + self._sample_c2_delay(c2_rng)
                        newly_confirmed.append((int(self.track_id[slot_i]), slot_i))
            elif coast_unmatched:
                self.hit_history[slot_i] = (int(self.hit_history[slot_i]) << 1) & bit_mask
                self.coast_scans[slot_i] += 1
                if (
                    self.coast_scans[slot_i] > self.max_coast_scans
                    or (float(t) - float(self.last_update_t[slot_i])) > self.coast_timeout_s
                ):
                    self._clear_slot(slot_i)

        vel_var = self.init_vel_sigma_mps * self.init_vel_sigma_mps
        for mj in sorted(unmatched_plots):
            plot = plots[mj]
            pos_enu = np.asarray(plot.pos_enu, dtype=np.float64)
            x0 = np.array([pos_enu[0], pos_enu[1], pos_enu[2], 0.0, 0.0, 0.0], dtype=np.float64)
            p0 = np.zeros((6, 6), dtype=np.float64)
            p0[:3, :3] = np.asarray(plot.cov_pos, dtype=np.float64)
            p0[3, 3] = vel_var
            p0[4, 4] = vel_var
            p0[5, 5] = vel_var

            slot_new = self.initiate_track(
                x0=x0,
                p0=p0,
                t=t,
                c2_rng=c2_rng,
                is_false=bool(getattr(plot, "is_false_plot", False)),
                est_rcs_m2=max(0.0, float(getattr(plot, "est_rcs_m2", 0.0))),
            )
            if slot_new >= 0 and self.confirmed[slot_new]:
                newly_confirmed.append((int(self.track_id[slot_new]), slot_new))

        return newly_confirmed

    def _compute_confidence(self, act: NDArray[np.intp]) -> NDArray[np.float64]:
        n = int(act.size)
        conf = np.empty(n, dtype=np.float64)
        m_req = max(self.m_confirm, 1)
        n_win = max(self.n_window, 1)
        for idx, slot_np in enumerate(act):
            slot = int(slot_np)
            hits = int(self.hit_history[slot]).bit_count()
            if not self.confirmed[slot]:
                conf[idx] = min(0.49, 0.45 * (hits / m_req))
            else:
                coast_pen = 0.1 * min(int(self.coast_scans[slot]), 5)
                score = 0.5 + 0.5 * (hits / n_win) - coast_pen
                conf[idx] = float(np.clip(score, 0.0, 1.0))
        return conf

    def to_picture(
        self,
        t: float,
        esm_bearings: Sequence[Any] = (),
    ) -> TacticalPicture:
        """Export current active tracks to an immutable ``TacticalPicture``."""
        act = np.flatnonzero(self.active)
        if act.size == 0:
            if _HAS_ESM_BEARINGS_FIELD and esm_bearings:
                return TacticalPicture(
                    t_published=float(t),
                    track_id=np.zeros(0, dtype=np.int32),
                    pos=np.zeros((0, 3), dtype=np.float64),
                    vel=np.zeros((0, 3), dtype=np.float64),
                    cov_pos=np.zeros((0, 3, 3), dtype=np.float64),
                    t_update=np.zeros(0, dtype=np.float64),
                    t_authorized=np.zeros(0, dtype=np.float64),
                    confirmed=np.zeros(0, dtype=np.bool_),
                    is_false_track=np.zeros(0, dtype=np.bool_),
                    assigned_effector=np.zeros(0, dtype=np.int32),
                    est_rcs_m2=np.zeros(0, dtype=np.float64),
                    confidence=np.zeros(0, dtype=np.float64),
                    is_decoy=np.zeros(0, dtype=np.bool_),
                    esm_bearings=tuple(esm_bearings),
                )
            return TacticalPicture.empty(t=float(t))
        n = int(act.size)
        est_rcs = self.est_rcs_m2[act].copy()
        conf = self._compute_confidence(act)
        is_decoy = (
            est_rcs > self.decoy_rcs_threshold_m2
            if self.decoy_rcs_threshold_m2 > 0.0
            else np.zeros(n, dtype=np.bool_)
        )
        kwargs: dict[str, Any] = {}
        if _HAS_ESM_BEARINGS_FIELD:
            kwargs["esm_bearings"] = tuple(esm_bearings)
        return TacticalPicture(
            t_published=float(t),
            track_id=self.track_id[act].copy(),
            pos=self.x[act, :3].copy(),
            vel=self.x[act, 3:6].copy(),
            cov_pos=self.P[act, :3, :3].copy(),
            t_update=np.full(n, float(t), dtype=np.float64),
            t_authorized=self.t_authorized[act].copy(),
            confirmed=self.confirmed[act].copy(),
            is_false_track=self.is_false_track[act].copy(),
            assigned_effector=np.full(n, -1, dtype=np.int32),
            est_rcs_m2=est_rcs,
            confidence=conf,
            is_decoy=is_decoy,
            **kwargs,
        )


@dataclass
class _RadarSchedule:
    slot: int
    period_ticks: int


class TrackerStage:
    """Engine stage wrapping ``CvEkfTracker`` with multi-sensor fusion & double buffering."""

    name: str = "tracker"

    def __init__(
        self,
        compiled: CompiledScenario | None = None,
        max_tracks: int = 128,
        sigma_a: float = 6.0,
        max_coast_scans: int = 4,
        coast_timeout_s: float = 3.0,
    ) -> None:
        self.max_tracks = int(max_tracks)
        self.sigma_a = float(sigma_a)
        self.max_coast_scans = int(max_coast_scans)
        self.coast_timeout_s = float(coast_timeout_s)
        self.tracker = CvEkfTracker(
            max_tracks=self.max_tracks,
            sigma_a=self.sigma_a,
            max_coast_scans=self.max_coast_scans,
            coast_timeout_s=self.coast_timeout_s,
        )
        self._schedules: list[_RadarSchedule] = []
        self._fallback_period_ticks: int = 25
        self._min_coast_dt_s: float = 0.0
        self._esm_mast_heights: dict[int, float] = {}
        self._has_passive_sensors: bool = False
        self._compiled_id: int | None = None
        if compiled is not None:
            self._configure(compiled)

    def _configure(self, compiled: CompiledScenario) -> None:
        blue = compiled.scenario.blue
        dt = float(compiled.scenario.sim.dt)
        self.tracker = CvEkfTracker(
            max_tracks=self.max_tracks,
            sigma_a=self.sigma_a,
            m_confirm=blue.tracker_m,
            n_window=blue.tracker_n,
            max_coast_scans=self.max_coast_scans,
            coast_timeout_s=self.coast_timeout_s,
            c2_latency_cfg=blue.c2_latency,
            decoy_rcs_threshold_m2=blue.decoy_rcs_threshold_m2,
        )
        schedules: list[_RadarSchedule] = []
        esm_masts: dict[int, float] = {}
        has_eoir = False

        for ent in compiled.entities:
            scfg = ent.site_config
            if scfg is None:
                continue
            if scfg.radar is not None and scfg.radar.enabled:
                period = max(1, round(1.0 / (float(scfg.radar.scan_hz) * dt)))
                schedules.append(_RadarSchedule(slot=ent.slot, period_ticks=period))
            if scfg.esm is not None and scfg.esm.enabled:
                esm_masts[ent.slot] = max(
                    float(scfg.esm.sensor_mast_height_m), float(scfg.mast_height_m)
                )
            if scfg.eoir is not None and scfg.eoir.enabled:
                has_eoir = True

        self._schedules = schedules
        periods = {s.period_ticks for s in schedules}
        self._min_coast_dt_s = max(periods) * dt if len(periods) > 1 else 0.0
        self._esm_mast_heights = esm_masts
        self._has_passive_sensors = bool(esm_masts) or has_eoir
        self._fallback_period_ticks = (
            min(periods) if schedules else max(1, round(0.2 / dt))
        )
        self._compiled_id = id(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        """Reset tracker state deterministically for a new episode."""
        if self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        else:
            self.tracker.reset()

    def _is_scan_tick(self, ctx: EpisodeContext) -> bool:
        if ctx.plots.radar_plots or ctx.plots.eoir_plots or ctx.plots.esm_bearings:
            return True
        tick = ctx.tick
        state = ctx.state
        for sched in self._schedules:
            if (tick % sched.period_ticks == 0) and bool(
                state.alive[sched.slot] and state.active[sched.slot]
            ):
                return True
        return bool(self.tracker.num_active > 0 and (tick % self._fallback_period_ticks == 0))

    def step(self, ctx: EpisodeContext) -> None:
        """Advance EKF tracks across radar, EO/IR, and triangulated ESM; publish picture."""
        if not self._is_scan_tick(ctx):
            return

        tick = ctx.tick
        state = ctx.state
        has_radar_plots = bool(ctx.plots.radar_plots)
        has_eoir_plots = bool(ctx.plots.eoir_plots)
        has_esm = bool(ctx.plots.esm_bearings)

        any_radar_alive = False
        radar_scan_due = False
        for sched in self._schedules:
            if bool(state.alive[sched.slot] and state.active[sched.slot]):
                any_radar_alive = True
                if tick % sched.period_ticks == 0:
                    radar_scan_due = True

        fallback_coast_due = (
            not any_radar_alive
            and self.tracker.num_active > 0
            and (tick % self._fallback_period_ticks == 0)
        )

        newly_confirmed: list[tuple[int, int]] = []
        if has_radar_plots or radar_scan_due or (self._schedules and fallback_coast_due):
            coast_dt = self._min_coast_dt_s if any_radar_alive else 0.0
            newly_confirmed.extend(
                self.tracker.step_scan(
                    t=ctx.t,
                    plots=ctx.plots.radar_plots,
                    c2_rng=ctx.rng.c2_latency,
                    min_coast_dt_s=coast_dt,
                )
            )

        cartesian_plots: list[Any] = list(ctx.plots.eoir_plots) if has_eoir_plots else []
        if has_esm and len(ctx.plots.esm_bearings) >= 2:
            sensor_positions: dict[int, NDArray[np.float64]] = {}
            for b in ctx.plots.esm_bearings:
                rslot = int(b.receiver_slot)
                if rslot not in sensor_positions:
                    spos = state.pos[rslot].copy()
                    spos[2] += self._esm_mast_heights.get(rslot, 0.0)
                    sensor_positions[rslot] = spos
            cartesian_plots.extend(
                triangulate_esm_bearings(ctx.plots.esm_bearings, sensor_positions)
            )

        if cartesian_plots:
            newly_confirmed.extend(
                self.tracker.step_cartesian_plots(
                    t=ctx.t,
                    plots=cartesian_plots,
                    c2_rng=ctx.rng.c2_latency,
                    coast_unmatched=(not self._schedules and fallback_coast_due),
                )
            )
        elif not self._schedules and fallback_coast_due:
            self.tracker.step_cartesian_plots(
                t=ctx.t,
                plots=[],
                c2_rng=ctx.rng.c2_latency,
                coast_unmatched=True,
            )
        elif has_esm and self.tracker.num_active > 0:
            dt_pred = max(0.0, float(ctx.t) - self.tracker._last_predict_t)
            if dt_pred > 0.0:
                self.tracker.predict(dt_pred)
                self.tracker._last_predict_t = float(ctx.t)

        for track_id, slot in newly_confirmed:
            ctx.events.emit(
                EventType.TRACK_CONFIRMED,
                t=ctx.t,
                tick=ctx.tick,
                slot=int(track_id),
                pos=self.tracker.x[slot, :3].tolist(),
                t_authorized=float(self.tracker.t_authorized[slot]),
            )
        ctx.picture_pending = self.tracker.to_picture(
            ctx.t, esm_bearings=tuple(ctx.plots.esm_bearings)
        )
