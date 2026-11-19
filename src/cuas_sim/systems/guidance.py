"""Unified engagement gate (can_engage), 3D ProNav, and terminal seeker (SPEC §2.3, §5.4).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cuas_sim.command.picture import EffectorView, GateResult
from cuas_sim.command.schemas import BlueDefenseOrder, WcsMode


def can_engage(
    effector_state: EffectorView,
    track_state: dict[str, Any] | NDArray[np.float64] | Any,
    defense_order: BlueDefenseOrder,
    terrain: Any = None,
    *,
    viewshed_visible: bool | None = None,
) -> GateResult:
    """Single source of truth engagement gate called by observation, fire control, and metrics.

    Checks:
    1. WCS posture (WEAPONS_HOLD -> reject; WEAPONS_TIGHT -> confirmed, authorized, non-decoy,
       high-confidence classification).
    2. Track confirmation & C2 authorization (if provided on track_state).
    3. Effector alive, ammo > 0, cooldown_s <= 0.
    4. Slant range within [r_min_m, r_max_m].
    5. Altitude band within [alt_min_m, alt_max_m] (AGL if terrain elevation callback provided,
       else ASL).
    6. Salvo cap / max concurrent in-flight interceptors per track.
    7. Viewshed visibility (via viewshed_visible arg, track_state, or terrain.visible).
    """
    if isinstance(track_state, dict):
        track_pos = np.asarray(track_state["pos"], dtype=np.float64)
        track_id = int(track_state.get("track_id", -1))
        confirmed = bool(track_state.get("confirmed", True))
        t_auth = track_state.get("t_authorized", None)
        t_now = track_state.get("t", track_state.get("t_published", None))
        if "authorized" in track_state:
            authorized = bool(track_state["authorized"])
        elif t_auth is not None:
            t_auth_f = float(t_auth)
            if not math.isfinite(t_auth_f):
                authorized = False
            elif t_now is not None:
                authorized = float(t_now) >= t_auth_f
            else:
                authorized = True
        else:
            authorized = True
        is_decoy = bool(track_state.get("is_decoy", False))
        rcs_m2 = track_state.get("est_rcs_m2", track_state.get("rcs_m2", None))
        confidence = float(track_state.get("confidence", 1.0))
        track_visible = track_state.get("viewshed_visible", None)
    elif hasattr(track_state, "pos"):
        track_pos = np.asarray(track_state.pos, dtype=np.float64)
        track_id = int(getattr(track_state, "track_id", -1))
        confirmed = bool(getattr(track_state, "confirmed", True))
        if hasattr(track_state, "authorized"):
            authorized = bool(track_state.authorized)
        elif hasattr(track_state, "t_authorized"):
            t_auth_f = float(track_state.t_authorized)
            t_now = getattr(track_state, "t", getattr(track_state, "t_published", None))
            if not math.isfinite(t_auth_f):
                authorized = False
            elif t_now is not None:
                authorized = float(t_now) >= t_auth_f
            else:
                authorized = True
        else:
            authorized = True
        is_decoy = bool(getattr(track_state, "is_decoy", False))
        rcs_m2 = getattr(track_state, "est_rcs_m2", getattr(track_state, "rcs_m2", None))
        confidence = float(getattr(track_state, "confidence", 1.0))
        track_visible = getattr(track_state, "viewshed_visible", None)
    else:
        track_pos = np.asarray(track_state, dtype=np.float64)
        track_id = -1
        confirmed = True
        authorized = True
        is_decoy = False
        rcs_m2 = None
        confidence = 1.0
        track_visible = None

    eff_pos = np.asarray(effector_state.pos, dtype=np.float64)
    if not (np.all(np.isfinite(track_pos)) and np.all(np.isfinite(eff_pos))):
        return GateResult(ok=False, reason="non_finite", range_m=float("inf"))

    diff = track_pos - eff_pos
    range_m = float(np.linalg.norm(diff))

    wcs = (
        defense_order.wcs_shorad
        if effector_state.kind.upper() == "SHORAD"
        else defense_order.wcs_interceptor
    )
    if wcs == WcsMode.WEAPONS_HOLD:
        return GateResult(ok=False, reason="wcs_hold", range_m=range_m)
    if not confirmed:
        return GateResult(ok=False, reason="unconfirmed", range_m=range_m)
    if not authorized:
        return GateResult(ok=False, reason="unauthorized", range_m=range_m)

    if wcs == WcsMode.WEAPONS_TIGHT:
        if is_decoy:
            return GateResult(ok=False, reason="decoy_rejected", range_m=range_m)
        if (
            rcs_m2 is not None
            and defense_order.decoy_rcs_threshold_m2 > 0.0
            and float(rcs_m2) > float(defense_order.decoy_rcs_threshold_m2)
        ):
            return GateResult(ok=False, reason="decoy_rejected", range_m=range_m)
        if confidence < 0.5:
            return GateResult(ok=False, reason="low_confidence", range_m=range_m)

    if not bool(getattr(effector_state, "alive", True)):
        return GateResult(ok=False, reason="effector_dead", range_m=range_m)
    if effector_state.ammo <= 0:
        return GateResult(ok=False, reason="no_ammo", range_m=range_m)
    if effector_state.cooldown_s > 0.0:
        return GateResult(ok=False, reason="cooldown", range_m=range_m)
    if range_m < effector_state.r_min_m or range_m > effector_state.r_max_m:
        return GateResult(ok=False, reason="out_of_range", range_m=range_m)

    # Altitude band: use AGL if terrain elevation callback / TerrainProvider is provided, else ASL.
    if terrain is not None and hasattr(terrain, "elevation"):
        ground_z = float(terrain.elevation(float(track_pos[0]), float(track_pos[1])))
        alt_m = float(track_pos[2]) - ground_z
    elif callable(terrain):
        ground_z = float(terrain(float(track_pos[0]), float(track_pos[1])))
        alt_m = float(track_pos[2]) - ground_z
    else:
        alt_m = float(track_pos[2])

    if alt_m < effector_state.alt_min_m or alt_m > effector_state.alt_max_m:
        return GateResult(ok=False, reason="out_of_altitude_band", range_m=range_m)

    if track_id >= 0:
        in_flight = effector_state.in_flight_by_track.get(track_id, 0)
        if in_flight >= defense_order.salvo_cap:
            return GateResult(ok=False, reason="salvo_cap", range_m=range_m)

    # Viewshed visibility check
    if viewshed_visible is not None:
        if not bool(viewshed_visible):
            return GateResult(ok=False, reason="occluded", range_m=range_m)
    elif track_visible is not None:
        if not bool(track_visible):
            return GateResult(ok=False, reason="occluded", range_m=range_m)
    elif (
        terrain is not None
        and hasattr(terrain, "visible")
        and not bool(
            terrain.visible(
                effector_state.slot,
                float(track_pos[0]),
                float(track_pos[1]),
                float(track_pos[2]),
            )
        )
    ):
        return GateResult(ok=False, reason="occluded", range_m=range_m)

    return GateResult(ok=True, reason="ok", range_m=range_m)


def pn_accel(
    rel_pos: ArrayLike,
    rel_vel: ArrayLike,
    n_prime: float = 4.0,
    target_accel: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """True 3D Proportional Navigation / Augmented ProNav acceleration command.

    Args:
        rel_pos: r = p_T - p_M, shape (3,) or (N, 3).
        rel_vel: v = v_T - v_M, shape (3,) or (N, 3).
        n_prime: Navigation constant N' (typically 3.0 to 5.0).
        target_accel: Optional target acceleration a_T for APN augmentation, shape (3,) or (N, 3).

    Returns:
        Commanded normal acceleration a_c perpendicular to rel_pos, same shape as rel_pos.
        Returns zero where range <= 1e-9 or closing velocity V_c <= 0.
    """
    r = np.asarray(rel_pos, dtype=np.float64)
    v = np.asarray(rel_vel, dtype=np.float64)
    single = r.ndim == 1
    if single:
        if r.shape != (3,) or v.shape != (3,):
            raise ValueError(f"Expected (3,) vectors, got {r.shape} and {v.shape}")
        r_b = r[None, :]
        v_b = v[None, :]
    else:
        r_b = r
        v_b = v

    r_norm = np.linalg.norm(r_b, axis=-1, keepdims=True)  # (N, 1)
    valid_r = r_norm[:, 0] > 1e-9
    safe_r_norm = np.where(r_norm > 1e-9, r_norm, 1.0)
    r_hat = np.where(r_norm > 1e-9, r_b / safe_r_norm, 0.0)

    # Closing velocity V_c = -v . r_hat
    v_c = -np.sum(v_b * r_hat, axis=-1, keepdims=True)  # (N, 1)
    active = valid_r & (v_c[:, 0] > 0.0)

    # LOS rotation vector Omega = (r x v) / R^2
    omega = np.cross(r_b, v_b) / (safe_r_norm * safe_r_norm)
    a_c = float(n_prime) * v_c * np.cross(omega, r_hat)

    if target_accel is not None:
        a_t = np.asarray(target_accel, dtype=np.float64)
        a_t_b = a_t[None, :] if a_t.ndim == 1 else a_t
        a_t_perp = a_t_b - np.sum(a_t_b * r_hat, axis=-1, keepdims=True) * r_hat
        a_c = a_c + 0.5 * float(n_prime) * a_t_perp

    # Enforce strict perpendicularity to r_hat and zero-out inactive entries
    a_c = a_c - np.sum(a_c * r_hat, axis=-1, keepdims=True) * r_hat
    a_c = np.where(active[:, None], a_c, 0.0)
    return a_c[0] if single else a_c


@dataclass(frozen=True)
class SeekerMeasurement:
    """Noisy seeker measurement with zero truth IDs (SPEC §5.4)."""

    azimuth_rad: float
    elevation_rad: float
    range_m: float
    range_rate_mps: float
    signature_weight: float


@dataclass(frozen=True)
class SeekerEstimate:
    """Output of TerminalSeeker association + alpha-beta filter step."""

    locked: bool
    pos: NDArray[np.float64]
    vel: NDArray[np.float64]
    rel_pos: NDArray[np.float64]
    rel_vel: NDArray[np.float64]
    source: str  # "seeker" or "midcourse"
    missed_scans: int


def _az_el_to_unit(az_rad: float, el_rad: float) -> NDArray[np.float64]:
    ce = math.cos(el_rad)
    return np.array(
        [ce * math.cos(az_rad), ce * math.sin(az_rad), math.sin(el_rad)],
        dtype=np.float64,
    )


def _vec_to_az_el(vec: NDArray[np.float64]) -> tuple[float, float]:
    az = math.atan2(float(vec[1]), float(vec[0]))
    horiz = math.hypot(float(vec[0]), float(vec[1]))
    el = math.atan2(float(vec[2]), horiz)
    return az, el


class TerminalSeeker:
    """Truth-isolated terminal seeker with noisy FOV measurements, gated NN, and alpha-beta filter.

    Per SPEC §5.4:
    - Generates noisy bearing/elevation/range/range-rate measurements for visible candidates
      within R_seeker and gimbal FOV cone, weighted by RCS/IR signature.
    - Associates nearest neighbor within gate to the midcourse EKF hand-off prediction (or
      propagated seeker state once locked).
    - Runs an alpha-beta tracker and falls back to midcourse if lock is lost.
    """

    def __init__(
        self,
        r_seeker_m: float = 600.0,
        fov_deg: float = 45.0,
        sigma_az_rad: float = 0.008,
        sigma_el_rad: float = 0.008,
        sigma_r_m: float = 3.0,
        sigma_rr_mps: float = 1.5,
        gate_angle_rad: float = 0.25,
        gate_rr_mps: float = 40.0,
        alpha: float = 0.55,
        beta: float = 0.25,
        max_coast_steps: int = 8,
        signature_pull: float = 0.35,
    ) -> None:
        self.r_seeker_m = float(r_seeker_m)
        self.fov_deg = float(fov_deg)
        self.half_fov_rad = 0.5 * math.radians(self.fov_deg)
        self.sigma_az_rad = float(sigma_az_rad)
        self.sigma_el_rad = float(sigma_el_rad)
        self.sigma_r_m = float(sigma_r_m)
        self.sigma_rr_mps = float(sigma_rr_mps)
        self.gate_angle_rad = float(gate_angle_rad)
        self.gate_rr_mps = float(gate_rr_mps)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.max_coast_steps = int(max_coast_steps)
        self.signature_pull = float(signature_pull)

        self._locked: bool = False
        self._est_pos: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._est_vel: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._missed_scans: int = 0

    def reset(self) -> None:
        """Reset seeker lock and alpha-beta filter state."""
        self._locked = False
        self._est_pos.fill(0.0)
        self._est_vel.fill(0.0)
        self._missed_scans = 0

    @property
    def locked(self) -> bool:
        return self._locked

    def _boresight_unit(
        self,
        interceptor_vel: NDArray[np.float64],
        boresight: ArrayLike | None,
    ) -> NDArray[np.float64]:
        if boresight is not None:
            b = np.asarray(boresight, dtype=np.float64)
        else:
            b = np.asarray(interceptor_vel, dtype=np.float64)
        norm = float(np.linalg.norm(b))
        if norm <= 1e-9:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return b / norm

    def generate_measurements(
        self,
        interceptor_pos: ArrayLike,
        interceptor_vel: ArrayLike,
        candidate_pos: ArrayLike,
        candidate_vel: ArrayLike,
        candidate_sig: ArrayLike,
        rng: np.random.Generator,
        *,
        boresight: ArrayLike | None = None,
        candidate_visible: ArrayLike | None = None,
    ) -> list[SeekerMeasurement]:
        """Generate noisy seeker measurements for visible candidates inside R_seeker & FOV cone."""
        m_pos = np.asarray(interceptor_pos, dtype=np.float64)
        m_vel = np.asarray(interceptor_vel, dtype=np.float64)
        c_pos = np.asarray(candidate_pos, dtype=np.float64)
        c_vel = np.asarray(candidate_vel, dtype=np.float64)
        c_sig = np.asarray(candidate_sig, dtype=np.float64)

        if c_pos.size == 0:
            return []
        if c_pos.ndim == 1:
            c_pos = c_pos[None, :]
            c_vel = c_vel[None, :]
            c_sig = np.atleast_1d(c_sig)

        b_hat = self._boresight_unit(m_vel, boresight)
        vis_arr = None if candidate_visible is None else np.asarray(candidate_visible, dtype=bool)
        measurements: list[SeekerMeasurement] = []

        for idx in range(c_pos.shape[0]):
            if vis_arr is not None and not bool(vis_arr[idx]):
                continue
            d = c_pos[idx] - m_pos
            r = float(np.linalg.norm(d))
            if r <= 1e-6 or r > self.r_seeker_m:
                continue
            u = d / r
            cos_off = float(np.clip(np.dot(u, b_hat), -1.0, 1.0))
            if math.acos(cos_off) > self.half_fov_rad:
                continue

            true_az, true_el = _vec_to_az_el(d)
            true_rr = float(np.dot(c_vel[idx] - m_vel, u))

            noisy_az = true_az + float(rng.normal(0.0, self.sigma_az_rad))
            noisy_el = float(
                np.clip(
                    true_el + float(rng.normal(0.0, self.sigma_el_rad)),
                    -0.5 * math.pi + 1e-6,
                    0.5 * math.pi - 1e-6,
                )
            )
            noisy_r = max(0.1, r + float(rng.normal(0.0, self.sigma_r_m)))
            noisy_rr = true_rr + float(rng.normal(0.0, self.sigma_rr_mps))

            measurements.append(
                SeekerMeasurement(
                    azimuth_rad=noisy_az,
                    elevation_rad=noisy_el,
                    range_m=noisy_r,
                    range_rate_mps=noisy_rr,
                    signature_weight=max(1e-6, float(c_sig[idx])),
                )
            )
        return measurements

    def step(
        self,
        interceptor_pos: ArrayLike,
        interceptor_vel: ArrayLike,
        midcourse_pos: ArrayLike,
        midcourse_vel: ArrayLike,
        measurements: list[SeekerMeasurement],
        dt: float,
        *,
        boresight: ArrayLike | None = None,
    ) -> SeekerEstimate:
        """Associate nearest gated measurement to prediction and run alpha-beta update."""
        m_pos = np.asarray(interceptor_pos, dtype=np.float64)
        m_vel = np.asarray(interceptor_vel, dtype=np.float64)
        mc_pos = np.asarray(midcourse_pos, dtype=np.float64)
        mc_vel = np.asarray(midcourse_vel, dtype=np.float64)
        dt_f = max(float(dt), 1e-6)

        if self._locked:
            pred_pos = self._est_pos + self._est_vel * dt_f
            pred_vel = self._est_vel.copy()
        else:
            pred_pos = mc_pos.copy()
            pred_vel = mc_vel.copy()

        pred_rel = pred_pos - m_pos
        pred_r = float(np.linalg.norm(pred_rel))
        if pred_r <= 1e-6:
            pred_u = self._boresight_unit(m_vel, boresight)
            pred_rr = 0.0
        else:
            pred_u = pred_rel / pred_r
            pred_rr = float(np.dot(pred_vel - m_vel, pred_u))

        b_hat = self._boresight_unit(m_vel, boresight)
        ang_scale = max(self.sigma_az_rad, self.sigma_el_rad, 1e-4)
        rr_scale = max(self.sigma_rr_mps, 0.1)

        best_meas: SeekerMeasurement | None = None
        best_score = float("inf")

        for meas in measurements:
            if meas.range_m <= 0.0 or meas.range_m > self.r_seeker_m:
                continue
            u_meas = _az_el_to_unit(meas.azimuth_rad, meas.elevation_rad)
            off_bore = math.acos(float(np.clip(np.dot(u_meas, b_hat), -1.0, 1.0)))
            if off_bore > self.half_fov_rad:
                continue

            d_theta = math.acos(float(np.clip(np.dot(u_meas, pred_u), -1.0, 1.0)))
            d_rr = abs(meas.range_rate_mps - pred_rr)
            if d_theta > self.gate_angle_rad or d_rr > self.gate_rr_mps:
                continue

            # Nearest-neighbor normalized innovation cost; high-RCS decoys within gate
            # exert a bounded pull via signature_weight.
            d2 = (d_theta / ang_scale) ** 2 + (d_rr / rr_scale) ** 2
            score = d2 - self.signature_pull * math.log(max(meas.signature_weight, 1e-6))
            if score < best_score:
                best_score = score
                best_meas = meas

        if best_meas is not None:
            u_best = _az_el_to_unit(best_meas.azimuth_rad, best_meas.elevation_rad)
            meas_world_pos = m_pos + best_meas.range_m * u_best
            residual = meas_world_pos - pred_pos

            est_pos = pred_pos + self.alpha * residual
            est_vel = pred_vel + (self.beta / dt_f) * residual

            self._locked = True
            self._est_pos = est_pos
            self._est_vel = est_vel
            self._missed_scans = 0
            return SeekerEstimate(
                locked=True,
                pos=est_pos.copy(),
                vel=est_vel.copy(),
                rel_pos=est_pos - m_pos,
                rel_vel=est_vel - m_vel,
                source="seeker",
                missed_scans=0,
            )

        # No measurement associated: coast briefly if locked, else fall back to midcourse.
        if self._locked and self._missed_scans < self.max_coast_steps:
            self._missed_scans += 1
            self._est_pos = pred_pos
            self._est_vel = pred_vel
            return SeekerEstimate(
                locked=True,
                pos=pred_pos.copy(),
                vel=pred_vel.copy(),
                rel_pos=pred_pos - m_pos,
                rel_vel=pred_vel - m_vel,
                source="seeker",
                missed_scans=self._missed_scans,
            )

        self._locked = False
        self._missed_scans = 0
        return SeekerEstimate(
            locked=False,
            pos=mc_pos.copy(),
            vel=mc_vel.copy(),
            rel_pos=mc_pos - m_pos,
            rel_vel=mc_vel - m_vel,
            source="midcourse",
            missed_scans=0,
        )
