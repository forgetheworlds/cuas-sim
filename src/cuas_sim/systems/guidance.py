"""Unified can_engage gate, 3D Augmented ProNav, terminal seeker measurement + gated NN (SPEC §2.3, §5.4).

Policies, Blue fire control and metrics MUST call can_engage identically.  Midcourse ProNav is
driven strictly by the Blue EKF track estimate; the seeker never reads target ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cuas_sim.core.enums import Mode, WCS
from cuas_sim.terrain.viewshed import ViewshedGrid


@dataclass(frozen=True)
class GateResult:
    ok: bool
    reason: str = ""


def can_engage(effector_state: dict, track_state: dict, defense_order: dict, terrain=None) -> GateResult:
    """Single source of truth for engagement legality.

    ``effector_state`` keys: alive, ammo, cooldown_s, mode, energy, pos
    ``track_state`` keys: confirmed, authorized, range_m, closing, is_false (optional)
    ``defense_order`` keys: wcs (WCS int), min_range_m, max_range_m, allow_false_tracks
    """
    if not effector_state.get("alive", False):
        return GateResult(False, "effector_dead")
    if effector_state.get("ammo", 1) <= 0:
        return GateResult(False, "no_ammo")
    if effector_state.get("cooldown_s", 0.0) > 0.0:
        return GateResult(False, "cooldown")
    if effector_state.get("mode", Mode.CRUISE) == Mode.STOWED and effector_state.get("require_launch", False):
        pass  # launchers in STOWED are fine; interceptors in STOWED need launch
    wcs = int(defense_order.get("wcs", WCS.WEAPONS_FREE))
    if wcs == WCS.WEAPONS_HOLD:
        return GateResult(False, "weapons_hold")
    if not track_state.get("confirmed", False):
        return GateResult(False, "unconfirmed")
    if not track_state.get("authorized", False):
        return GateResult(False, "c2_pending")
    if track_state.get("is_false", False) and not defense_order.get("allow_false_tracks", False):
        if wcs == WCS.WEAPONS_TIGHT:
            return GateResult(False, "false_track")
    r = float(track_state.get("range_m", 0.0))
    if r < float(defense_order.get("min_range_m", 0.0)):
        return GateResult(False, "min_range")
    if r > float(defense_order.get("max_range_m", 1e9)):
        return GateResult(False, "max_range")
    # Optional viewshed check if a ViewshedGrid is supplied on the effector
    vs = effector_state.get("viewshed")
    tpos = track_state.get("pos")
    if isinstance(vs, ViewshedGrid) and tpos is not None:
        if not bool(vs.visible(tpos[0], tpos[1], tpos[2])):
            return GateResult(False, "no_los")
    return GateResult(True, "ok")


def pronav_accel(p_m: np.ndarray, v_m: np.ndarray, p_t: np.ndarray, v_t: np.ndarray, N_prime: float = 4.0) -> np.ndarray:
    """3D Augmented ProNav acceleration command (true PN form: a = N' |Vc| (los_dot x los)).

    Zero-effort / pure PN: a_cmd = N' * omega_los x V_c.  Returns the full 3D command; the
    interceptor model then applies autopilot lag and G-limit.
    """
    r = p_t - p_m
    R = float(np.linalg.norm(r))
    if R < 1e-3:
        return np.zeros(3)
    los = r / R
    vr = v_t - v_m
    # Closing velocity (positive when closing)
    Vc = -float(np.dot(vr, los))
    # LOS rate: omega = (r x vr) / R^2
    omega = np.cross(r, vr) / (R * R)
    a = N_prime * Vc * np.cross(omega, los)
    return a



def loft_bias(
    p_m: np.ndarray,
    v_m: np.ndarray,
    terrain,
    *,
    min_agl_m: float = 80.0,
    look_ahead_s: float = 2.5,
    gain: float = 12.0,
    max_up_mps2: float = 40.0,
) -> np.ndarray:
    """Upward acceleration bias to hold clearance over DEM during midcourse.

    Samples terrain under the current ground track and a short lookahead; if AGL is below
    ``min_agl_m`` (or the lookahead point would be), command a capped +Z accel.  Pure
    ProNav is unchanged; this is an additive soft constraint so interceptors do not CFIT
    into ridges while closing on a low-altitude track.
    """
    if terrain is None:
        return np.zeros(3)
    speed = float(np.linalg.norm(v_m[:2]))
    agl = float(p_m[2] - terrain.elevation(p_m[0], p_m[1]))
    lx = p_m[0] + v_m[0] * look_ahead_s
    ly = p_m[1] + v_m[1] * look_ahead_s
    agl_look = float(p_m[2] + v_m[2] * look_ahead_s - terrain.elevation(lx, ly))
    deficit = max(0.0, min_agl_m - min(agl, agl_look))
    if deficit <= 0.0:
        return np.zeros(3)
    up = min(max_up_mps2, gain * deficit)
    # Also soft-cap dive rate when already low
    if v_m[2] < -2.0 and agl < min_agl_m * 1.5:
        up = max(up, -v_m[2] * 2.0)
    return np.array([0.0, 0.0, up])


def guided_accel(p_m, v_m, p_t, v_t, N_prime: float = 4.0, terrain=None, loft: bool = True) -> np.ndarray:
    """ProNav + optional terrain-clearance bias.

    The clearance floor adapts to the target's own AGL (half of it, clamped to 15–80 m) so the
    bias never forbids reaching a low NOE / diving target (M1 finding: a fixed 80 m floor made
    interceptors overfly 30–60 m AGL targets with 25–70 m misses).
    """
    a = pronav_accel(p_m, v_m, p_t, v_t, N_prime)
    if loft and terrain is not None:
        t_agl = float(p_t[2] - terrain.elevation(p_t[0], p_t[1]))
        floor = float(np.clip(0.5 * t_agl, 15.0, 80.0))
        a = a + loft_bias(p_m, v_m, terrain, min_agl_m=floor)
    return a

def zarchan_miss_closed_form(n_t: float, tau: float, t_f: float, N_prime: float = 3.0) -> float:
    """Analytic miss distance for N'=3, first-order autopilot lag, step-maneuvering target.

    Zarchan (Tactical and Strategic Missile Guidance): for N'=3,
        miss / (n_T tau^2) = 0.5 * x^2 * exp(-x),   x = t_f / tau.
    (Higher N' have different polynomials; we use N'=3 as the V&V reference.)
    """
    if N_prime != 3.0:
        raise ValueError("closed-form reference tabulated for N'=3 only")
    x = t_f / tau
    return float(0.5 * n_t * tau * tau * (x * x) * np.exp(-x))


@dataclass
class SeekerParams:
    range_m: float = 800.0
    fov_half_rad: float = np.deg2rad(30.0)
    bearing_noise_rad: float = 0.002  # per-measurement (50 Hz) angular noise, small IR/RF seeker
    el_noise_rad: float = 0.002
    range_noise_m: float = 1.0
    range_rate_noise: float = 2.0
    gate_rad: float = 0.15  # association gate vs midcourse prediction


class TerminalSeeker:
    """Noisy bearing/elevation/range-rate measurements + gated NN association (no truth lock)."""

    def __init__(self, params: SeekerParams | None = None):
        self.p = params or SeekerParams()
        self.lock_id: int | None = None  # last associated entity slot (truth index of measured body)

    def reset(self) -> None:
        self.lock_id = None

    def measure(self, own_pos, own_vel, candidates, predicted_los, rng) -> tuple[np.ndarray | None, int | None]:
        """``candidates``: list of (entity_id, pos, vel, signature). Returns (rel_pos_est, entity_id)."""
        p = self.p
        meas = []
        for eid, tpos, tvel, sig in candidates:
            rel = tpos - own_pos
            R = float(np.linalg.norm(rel))
            if R > p.range_m or R < 1.0:
                continue
            los = rel / R
            # FOV about velocity (or predicted LOS)
            boresight = own_vel / max(float(np.linalg.norm(own_vel)), 1e-6)
            if float(np.dot(los, boresight)) < np.cos(p.fov_half_rad):
                continue
            az = float(np.arctan2(rel[1], rel[0])) + rng.normal(0, p.bearing_noise_rad)
            el = float(np.arcsin(np.clip(rel[2] / R, -1, 1))) + rng.normal(0, p.el_noise_rad)
            # Weight by signature: higher RCS more likely to win association
            meas.append((eid, az, el, R, float(sig)))
        if not meas:
            self.lock_id = None
            return None, None
        # Predicted LOS angles for gating
        paz = float(np.arctan2(predicted_los[1], predicted_los[0]))
        pel = float(np.arcsin(np.clip(predicted_los[2] / max(np.linalg.norm(predicted_los), 1e-6), -1, 1)))
        best, best_score = None, -1.0
        for eid, az, el, R, sig in meas:
            dang = np.hypot(az - paz, el - pel)
            if dang > p.gate_rad:
                continue
            score = sig / (1.0 + 10.0 * dang)  # prefer high-sig, close-to-prediction
            if score > best_score:
                best_score = score
                best = (eid, az, el, R)
        if best is None:
            self.lock_id = None
            return None, None
        eid, az, el, R = best
        R = max(R + rng.normal(0, p.range_noise_m), 0.5)
        est = R * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.lock_id = int(eid)
        return est, int(eid)


class SeekerTrackFilter:
    """Per-interceptor alpha-beta filter on seeker relative position (LOS-rate estimation).

    Terminal ProNav needs the LOS rate; a real seeker derives it from successive angle/range
    measurements, not from the (lagged, C2-delayed) radar track.  Filtering the noisy relative
    position gives r_hat and v_rel_hat, which feed ``pronav_accel(0, 0, r_hat, v_rel_hat)``.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.12):
        self.alpha = alpha
        self.beta = beta
        self.state: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self.state.clear()

    def update(self, slot: int, z_rel: np.ndarray, dt: float, v_rel0: np.ndarray | None = None):
        st = self.state.get(slot)
        if st is None:
            r, v = z_rel.copy(), (np.zeros(3) if v_rel0 is None else np.asarray(v_rel0, float).copy())
        else:
            r_prev, v = st
            r_pred = r_prev + v * dt
            res = z_rel - r_pred
            r = r_pred + self.alpha * res
            v = v + (self.beta / dt) * res
        self.state[slot] = (r, v)
        return r, v

    def coast(self, slot: int, dt: float):
        st = self.state.get(slot)
        if st is None:
            return None
        r, v = st
        r = r + v * dt
        self.state[slot] = (r, v)
        return r, v
