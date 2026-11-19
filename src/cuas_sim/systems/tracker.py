"""Vectorized Constant-Velocity EKF + Mahalanobis gating + M-of-N + sampled LogNormal C2 latency.

(SPEC §5.1)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from cuas_sim.core.state import MAX_SLOTS

# State: [x, y, z, vx, vy, vz]
DIM = 6
MEAS_DIM = 3
MAX_TRACKS = MAX_SLOTS  # plenty for M0


class TrackBank:
    """Preallocated track arrays (capacity defaults to MAX_SLOTS; large raids pass a bigger capacity)."""

    def __init__(self, capacity: int = MAX_TRACKS):
        n = int(capacity)
        self.capacity = n
        self.n = 0
        self.active = np.zeros(n, bool)
        self.confirmed = np.zeros(n, bool)
        self.is_false = np.zeros(n, bool)
        self.hits = np.zeros(n, np.int32)
        self.misses = np.zeros(n, np.int32)
        self.age = np.zeros(n, np.int32)
        self.track_id = np.zeros(n, np.int32)
        self.source_id = np.full(n, -1, np.int32)  # truth id or -1
        self.x = np.zeros((n, DIM))
        self.P = np.zeros((n, DIM, DIM))
        self.last_t = np.zeros(n)
        # C2 authorization: engageable only after this wall time
        self.authorize_t = np.full(n, np.inf)
        self.next_id = 1

    def reset(self) -> None:
        self.__init__(self.capacity)


@dataclass
class TrackerParams:
    q_pos: float = 0.5  # process noise on pos (m^2/s^3 * ...)
    q_vel: float = 5.0
    r_meas: float = 25.0  # measurement variance m^2
    gate_chi2: float = 16.27  # ~99% for 3 dof
    M: int = 3
    N: int = 5
    max_coast_s: float = 3.0
    c2_mu: float = np.log(1.5)  # LogNormal median ~1.5 s
    c2_sigma: float = 0.4
    c2_min: float = 0.3
    c2_max: float = 6.0
    # M5-scale (calibrated, vector kernel only): range-dependent measurement covariance converted from the radar's
    # polar noise (sigma_R, sigma_az, sigma_el) instead of a fixed 5 m isotropic R -- at 4 km a 0.57 deg azimuth
    # error is ~40 m cross-range, so a fixed R mis-gates and churns tracks.  p0_vel = initial velocity variance.
    polar_meas: bool = False
    sig_r_m: float = 8.0
    sig_az_rad: float = 0.01
    sig_el_rad: float = 0.015
    p0_vel: float = 50.0


class CVEKFTracker:
    def __init__(self, params: TrackerParams | None = None, capacity: int = MAX_TRACKS, vectorized: bool = False):
        self.p = params or TrackerParams()
        self.bank = TrackBank(capacity)
        # vectorized=True: batched predict + gating (scale kernel).  False keeps the exact M0-M5 per-track
        # loop (bit-identical legacy evidence).  Both implement the same CV-EKF / gated-NN algorithm.
        self.vectorized = bool(vectorized)
        self.R = np.eye(MEAS_DIM) * self.p.r_meas

    def reset(self) -> None:
        self.bank.reset()

    def _F_Q(self, dt: float):
        F = np.eye(DIM)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        qv = self.p.q_vel
        qp = self.p.q_pos
        Q = np.diag([qp * dt, qp * dt, qp * dt, qv * dt, qv * dt, qv * dt])
        return F, Q

    def predict(self, dt: float) -> None:
        F, Q = self._F_Q(dt)
        if self.vectorized:
            act = np.flatnonzero(self.bank.active)
            if act.size:
                b = self.bank
                b.x[act] = b.x[act] @ F.T
                b.P[act] = F[None] @ b.P[act] @ F.T[None] + Q[None]
                b.age[act] += 1
            return
        for i in np.flatnonzero(self.bank.active):
            self.bank.x[i] = F @ self.bank.x[i]
            self.bank.P[i] = F @ self.bank.P[i] @ F.T + Q
            self.bank.age[i] += 1

    def update(self, detections, t: float, rng_c2, events, scan_tick: bool = False) -> None:
        """Associate detections via gated nearest-neighbour; confirm M-of-N; sample C2 latency.

        Miss counts advance only on ``scan_tick`` (a radar scan interval), not every 50 Hz physics
        tick — otherwise tentative tracks die between 2 Hz scans.
        """
        H = np.zeros((MEAS_DIM, DIM))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        used = set()
        born = set()
        if self.vectorized:
            self._update_vec(detections, t, rng_c2, events, scan_tick, H)
            return
        for det in detections:
            z = det.pos
            best_i, best_d = -1, self.p.gate_chi2
            for i in np.flatnonzero(self.bank.active):
                if i in used:
                    continue
                innov = z - self.bank.x[i, :3]
                S = self.bank.P[i, :3, :3] + self.R
                try:
                    d2 = float(innov @ np.linalg.solve(S, innov))
                except np.linalg.LinAlgError:
                    continue
                if d2 < best_d:
                    best_d, best_i = d2, i
            if best_i >= 0:
                i = best_i
                used.add(i)
                innov = z - self.bank.x[i, :3]
                S = self.bank.P[i, :3, :3] + self.R
                Pxy = self.bank.P[i, :, :3]
                K = Pxy @ np.linalg.inv(S)
                self.bank.x[i] = self.bank.x[i] + K @ innov
                self.bank.P[i] = (np.eye(DIM) - K @ H) @ self.bank.P[i]
                self.bank.hits[i] += 1
                self.bank.misses[i] = 0
                self.bank.last_t[i] = t
                if det.target_id is not None and self.bank.source_id[i] < 0:
                    self.bank.source_id[i] = det.target_id
                if det.is_false:
                    self.bank.is_false[i] = True
                # Sliding M-of-N: confirm when hits in last N scans reach M (we approximate with hits>=M and
                # age<=N)
                if (not self.bank.confirmed[i]) and self.bank.hits[i] >= self.p.M:
                    self.bank.confirmed[i] = True
                    lat = float(
                        np.clip(rng_c2.lognormal(self.p.c2_mu, self.p.c2_sigma), self.p.c2_min, self.p.c2_max)
                    )
                    self.bank.authorize_t[i] = t + lat
                    events.append(
                        {
                            "t": t,
                            "type": "TRACK_CONFIRMED",
                            "track_id": int(self.bank.track_id[i]),
                            "c2_latency_s": lat,
                        }
                    )
            else:
                # Birth a new tentative track
                free = np.flatnonzero(~self.bank.active)
                if free.size == 0:
                    continue
                i = int(free[0])
                self.bank.active[i] = True
                self.bank.x[i] = 0.0
                self.bank.x[i, :3] = z
                self.bank.P[i] = np.diag([self.p.r_meas, self.p.r_meas, self.p.r_meas, 50.0, 50.0, 50.0])
                self.bank.hits[i] = 1
                self.bank.misses[i] = 0
                self.bank.age[i] = 1
                self.bank.confirmed[i] = False
                self.bank.is_false[i] = det.is_false
                self.bank.source_id[i] = -1 if det.target_id is None else int(det.target_id)
                self.bank.track_id[i] = self.bank.next_id
                self.bank.next_id += 1
                self.bank.last_t[i] = t
                self.bank.authorize_t[i] = np.inf
                born.add(i)

        # Misses / drop — only on scan ticks; never the same tick a track was born
        if scan_tick:
            for i in np.flatnonzero(self.bank.active):
                if i in used or i in born:
                    continue
                self.bank.misses[i] += 1
                if (t - self.bank.last_t[i]) > self.p.max_coast_s or self.bank.misses[i] > self.p.N:
                    self.bank.active[i] = False
                    self.bank.confirmed[i] = False
            # Also drop coasted tracks even if no detections this scan
            for i in np.flatnonzero(self.bank.active):
                if (t - self.bank.last_t[i]) > self.p.max_coast_s:
                    self.bank.active[i] = False
                    self.bank.confirmed[i] = False

    def _polar_R(self, det) -> np.ndarray:
        """Cartesian measurement covariance J diag(sR^2, sAz^2, sEl^2) J^T at the detection's range/az/el."""
        p = self.p
        R, az, el = float(det.range_m), float(det.az), float(det.el)
        if R <= 0.0:  # non-radar (EO/IR) position fix: isotropic, sigma = CEP / 1.1774 (2-D CEP -> 1-sigma)
            cep = float(getattr(det, "cep_m", 0.0))
            return self.R if cep <= 0.0 else np.eye(3) * max((cep / 1.1774) ** 2, self.p.r_meas)
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
        J = np.array([[ce * ca, -R * ce * sa, -R * se * ca],
                      [ce * sa, R * ce * ca, -R * se * sa],
                      [se, 0.0, R * ce]])
        return (J * np.array([p.sig_r_m, p.sig_az_rad, p.sig_el_rad]) ** 2) @ J.T + np.eye(3) * 1e-6

    def _update_vec(self, detections, t: float, rng_c2, events, scan_tick: bool, H) -> None:
        """Batched gated-NN association (scale kernel).  Same algorithm as the per-track loop: each detection
        takes the unused active track with the smallest Mahalanobis distance inside the chi^2 gate (lowest slot on a
        tie); unassociated detections birth tentative tracks, which later detections in the same call may gate."""
        b = self.bank
        p = self.p
        avail = b.active.copy()  # active and not yet used this call
        Sinv = np.zeros((b.capacity, 3, 3))
        act = np.flatnonzero(b.active)
        if act.size:
            Sinv[act] = np.linalg.inv(b.P[act, :3, :3] + self.R[None])
        used: set[int] = set()
        born: set[int] = set()
        for det in detections:
            z = det.pos
            Rd = self._polar_R(det) if p.polar_meas else self.R
            cand = np.flatnonzero(avail)
            best_i = -1
            if cand.size:
                innov = z[None, :] - b.x[cand, :3]
                Sc = np.linalg.inv(b.P[cand, :3, :3] + Rd[None]) if p.polar_meas else Sinv[cand]
                d2 = np.einsum("ni,nij,nj->n", innov, Sc, innov)
                k = int(np.argmin(d2))
                if d2[k] < p.gate_chi2:
                    best_i = int(cand[k])
            if best_i >= 0:
                i = best_i
                used.add(i)
                avail[i] = False
                innov = z - b.x[i, :3]
                S = b.P[i, :3, :3] + Rd
                K = b.P[i, :, :3] @ np.linalg.inv(S)
                b.x[i] = b.x[i] + K @ innov
                b.P[i] = (np.eye(DIM) - K @ H) @ b.P[i]
                b.hits[i] += 1
                b.misses[i] = 0
                b.last_t[i] = t
                if det.target_id is not None and b.source_id[i] < 0:
                    b.source_id[i] = det.target_id
                if det.is_false:
                    b.is_false[i] = True
                if (not b.confirmed[i]) and b.hits[i] >= p.M:
                    b.confirmed[i] = True
                    lat = float(np.clip(rng_c2.lognormal(p.c2_mu, p.c2_sigma), p.c2_min, p.c2_max))
                    b.authorize_t[i] = t + lat
                    events.append({"t": t, "type": "TRACK_CONFIRMED", "track_id": int(b.track_id[i]),
                                   "c2_latency_s": lat})
            else:
                free = np.flatnonzero(~b.active)
                if free.size == 0:
                    continue
                i = int(free[0])
                b.active[i] = True
                b.x[i] = 0.0
                b.x[i, :3] = z
                if p.polar_meas:
                    b.P[i] = 0.0
                    b.P[i, :3, :3] = Rd
                    b.P[i, 3:, 3:] = np.eye(3) * p.p0_vel
                else:
                    b.P[i] = np.diag([p.r_meas, p.r_meas, p.r_meas, 50.0, 50.0, 50.0])
                b.hits[i] = 1
                b.misses[i] = 0
                b.age[i] = 1
                b.confirmed[i] = False
                b.is_false[i] = det.is_false
                b.source_id[i] = -1 if det.target_id is None else int(det.target_id)
                b.track_id[i] = b.next_id
                b.next_id += 1
                b.last_t[i] = t
                b.authorize_t[i] = np.inf
                born.add(i)
                avail[i] = True
                if not p.polar_meas:
                    Sinv[i] = np.linalg.inv(b.P[i, :3, :3] + self.R)
        if scan_tick:
            act = np.flatnonzero(b.active)
            if act.size:
                keep = np.array([i not in used and i not in born for i in act], bool)
                m = act[keep]
                b.misses[m] += 1
                drop = m[((t - b.last_t[m]) > p.max_coast_s) | (b.misses[m] > p.N)]
                b.active[drop] = False
                b.confirmed[drop] = False
            act = np.flatnonzero(b.active)
            drop = act[(t - b.last_t[act]) > p.max_coast_s]
            b.active[drop] = False
            b.confirmed[drop] = False

    def authorized_tracks(self, t: float):
        """Yield (slot, x6, P) for confirmed tracks past C2 authorization."""
        for i in np.flatnonzero(self.bank.active & self.bank.confirmed):
            if t >= self.bank.authorize_t[i]:
                yield i, self.bank.x[i].copy(), self.bank.P[i].copy()

    def nees(self, truth_pos_vel: np.ndarray, track_i: int) -> float:
        """NEES for a single track given truth [x,y,z,vx,vy,vz]."""
        e = truth_pos_vel - self.bank.x[track_i]
        try:
            return float(e @ np.linalg.solve(self.bank.P[track_i], e))
        except np.linalg.LinAlgError:
            return np.nan


def chi2_bounds(dof: int, n_trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Mean-NEES acceptance interval for n_trials samples of chi^2_dof (two-sided)."""
    # For average NEES: (1/n) sum ~ chi2/(n*dof) scaled; we report bounds on the MEAN.
    lo = stats.chi2.ppf(alpha / 2, n_trials * dof) / n_trials
    hi = stats.chi2.ppf(1 - alpha / 2, n_trials * dof) / n_trials
    return float(lo), float(hi)
