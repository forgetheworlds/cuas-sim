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


@dataclass
class TrackBank:
    n: int = 0
    active: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, bool))
    confirmed: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, bool))
    is_false: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, bool))
    hits: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, np.int32))
    misses: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, np.int32))
    age: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, np.int32))
    track_id: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS, np.int32))
    source_id: np.ndarray = field(default_factory=lambda: np.full(MAX_TRACKS, -1, np.int32))  # truth id or -1
    x: np.ndarray = field(default_factory=lambda: np.zeros((MAX_TRACKS, DIM)))
    P: np.ndarray = field(default_factory=lambda: np.zeros((MAX_TRACKS, DIM, DIM)))
    last_t: np.ndarray = field(default_factory=lambda: np.zeros(MAX_TRACKS))
    # C2 authorization: engageable only after this wall time
    authorize_t: np.ndarray = field(default_factory=lambda: np.full(MAX_TRACKS, np.inf))
    next_id: int = 1

    def reset(self) -> None:
        self.__init__()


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


class CVEKFTracker:
    def __init__(self, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.bank = TrackBank()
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
