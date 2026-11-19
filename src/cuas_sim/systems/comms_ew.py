"""N×N Friis comms graph + directional jammer + GNSS/INS drift + RF control-link failsafe (SPEC §5.3, §3).

Two EW fidelity modes (selected by the engine):

* ``physical=False`` (legacy M0-M5): J/S proxy ``5e6 / R^2 >= jam_js_thresh`` and a GNSS-denied nav random walk
  (``gnss_drift_mps_per_sqrt_s``).  Kept bit-identical for the published M0-M5 evidence.
* ``physical=True`` (M5-scale calibrated, docs/CALIBRATION.md): link-budget J/S in dB at each receiver,
  per-slot receiver tolerance (consumer GNSS vs CRPA anti-jam array), GNSS denial -> INS dead reckoning with a
  per-sortie accelerometer bias + velocity random walk (error grows ~quadratically, not an instant kill), and an RF
  control link from a ground control station (GCS) for operator-flown FPVs: when jammer J/S at the drone exceeds the
  link tolerance for longer than the failsafe delay the flight controller disarms ("drop" failsafe) and the drone
  falls ballistically.  Fiber-optic and autonomous platforms have no RF control link to cut.

Arrays are sized from ``state.capacity`` on first use (configurable WorldState capacity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

C_LIGHT = 3e8
GNSS_SIGNAL_DBM = -130.0  # GPS L1 C/A minimum received power ~ -128.5 dBm (IS-GPS-200); -130 nominal
LINK_NONE, LINK_RF, LINK_FIBER = 0, 1, 2


def friis_snr(
    R_m: float,
    pt_dbm: float = 20.0,
    gt_db: float = 0.0,
    gr_db: float = 0.0,
    freq_hz: float = 2.4e9,
    noise_dbm: float = -90.0,
) -> float:
    """Simple Friis link SNR (linear)."""
    if R_m < 1.0:
        R_m = 1.0
    fspl_db = 20.0 * np.log10(R_m) + 20.0 * np.log10(freq_hz) + 20.0 * np.log10(4.0 * np.pi / C_LIGHT)
    pr_dbm = pt_dbm + gt_db + gr_db - fspl_db
    return float(10 ** ((pr_dbm - noise_dbm) / 10.0))


def fspl_db(R_m, freq_hz: float):
    """Free-space path loss (dB), vectorised."""
    R = np.maximum(np.asarray(R_m, float), 1.0)
    return 20.0 * np.log10(R) + 20.0 * np.log10(freq_hz) + 20.0 * np.log10(4.0 * np.pi / C_LIGHT)


def _friis_snr_vec(R: np.ndarray, pt_dbm: float = 20.0, freq_hz: float = 2.4e9, noise_dbm: float = -90.0) -> np.ndarray:
    return 10 ** ((pt_dbm - fspl_db(R, freq_hz) - noise_dbm) / 10.0)


@dataclass
class EWPhysicalParams:
    """Calibrated (generic, open-source-bounded) EW link-budget parameters; see docs/CALIBRATION.md."""
    jam_eirp_dbm: float = 50.0  # ~100 W EIRP per band (generic vehicle/fixed C-UAS jammer class)
    gnss_freq_hz: float = 1.575e9
    link_freq_hz: float = 0.915e9  # ELRS/Crossfire-class 868-915 MHz control uplink
    gcs_eirp_dbm: float = 30.0  # 1 W RC transmitter
    max_range_m: float = 12000.0


@dataclass
class CommsEWSystem:
    jammer_ids: list[int] = field(default_factory=list)
    viewsheds: dict = field(default_factory=dict)
    snr_thresh: float = 3.0
    jam_js_thresh: float = 1.0
    jam_beam_half_rad: float = np.deg2rad(30.0)
    jam_bearing: dict = field(default_factory=dict)  # jammer_id -> az
    gnss_drift_mps_per_sqrt_s: float = 2.0  # legacy INS drift rate when jammed
    gnss_noise_m: float = 1.5
    update_hz: float = 5.0
    next_t: float = 0.0
    links: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), bool))
    nav_drift: np.ndarray = field(default_factory=lambda: np.zeros((64, 3)))
    # --- physical (calibrated) mode ---
    physical: bool = False
    pp: EWPhysicalParams = field(default_factory=EWPhysicalParams)
    gnss_js_tol_db: np.ndarray = field(default_factory=lambda: np.full(64, 30.0))
    ins_bias_mps2: np.ndarray = field(default_factory=lambda: np.full(64, 0.02))
    ins_vrw: np.ndarray = field(default_factory=lambda: np.full(64, 0.05))  # m/s/sqrt(s)
    link_type: np.ndarray = field(default_factory=lambda: np.zeros(64, np.int8))
    link_js_tol_db: np.ndarray = field(default_factory=lambda: np.full(64, 10.0))
    failsafe_s: np.ndarray = field(default_factory=lambda: np.full(64, 1.0))
    gcs_pos: np.ndarray = field(default_factory=lambda: np.zeros((64, 3)))
    nav_vel_err: np.ndarray = field(default_factory=lambda: np.zeros((64, 3)))
    ins_bias_vec: np.ndarray = field(default_factory=lambda: np.zeros((64, 3)))
    link_lost_s: np.ndarray = field(default_factory=lambda: np.zeros(64))
    failsafe: np.ndarray = field(default_factory=lambda: np.zeros(64, bool))  # FC disarmed (drop failsafe)

    def ensure_capacity(self, n: int) -> None:
        if self.links.shape[0] == n:
            return
        self.links = np.zeros((n, n), bool)
        self.nav_drift = np.zeros((n, 3))
        self.gnss_js_tol_db = np.full(n, 30.0)
        self.ins_bias_mps2 = np.full(n, 0.02)
        self.ins_vrw = np.full(n, 0.05)
        self.link_type = np.zeros(n, np.int8)
        self.link_js_tol_db = np.full(n, 10.0)
        self.failsafe_s = np.full(n, 1.0)
        self.gcs_pos = np.zeros((n, 3))
        self.nav_vel_err = np.zeros((n, 3))
        self.ins_bias_vec = np.zeros((n, 3))
        self.link_lost_s = np.zeros(n)
        self.failsafe = np.zeros(n, bool)

    def reset(self) -> None:
        self.next_t = 0.0
        self.links[:] = False
        self.nav_drift[:] = 0.0
        self.nav_vel_err[:] = 0.0
        self.ins_bias_vec[:] = 0.0
        self.link_lost_s[:] = 0.0
        self.failsafe[:] = False
        self.link_type[:] = LINK_NONE

    # ------------------------------------------------------------------ jammer geometry
    def _in_beam(self, state, jid: int, cand: np.ndarray, max_range: float):
        """Candidates inside jammer ``jid``'s beam / range / viewshed; returns (idx, R)."""
        jpos = state.pos[jid]
        cand = cand[cand != jid]
        if cand.size == 0:
            return cand, np.zeros(0)
        rel = state.pos[cand] - jpos
        R = np.sqrt(np.sum(rel * rel, axis=1))
        ok = (R >= 1.0) & (R <= max_range)
        beam = float(self.jam_bearing.get(jid, 0.0))
        az = np.arctan2(rel[:, 1], rel[:, 0])
        dang = np.abs(((az - beam + np.pi) % (2 * np.pi)) - np.pi)
        ok &= dang <= self.jam_beam_half_rad
        vs = self.viewsheds.get(jid)
        if vs is not None and np.any(ok):
            k = np.flatnonzero(ok)
            p = state.pos[cand[k]]
            ok[k] = np.asarray(vs.visible(p[:, 0], p[:, 1], p[:, 2]), bool)
        return cand[ok], R[ok]

    def step(self, state, terrain, rng, events, dt: float) -> None:
        self.ensure_capacity(state.capacity)
        t = float(state.t)
        mobile = np.flatnonzero(state.allocated & state.alive)
        n = state.capacity
        jammed = np.zeros(n, bool)
        link_js = np.full(n, -np.inf)  # control-link J/S (dB) at each receiver (physical mode)
        for jid in self.jammer_ids:
            if not state.alive[jid]:
                continue
            if self.physical:
                pp = self.pp
                idx, R = self._in_beam(state, jid, mobile, pp.max_range_m)
                if idx.size:
                    j_gnss = pp.jam_eirp_dbm - fspl_db(R, pp.gnss_freq_hz)
                    js_gnss = j_gnss - GNSS_SIGNAL_DBM
                    jammed[idx] |= js_gnss >= self.gnss_js_tol_db[idx]
                    rf = idx[self.link_type[idx] == LINK_RF]
                    if rf.size:
                        Rr = R[self.link_type[idx] == LINK_RF]
                        rg = np.sqrt(np.sum((state.pos[rf] - self.gcs_pos[rf]) ** 2, axis=1))
                        js = (pp.jam_eirp_dbm - fspl_db(Rr, pp.link_freq_hz)) - (pp.gcs_eirp_dbm - fspl_db(rg, pp.link_freq_hz))
                        link_js[rf] = np.maximum(link_js[rf], js)
            else:
                idx, R = self._in_beam(state, jid, mobile, 8000.0)
                if idx.size:
                    # J/S proxy: jammer power / R^2 (legacy)
                    js = 5.0e6 / (R * R)
                    jammed[idx[js >= self.jam_js_thresh]] = True
        newly = jammed & ~state.gnss_jammed & state.allocated
        for i in np.flatnonzero(newly):
            events.append({"t": t, "type": "GNSS_DRIFT_ACTIVE", "entity_id": int(i)})
        state.gnss_jammed[:] = jammed
        if mobile.size:
            if self.physical:
                self._nav_physical(state, mobile, jammed, newly, rng, dt)
                self._control_link(state, mobile, link_js, events, t, dt)
            else:
                # One draw per mobile slot in ascending order (identical stream use to the per-slot loop)
                jm = jammed[mobile]
                if self.gnss_noise_m > 0:
                    z = rng.standard_normal((mobile.size, 3))
                else:  # legacy loop drew only for jammed slots when the GNSS noise is zero
                    z = np.zeros((mobile.size, 3))
                    z[jm] = rng.standard_normal((int(jm.sum()), 3))
                jd = mobile[jm]
                self.nav_drift[jd] += self.gnss_drift_mps_per_sqrt_s * np.sqrt(dt) * z[jm]
                state.nav_pos[jd] = state.pos[jd] + self.nav_drift[jd]
                state.nav_vel[jd] = state.vel[jd]
                cl = mobile[~jm]
                self.nav_drift[cl] *= 0.9
                noise = self.gnss_noise_m * z[~jm] if self.gnss_noise_m > 0 else 0.0
                state.nav_pos[cl] = state.pos[cl] + self.nav_drift[cl] + noise
                state.nav_vel[cl] = state.vel[cl]

        # Friis graph at update_hz
        if t + 1e-12 < self.next_t:
            return
        self.next_t = t + 1.0 / self.update_hz
        prev_linked = state.comms_linked.copy()
        self.links[:] = False
        ids = np.flatnonzero(state.allocated & state.alive)
        if ids.size:
            P = state.pos[ids]
            R = np.sqrt(np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2))
            snr = _friis_snr_vec(R)
            jj = jammed[ids]
            snr = np.where(jj[:, None] | jj[None, :], snr * 0.05, snr)
            L = snr >= self.snr_thresh
            np.fill_diagonal(L, False)
            self.links[np.ix_(ids, ids)] = L
            same = state.team[ids][:, None] == state.team[ids][None, :]
            linked = np.any(L & same, axis=1)
            state.comms_linked[ids] = linked
            for k in np.flatnonzero(prev_linked[ids] & ~linked):
                events.append({"t": t, "type": "JAM_LINK_CUT", "entity_id": int(ids[k])})

    # ------------------------------------------------------------------ physical-mode helpers
    def _nav_physical(self, state, mobile, jammed, newly, rng, dt: float) -> None:
        """GNSS-denied INS dead reckoning: per-sortie accelerometer bias (random direction, profile magnitude)
        plus velocity random walk.  Position error grows ~0.5*b*t^2 (tactical MEMS ~1% of distance per 10 min)."""
        nb = np.flatnonzero(newly)
        if nb.size:
            d = rng.standard_normal((nb.size, 3))
            d[:, 2] *= 0.2  # baro-aided altitude channel
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            self.ins_bias_vec[nb] = d * self.ins_bias_mps2[nb, None]
        jm = jammed[mobile]
        jd = mobile[jm]
        if jd.size:
            w = rng.standard_normal((jd.size, 3)) * (self.ins_vrw[jd, None] * np.sqrt(dt))
            w[:, 2] *= 0.2
            self.nav_vel_err[jd] += self.ins_bias_vec[jd] * dt + w
            self.nav_drift[jd] += self.nav_vel_err[jd] * dt
            state.nav_pos[jd] = state.pos[jd] + self.nav_drift[jd]
            state.nav_vel[jd] = state.vel[jd] + self.nav_vel_err[jd]
        cl = mobile[~jm]
        if cl.size:
            # GNSS reacquired: the nav filter re-converges over a few seconds
            self.nav_drift[cl] *= 0.95
            self.nav_vel_err[cl] *= 0.9
            noise = rng.standard_normal((cl.size, 3)) * self.gnss_noise_m
            state.nav_pos[cl] = state.pos[cl] + self.nav_drift[cl] + noise
            state.nav_vel[cl] = state.vel[cl]

    def _control_link(self, state, mobile, link_js, events, t: float, dt: float) -> None:
        rf = mobile[self.link_type[mobile] == LINK_RF]
        if rf.size == 0:
            return
        lost = link_js[rf] >= self.link_js_tol_db[rf]
        self.link_lost_s[rf] = np.where(lost, self.link_lost_s[rf] + dt, 0.0)
        for i in rf[lost & (self.link_lost_s[rf] <= dt + 1e-12)]:
            events.append({"t": t, "type": "CONTROL_LINK_LOST", "entity_id": int(i), "js_db": float(link_js[i])})
        trip = rf[(self.link_lost_s[rf] >= self.failsafe_s[rf]) & ~self.failsafe[rf]]
        for i in trip:
            self.failsafe[i] = True
            events.append({"t": t, "type": "FAILSAFE_DROP", "entity_id": int(i)})
