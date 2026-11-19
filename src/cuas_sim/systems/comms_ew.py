"""N×N Friis comms graph + directional jammer + GNSS random-walk drift (SPEC §5.3, §3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cuas_sim.core.state import MAX_SLOTS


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
    c = 3e8
    fspl_db = 20.0 * np.log10(R_m) + 20.0 * np.log10(freq_hz) - 20.0 * np.log10(c / (4.0 * np.pi))
    # Correct free-space: FSPL = 20log10(d) + 20log10(f) + 20log10(4π/c)
    fspl_db = 20.0 * np.log10(R_m) + 20.0 * np.log10(freq_hz) + 20.0 * np.log10(4.0 * np.pi / c)
    pr_dbm = pt_dbm + gt_db + gr_db - fspl_db
    return float(10 ** ((pr_dbm - noise_dbm) / 10.0))


@dataclass
class CommsEWSystem:
    jammer_ids: list[int] = field(default_factory=list)
    viewsheds: dict = field(default_factory=dict)
    snr_thresh: float = 3.0
    jam_js_thresh: float = 1.0
    jam_beam_half_rad: float = np.deg2rad(30.0)
    jam_bearing: dict = field(default_factory=dict)  # jammer_id -> az
    gnss_drift_mps_per_sqrt_s: float = 2.0  # INS drift rate when jammed
    gnss_noise_m: float = 1.5
    update_hz: float = 5.0
    next_t: float = 0.0
    links: np.ndarray = field(default_factory=lambda: np.zeros((MAX_SLOTS, MAX_SLOTS), bool))
    nav_drift: np.ndarray = field(default_factory=lambda: np.zeros((MAX_SLOTS, 3)))

    def reset(self) -> None:
        self.next_t = 0.0
        self.links[:] = False
        self.nav_drift[:] = 0.0

    def step(self, state, terrain, rng, events, dt: float) -> None:
        t = float(state.t)
        # GNSS nav update every physics tick
        mobile = np.flatnonzero(state.allocated & state.alive)
        jammed = np.zeros(MAX_SLOTS, bool)
        for jid in self.jammer_ids:
            if not state.alive[jid]:
                continue
            jpos = state.pos[jid]
            beam = float(self.jam_bearing.get(jid, 0.0))
            vs = self.viewsheds.get(jid)
            for i in mobile:
                if i == jid:
                    continue
                rel = state.pos[i] - jpos
                R = math.sqrt(float(rel.dot(rel)))  # == np.linalg.norm(rel) bit-for-bit, less overhead
                if R < 1.0 or R > 8000.0:
                    continue
                az = float(np.arctan2(rel[1], rel[0]))
                dang = abs(((az - beam + np.pi) % (2 * np.pi)) - np.pi)
                if dang > self.jam_beam_half_rad:
                    continue
                # J/S proxy: jammer power / R^2
                js = 5.0e6 / (R * R)
                if js < self.jam_js_thresh:
                    continue
                # (pure predicates, so testing LOS last leaves the result unchanged and skips most lookups)
                if vs is not None and not bool(vs.visible(state.pos[i, 0], state.pos[i, 1], state.pos[i, 2])):
                    continue
                jammed[i] = True
        newly = jammed & ~state.gnss_jammed & state.allocated
        for i in np.flatnonzero(newly):
            events.append({"t": t, "type": "GNSS_DRIFT_ACTIVE", "entity_id": int(i)})
        state.gnss_jammed[:] = jammed
        for i in mobile:
            if jammed[i]:
                self.nav_drift[i] += rng.normal(0, self.gnss_drift_mps_per_sqrt_s * np.sqrt(dt), 3)
                state.nav_pos[i] = state.pos[i] + self.nav_drift[i]
                state.nav_vel[i] = state.vel[i]  # no vel drift model in v1
            else:
                # Soft-reset drift toward zero when GNSS returns
                self.nav_drift[i] *= 0.9
                noise = rng.normal(0, self.gnss_noise_m, 3) if self.gnss_noise_m > 0 else 0.0
                state.nav_pos[i] = state.pos[i] + self.nav_drift[i] + noise
                state.nav_vel[i] = state.vel[i]

        # Friis graph at update_hz
        if t + 1e-12 < self.next_t:
            return
        self.next_t = t + 1.0 / self.update_hz
        prev_linked = state.comms_linked.copy()
        self.links[:] = False
        ids = np.flatnonzero(state.allocated & state.alive)
        for a in ids:
            for b in ids:
                if a == b:
                    continue
                R = float(np.linalg.norm(state.pos[a] - state.pos[b]))
                snr = friis_snr(R)
                if jammed[b] or jammed[a]:
                    snr *= 0.05
                self.links[a, b] = snr >= self.snr_thresh
        for i in ids:
            teammates = ids[state.team[ids] == state.team[i]]
            state.comms_linked[i] = bool(np.any(self.links[i, teammates])) if teammates.size else False
            if prev_linked[i] and not state.comms_linked[i]:
                events.append({"t": t, "type": "JAM_LINK_CUT", "entity_id": int(i)})
