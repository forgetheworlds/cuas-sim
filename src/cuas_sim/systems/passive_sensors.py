"""Blue Passive RF ESM (1/R^2 bearing) + Blue/Red analytical EO/IR CEP (SPEC §5.2)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cuas_sim.core.enums import Team


@dataclass
class ESMDetection:
    sensor_id: int
    t: float
    bearing_rad: float
    power: float
    emitter_id: int | None = None


@dataclass
class EOIRDetection:
    sensor_id: int
    target_id: int
    t: float
    pos: np.ndarray
    cep_m: float


@dataclass
class PassiveSensorSystem:
    esm_ids: list[int] = field(default_factory=list)
    eoir_ids: list[int] = field(default_factory=list)  # Blue EO/IR
    red_eoir_ids: list[int] = field(default_factory=list)
    viewsheds: dict = field(default_factory=dict)
    esm_p0: float = 1.0e6  # reference power*R^2 scale
    esm_noise_rad: float = 0.05
    eoir_max_range_m: float = 1500.0
    eoir_fov_half: float = np.deg2rad(20.0)
    eoir_cep0_m: float = 5.0
    eoir_cep_slope: float = 0.01  # m CEP per m range
    scan_hz: float = 2.0
    # M5-scale calibration: detection range scales with the target's critical dimension (Johnson criteria):
    # R_det = eoir_range_per_dim * dim, capped at eoir_max_range_m (thermal C-UAS EO: ~1 km for a 0.35 m drone).
    calibrated: bool = False
    eoir_range_per_dim: float = 0.0
    vectorized: bool = False
    profiles: object = None
    next_t: float = 0.0
    pending_esm: list = field(default_factory=list)
    pending_eoir: list = field(default_factory=list)

    def reset(self) -> None:
        self.next_t = 0.0
        self.pending_esm.clear()
        self.pending_eoir.clear()

    def step(self, state, terrain, rng, events) -> tuple[list, list]:
        t = float(state.t)
        if t + 1e-12 < self.next_t:
            return [], []
        self.next_t = t + 1.0 / self.scan_hz
        esm_out: list[ESMDetection] = []
        eoir_out: list[EOIRDetection] = []
        # ESM: Red emitters (emitting_rf)
        emitters = np.flatnonzero(
            state.allocated & state.alive & state.emitting_rf & (state.team == Team.RED)
        )
        for sid in self.esm_ids:
            if not state.alive[sid]:
                continue
            spos = state.pos[sid]
            vs = self.viewsheds.get(sid)
            for eid in emitters:
                epos = state.pos[eid]
                rel = epos - spos
                R = float(np.linalg.norm(rel))
                if R < 1.0:
                    continue
                if vs is not None and not bool(vs.visible(epos[0], epos[1], epos[2])):
                    continue
                power = self.esm_p0 / (R * R)
                if power < 0.05:
                    continue
                brg = float(np.arctan2(rel[1], rel[0])) + rng.normal(0, self.esm_noise_rad)
                det = ESMDetection(int(sid), t, brg, power, int(eid))
                esm_out.append(det)
                events.append(
                    {
                        "t": t,
                        "type": "ESM_BEARING",
                        "sensor_id": int(sid),
                        "entity_id": int(eid),
                        "bearing": brg,
                    }
                )
                # RWR indication on emitter
                state.rwr_state[eid] = max(int(state.rwr_state[eid]), 1)
                state.rwr_bearing_rad[eid] = float(np.arctan2(spos[1] - epos[1], spos[0] - epos[0]))
        # EO/IR Blue
        reds = np.flatnonzero(state.allocated & state.alive & (state.team == Team.RED))
        for sid in self.eoir_ids:
            if not state.alive[sid]:
                continue
            spos = state.pos[sid]
            vs = self.viewsheds.get(sid)
            # Sensor boresight: +East default or toward nearest red
            if reds.size:
                # Vectorised broad phase (conservative 1 m margin); the exact per-target test below is unchanged
                rv = state.pos[reds] - spos
                Rv = np.sqrt(np.sum(rv * rv, axis=1))
                rmax = np.full(reds.size, self.eoir_max_range_m)
                if self.calibrated:
                    rmax = np.minimum(rmax, self.eoir_range_per_dim * self._eo_dim(state, reds))
                keep = Rv <= rmax + 1.0
                cand = reds[keep]
                rmax_c = dict(zip(map(int, cand), rmax[keep]))
            else:
                cand, rmax_c = reds, {}
            for tid in cand:
                tpos = state.pos[tid]
                rel = tpos - spos
                R = float(np.linalg.norm(rel))
                if R > rmax_c[int(tid)] or R < 1.0:
                    continue
                if vs is not None and not bool(vs.visible(tpos[0], tpos[1], tpos[2])):
                    continue
                # FOV about horizontal to target (simplified: always in FOV if in range for M1 static sites)
                cep = self.eoir_cep0_m + self.eoir_cep_slope * R
                noise = rng.normal(0, cep / 1.1774, 3)  # CEP ≈ 1.1774 σ for 2D; use isotropic 3D approx
                mpos = tpos + noise
                eoir_out.append(EOIRDetection(int(sid), int(tid), t, mpos, cep))
                events.append(
                    {
                        "t": t,
                        "type": "DETECT",
                        "entity_id": int(tid),
                        "sensor_id": int(sid),
                        "modality": "EO_IR",
                        "cep": cep,
                    }
                )
        # Red EO/IR ISR (short-range look at Blue statics) — fills Red perceived picture later
        blues = np.flatnonzero(state.allocated & state.alive & (state.team == Team.BLUE))
        for sid in self.red_eoir_ids:
            if not state.alive[sid]:
                continue
            spos = state.pos[sid]
            for tid in blues:
                tpos = state.pos[tid]
                R = float(np.linalg.norm(tpos - spos))
                if R > 800.0:
                    continue
                cep = self.eoir_cep0_m + self.eoir_cep_slope * R
                mpos = tpos + rng.normal(0, cep / 1.1774, 3)
                eoir_out.append(EOIRDetection(int(sid), int(tid), t, mpos, cep))
        self.pending_esm = esm_out
        self.pending_eoir = eoir_out
        return esm_out, eoir_out

    def _eo_dim(self, state, ids) -> np.ndarray:
        """Critical dimension (m): airframe profile value, else 2 x bounding radius."""
        d = 2.0 * state.bounding_radius_m[ids].astype(float)
        P = self.profiles
        if P is not None:
            h = P.has[ids]
            d = np.where(h, P.eo_dim_m[ids], d)
        return d
