"""Pulse-Doppler radar: aspect RCS, 1/R^3 clutter, grazing factor, Doppler notch, Swerling-1, Poisson FA.

(SPEC §5.1)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cuas_sim.core.enums import PlatformType, Team


def aspect_rcs(base_rcs: float, aspect_rad: float, aspect_amp: float = 0.4) -> float:
    """Base RCS modulated by aspect: nose-on (0) smaller than beam aspect (pi/2)."""
    return float(base_rcs * (1.0 + aspect_amp * np.sin(aspect_rad) ** 2))


def grazing_factor(psi_g: float, f_min: float = 0.4, f_max: float = 1.2) -> float:
    """Bounded grazing multipath/rough-surface factor (Validity Envelope proxy for two-ray)."""
    # psi_g = 0 grazing, pi/2 vertical. Softly rises with elevation.
    return float(np.clip(f_min + (f_max - f_min) * np.sin(max(psi_g, 0.0)), f_min, f_max))


def cnr(R: float, h_agl: float, h_clutter: float = 80.0, cnr0: float = 40.0, R0: float = 1000.0) -> float:
    """Pulse-limited clutter CNR ~ 1/R^3 inside the clutter band; 0 above it."""
    if h_agl >= h_clutter or R <= 1.0:
        return 0.0
    return float(cnr0 * (R0 / R) ** 3)


def snr(R, sigma, F_mp, K_radar, CNR) -> float:
    R = max(float(R), 1.0)
    return float(K_radar * sigma * F_mp / (R**4 * (1.0 + CNR)))


def swerling1_pd(snr_lin: float, pfa: float = 1e-6) -> float:
    """Closed-form Swerling-1 detection probability: Pd = Pfa^(1/(1+SNR))."""
    return float(pfa ** (1.0 / (1.0 + max(snr_lin, 0.0))))


@dataclass
class RadarParams:
    K_radar: float = 1.5e14  # so Pd~0.5 at ~4 km for 0.05 m2 RCS in clear air
    pfa: float = 1e-6
    scan_hz: float = 2.0
    max_range_m: float = 12000.0
    h_clutter_m: float = 80.0
    cnr0: float = 40.0
    R0_clutter: float = 1000.0
    notch_mps: float = 3.0
    notch_atten: float = 0.05  # residual SNR fraction inside notch
    range_noise_m: float = 8.0
    az_noise_rad: float = 0.01
    el_noise_rad: float = 0.015
    lambda_fa: float = 0.4  # mean false plots per scan
    mast_height_m: float = 8.0


@dataclass
class Detection:
    radar_id: int
    target_id: int | None  # None for false plot
    t: float
    pos: np.ndarray  # noisy ENU measurement
    range_m: float
    az: float
    el: float
    snr: float
    is_false: bool = False
    cep_m: float = 0.0  # >0: non-radar position fix with this CEP (EO/IR); used by the polar-R tracker


@dataclass
class RadarSystem:
    params: RadarParams = field(default_factory=RadarParams)
    next_scan_t: float = 0.0
    pending: list[Detection] = field(default_factory=list)

    vectorized: bool = False  # M5-scale kernel: all targets of a scan evaluated at once

    def reset(self) -> None:
        self.next_scan_t = 0.0
        self.pending.clear()

    def _scan_vec(self, state, rid, rpos, vs, terrain, rng, out, events, t) -> None:
        """Vectorised version of the per-target scan (same physics: aspect RCS, micro-Doppler floor, grazing,
        1/R^3 clutter, Doppler notch, Swerling-1, Gaussian range/az/el noise)."""
        p = self.params
        tids = np.flatnonzero(state.allocated & state.alive & (state.team == Team.RED))
        if tids.size == 0:
            return
        rel = state.pos[tids] - rpos
        R = np.sqrt(np.sum(rel * rel, axis=1))
        ok = (R >= 1.0) & (R <= p.max_range_m)
        if vs is not None:
            tp = state.pos[tids]
            ok &= np.asarray(vs.visible(tp[:, 0], tp[:, 1], tp[:, 2]), bool)
        tids, rel, R = tids[ok], rel[ok], R[ok]
        if tids.size == 0:
            return
        tpos = state.pos[tids]
        h_agl = tpos[:, 2] - np.asarray(terrain.elevation(tpos[:, 0], tpos[:, 1]), float)
        los = rel / R[:, None]
        yaw = state.rpy[tids, 2]
        cos_as = np.clip(los[:, 0] * np.cos(yaw) + los[:, 1] * np.sin(yaw), -1, 1)
        aspect = np.arccos(np.abs(cos_as))
        sigma = state.base_rcs_m2[tids].astype(float) * (1.0 + 0.4 * np.sin(aspect) ** 2)
        quad = state.platform_type[tids] == PlatformType.QUAD
        sigma = np.where(quad, np.maximum(sigma, state.micro_doppler_rcs[tids].astype(float)), sigma)
        psi_g = np.arcsin(np.clip(rel[:, 2] / R, -1, 1))
        F = np.clip(0.4 + 0.8 * np.sin(np.maximum(psi_g, 0.0)), 0.4, 1.2)
        CNR = np.where(h_agl < p.h_clutter_m, p.cnr0 * (p.R0_clutter / R) ** 3, 0.0)
        snr_lin = p.K_radar * sigma * F / (R**4 * (1.0 + CNR))
        vr = np.sum(rel * state.vel[tids], axis=1) / R
        snr_lin = np.where((np.abs(vr) < p.notch_mps) & (h_agl < p.h_clutter_m), snr_lin * p.notch_atten, snr_lin)
        pd = p.pfa ** (1.0 / (1.0 + np.maximum(snr_lin, 0.0)))
        hit = rng.random(tids.size) <= pd
        k = int(hit.sum())
        if k == 0:
            return
        nz = rng.standard_normal((k, 3))
        tids, rel, R, snr_lin = tids[hit], rel[hit], R[hit], snr_lin[hit]
        az = np.arctan2(rel[:, 1], rel[:, 0]) + p.az_noise_rad * nz[:, 0]
        el = np.arcsin(np.clip(rel[:, 2] / R, -1, 1)) + p.el_noise_rad * nz[:, 1]
        Rm = R + p.range_noise_m * nz[:, 2]
        mp = rpos + Rm[:, None] * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        for j in range(k):
            out.append(Detection(rid, int(tids[j]), t, mp[j], float(Rm[j]), float(az[j]), float(el[j]),
                                 float(snr_lin[j]), False))
            events.append({"t": t, "type": "DETECT", "entity_id": int(tids[j]), "sensor_id": rid,
                           "snr": float(snr_lin[j])})

    def step(self, state, radar_ids, viewsheds, terrain, rng_radar, rng_fa, events) -> list[Detection]:
        """Evaluate scans whose time has elapsed; returns detections written this tick."""
        out: list[Detection] = []
        p = self.params
        t = float(state.t)
        if t + 1e-12 < self.next_scan_t:
            return out
        self.next_scan_t = t + 1.0 / p.scan_hz
        for rid in radar_ids:
            if not state.alive[rid]:
                continue
            rpos = state.pos[rid]
            vs = viewsheds.get(int(rid))
            if self.vectorized:
                self._scan_vec(state, int(rid), rpos, vs, terrain, rng_radar, out, events, t)
            # True targets
            for tid in ([] if self.vectorized else np.flatnonzero(state.allocated & state.alive & (state.team == Team.RED))):
                tpos = state.pos[tid]
                tvel = state.vel[tid]
                rel = tpos - rpos
                R = float(np.linalg.norm(rel))
                if R < 1.0 or R > p.max_range_m:
                    continue
                if vs is not None and not bool(vs.visible(tpos[0], tpos[1], tpos[2])):
                    continue
                h_agl = float(tpos[2] - terrain.elevation(tpos[0], tpos[1]))
                los_u = rel / R
                # aspect vs body forward (0 = nose/tail-on)
                body_fwd = np.array([np.cos(state.rpy[tid, 2]), np.sin(state.rpy[tid, 2]), 0.0])
                cos_as = float(np.clip(np.dot(los_u, body_fwd), -1, 1))
                aspect = float(np.arccos(abs(cos_as)))  # 0 = nose/tail-on, pi/2 = beam
                sigma = aspect_rcs(float(state.base_rcs_m2[tid]), aspect)
                # Rotor micro-Doppler floor for quads (M1; present here for completeness)
                if state.platform_type[tid] == PlatformType.QUAD:
                    sigma = max(sigma, float(state.micro_doppler_rcs[tid]))
                psi_g = float(np.arcsin(np.clip(rel[2] / R, -1, 1)))
                F = grazing_factor(psi_g)
                CNR = cnr(R, h_agl, p.h_clutter_m, p.cnr0, p.R0_clutter)
                snr_lin = snr(R, sigma, F, p.K_radar, CNR)
                # Doppler notch
                vr = float(np.dot(rel, tvel) / R)
                if abs(vr) < p.notch_mps and h_agl < p.h_clutter_m:
                    snr_lin *= p.notch_atten
                pd = swerling1_pd(snr_lin, p.pfa)
                if rng_radar.random() > pd:
                    continue
                # Measurement noise
                az = float(np.arctan2(rel[1], rel[0])) + rng_radar.normal(0, p.az_noise_rad)
                el = float(np.arcsin(np.clip(rel[2] / R, -1, 1))) + rng_radar.normal(0, p.el_noise_rad)
                Rm = R + rng_radar.normal(0, p.range_noise_m)
                mpos = rpos + Rm * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                det = Detection(int(rid), int(tid), t, mpos, Rm, az, el, snr_lin, False)
                out.append(det)
                events.append(
                    {"t": t, "type": "DETECT", "entity_id": int(tid), "sensor_id": int(rid), "snr": snr_lin}
                )
            # Poisson false plots
            kfa = int(rng_fa.poisson(p.lambda_fa))
            for _ in range(kfa):
                Rm = float(rng_fa.uniform(200.0, min(p.max_range_m, 6000.0)))
                az = float(rng_fa.uniform(-np.pi, np.pi))
                el = float(rng_fa.uniform(0.0, 0.15))  # concentrated in clutter band
                mpos = rpos + Rm * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                out.append(Detection(int(rid), None, t, mpos, Rm, az, el, 0.5, True))
                events.append({"t": t, "type": "FALSE_PLOT", "sensor_id": int(rid)})
        self.pending = out
        return out
