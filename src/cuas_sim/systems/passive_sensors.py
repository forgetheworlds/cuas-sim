"""Blue passive RF ESM and Blue/Red analytical EO/IR sensor models (SPEC §5.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import EsmBearing
from cuas_sim.command.schemas import EoirConfig, EsmConfig
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import EpisodeContext
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.core.state import MAX_SLOTS, Role, Team
from cuas_sim.terrain.viewshed import los_dda

# Notional Red ISR gimballed EO/IR payload parameters (SPEC §5.2)
_RED_ISR_EOIR_R_MAX_M: float = 3500.0  # notional
_RED_ISR_EOIR_CEP_AT_1KM_M: float = 5.0  # notional
_RED_ISR_EOIR_SCAN_HZ: float = 2.0  # notional
_PASSIVE_SCAN_HZ: float = 5.0  # notional Blue ESM & EO/IR scan rate


@dataclass(frozen=True)
class EoirPlot:
    """Analytical short-range EO/IR Cartesian position plot (SPEC §5.2)."""

    t: float
    sensor_slot: int
    sensor_pos: NDArray[np.float64]
    pos_enu: NDArray[np.float64]
    cov_pos: NDArray[np.float64]
    is_false_plot: bool = False
    true_slot: int = -1
    est_rcs_m2: float = 0.05


@dataclass(frozen=True)
class _CompiledEsmSite:
    slot: int
    cfg: EsmConfig
    mast_height_m: float
    r_ref_m: float


@dataclass(frozen=True)
class _CompiledEoirSite:
    slot: int
    cfg: EoirConfig
    mast_height_m: float
    half_fov_rad: float
    default_az_rad: float


class PassiveSensorsSystem:
    """Blue PASSIVE_ESM, Blue EO_IR, and Red ISR EO_IR sensor models (SPEC §5.2)."""

    name: str = "passive_sensors"

    def __init__(self, compiled: CompiledScenario | None = None) -> None:
        self._dt: float = 0.02
        self._passive_period_ticks: int = 10
        self._isr_period_ticks: int = 25
        self._esm_sites: list[_CompiledEsmSite] = []
        self._eoir_sites: list[_CompiledEoirSite] = []
        self._red_isr_slots: tuple[int, ...] = ()
        self._blue_site_slots: tuple[int, ...] = ()

        # Mutable per-episode state
        self._eoir_boresight_az: dict[int, float] = {}
        self._eoir_dwell: dict[tuple[int, int], float] = {}
        self._isr_best_sigma_m: NDArray[np.float64] = np.full(MAX_SLOTS, np.inf, dtype=np.float64)
        self._isr_last_emit_t: dict[tuple[int, int], float] = {}

        self._compiled_id: int | None = None
        if compiled is not None:
            self._configure(compiled)

    def _configure(self, compiled: CompiledScenario) -> None:
        sim = compiled.scenario.sim
        self._dt = float(sim.dt)
        self._passive_period_ticks = max(1, round(1.0 / (_PASSIVE_SCAN_HZ * self._dt)))
        self._isr_period_ticks = max(1, round(1.0 / (_RED_ISR_EOIR_SCAN_HZ * self._dt)))

        esm_sites: list[_CompiledEsmSite] = []
        eoir_sites: list[_CompiledEoirSite] = []
        red_isr: list[int] = []

        for ent in compiled.entities:
            if ent.team == Team.BLUE and ent.site_config is not None:
                scfg = ent.site_config
                if scfg.esm is not None and scfg.esm.enabled:
                    mast = max(float(scfg.esm.sensor_mast_height_m), float(scfg.mast_height_m))
                    esm_sites.append(
                        _CompiledEsmSite(
                            slot=ent.slot,
                            cfg=scfg.esm,
                            mast_height_m=mast,
                            r_ref_m=max(100.0, 0.5 * float(scfg.esm.r_max_m)),
                        )
                    )
                if scfg.eoir is not None and scfg.eoir.enabled:
                    mast = max(float(scfg.eoir.sensor_mast_height_m), float(scfg.mast_height_m))
                    sx, sy = float(ent.pos[0]), float(ent.pos[1])
                    def_az = math.atan2(-sy, -sx) if (sx != 0.0 or sy != 0.0) else math.pi
                    eoir_sites.append(
                        _CompiledEoirSite(
                            slot=ent.slot,
                            cfg=scfg.eoir,
                            mast_height_m=mast,
                            half_fov_rad=0.5 * math.radians(float(scfg.eoir.fov_deg)),
                            default_az_rad=def_az,
                        )
                    )
            elif ent.team == Team.RED and ent.role == Role.ISR:
                red_isr.append(ent.slot)

        self._esm_sites = esm_sites
        self._eoir_sites = eoir_sites
        self._red_isr_slots = tuple(red_isr)
        self._blue_site_slots = tuple(compiled.blue_site_slots)
        self._compiled_id = id(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        """Reset EO/IR gimbal state, dwell timers, and Red ISR intel precision."""
        if self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        self._eoir_boresight_az = {site.slot: site.default_az_rad for site in self._eoir_sites}
        self._eoir_dwell.clear()
        self._isr_last_emit_t.clear()
        init_sigma = float(ctx.compiled.scenario.red.intel_sigma_m)
        self._isr_best_sigma_m.fill(init_sigma if init_sigma > 0.0 else 0.0)

    @staticmethod
    def _check_site_los(
        ctx: EpisodeContext,
        site_slot: int,
        sensor_pos: NDArray[np.float64],
        target_pos: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        viewsheds = ctx.compiled.viewsheds
        if (
            viewsheds is not None
            and hasattr(viewsheds, "grids")
            and site_slot in viewsheds.grids
        ):
            return np.asarray(
                viewsheds.visible(
                    site_slot, target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]
                ),
                dtype=bool,
            )
        terrain = ctx.compiled.terrain
        if terrain is not None:
            p0 = np.broadcast_to(sensor_pos, target_pos.shape)
            return np.asarray(los_dda(terrain, p0, target_pos, step_m=25.0), dtype=bool)
        return np.ones(target_pos.shape[0], dtype=bool)

    def _step_blue_esm(self, ctx: EpisodeContext) -> None:
        if not self._esm_sites:
            return
        state = ctx.state
        red_emit_idx = np.flatnonzero(
            state.active_mask & (state.team == int(Team.RED)) & state.emitting_rf
        )
        if red_emit_idx.size == 0:
            return

        t_pos = state.pos[red_emit_idx]
        for esm in self._esm_sites:
            if not (state.alive[esm.slot] and state.active[esm.slot]):
                continue
            esm_pos = state.pos[esm.slot].copy()
            esm_pos[2] += esm.mast_height_m
            cfg = esm.cfg

            diff = t_pos - esm_pos[None, :]
            ranges = np.linalg.norm(diff, axis=1)
            in_range = (ranges > 1.0) & (ranges <= float(cfg.r_max_m))
            if not np.any(in_range):
                continue

            cand_idx = np.flatnonzero(in_range)
            vis = self._check_site_los(ctx, esm.slot, esm_pos, t_pos[cand_idx])
            if not np.any(vis):
                continue

            det_local = cand_idx[vis]
            det_slots = red_emit_idx[det_local]
            det_diff = diff[det_local]
            det_r = ranges[det_local]

            # 1/R^2 one-way signal strength and SNR-scaled bearing noise
            sig_strength = (1000.0 / np.maximum(det_r, 10.0)) ** 2
            sigma_eff = np.clip(
                float(cfg.sigma_az_rad) * (np.maximum(det_r, 200.0) / esm.r_ref_m),
                0.5 * float(cfg.sigma_az_rad),
                3.0 * float(cfg.sigma_az_rad),
            )
            noise = ctx.rng.radar.normal(0.0, 1.0, size=(det_local.size, 2)) * sigma_eff[:, None]

            for k in range(det_local.size):
                dx, dy, dz = det_diff[k]
                horiz = max(math.hypot(float(dx), float(dy)), 1e-6)
                az_true = math.atan2(float(dy), float(dx))
                el_true = math.atan2(float(dz), horiz)

                az_m = float(wrap_pi(az_true + float(noise[k, 0])))
                el_m = float(
                    np.clip(el_true + float(noise[k, 1]), -0.499 * math.pi, 0.499 * math.pi)
                )
                sig_f = float(sig_strength[k])
                sig_rad = float(sigma_eff[k])
                tslot = int(det_slots[k])

                ctx.plots.esm_bearings.append(
                    EsmBearing(
                        t=ctx.t,
                        receiver_slot=esm.slot,
                        bearing_rad=az_m,
                        elevation_rad=el_m,
                        sigma_rad=sig_rad,
                        signal_strength=sig_f,
                    )
                )
                ctx.events.emit(
                    EventType.ESM_BEARING,
                    t=ctx.t,
                    tick=ctx.tick,
                    slot=esm.slot,
                    other=tslot,
                    bearing_rad=az_m,
                    elevation_rad=el_m,
                    signal_strength=sig_f,
                )

    def _step_blue_eoir(self, ctx: EpisodeContext, dt_scan: float) -> None:
        if not self._eoir_sites:
            return
        state = ctx.state
        red_idx = np.flatnonzero(state.active_mask & (state.team == int(Team.RED)))
        if red_idx.size == 0:
            self._eoir_dwell.clear()
            return

        t_pos = state.pos[red_idx]
        pic = ctx.picture_visible

        for eoir in self._eoir_sites:
            if not (state.alive[eoir.slot] and state.active[eoir.slot]):
                continue
            cfg = eoir.cfg
            eoir_pos = state.pos[eoir.slot].copy()
            eoir_pos[2] += eoir.mast_height_m

            diff = t_pos - eoir_pos[None, :]
            ranges = np.linalg.norm(diff, axis=1)
            in_range = (ranges > 1.0) & (ranges <= float(cfg.r_max_m))

            vis_mask = np.zeros(red_idx.size, dtype=bool)
            if np.any(in_range):
                cand_idx = np.flatnonzero(in_range)
                vis = self._check_site_los(ctx, eoir.slot, eoir_pos, t_pos[cand_idx])
                vis_mask[cand_idx[vis]] = True

            full_360 = float(cfg.fov_deg) >= 359.9
            boresight = self._eoir_boresight_az.get(eoir.slot, eoir.default_az_rad)
            az_all = np.arctan2(diff[:, 1], diff[:, 0])

            if full_360:
                in_fov = vis_mask
            else:
                ang_off = np.abs(
                    np.asarray(wrap_pi(az_all - boresight), dtype=np.float64)
                )
                in_fov = vis_mask & (ang_off <= eoir.half_fov_rad + 1e-9)

                # Gimbal steering: track closest in FOV, else cue to picture, else sweep
                if np.any(in_fov):
                    fov_idx = np.flatnonzero(in_fov)
                    closest = fov_idx[int(np.argmin(ranges[fov_idx]))]
                    boresight = float(az_all[closest])
                elif pic.track_id.shape[0] > 0:
                    pos_ext, _ = pic.extrapolate(ctx.t)
                    d_trk = pos_ext[:, :2] - eoir_pos[None, :2]
                    r_trk = np.linalg.norm(d_trk, axis=1)
                    in_cue = r_trk <= float(cfg.r_max_m)
                    if np.any(in_cue):
                        cue_idx = np.flatnonzero(in_cue)
                        best_trk = cue_idx[int(np.argmin(r_trk[cue_idx]))]
                        boresight = float(
                            math.atan2(float(d_trk[best_trk, 1]), float(d_trk[best_trk, 0]))
                        )
                    else:
                        step_az = min(1.5 * eoir.half_fov_rad, 0.6)
                        boresight = float(wrap_pi(boresight + step_az))
                else:
                    step_az = min(1.5 * eoir.half_fov_rad, 0.6)
                    boresight = float(wrap_pi(boresight + step_az))

                self._eoir_boresight_az[eoir.slot] = boresight
                ang_off = np.abs(
                    np.asarray(wrap_pi(az_all - boresight), dtype=np.float64)
                )
                in_fov = vis_mask & (ang_off <= eoir.half_fov_rad + 1e-9)

            # Update dwell timers and emit EoirPlot once dwell_s is satisfied
            seen_slots: set[int] = set()
            for loc_i in np.flatnonzero(in_fov):
                tslot = int(red_idx[loc_i])
                seen_slots.add(tslot)
                key = (eoir.slot, tslot)
                dwell_t = self._eoir_dwell.get(key, 0.0) + dt_scan
                self._eoir_dwell[key] = dwell_t

                if dwell_t + 1e-9 < float(cfg.dwell_s):
                    continue

                r_true = float(ranges[loc_i])
                cep_m = float(cfg.cep_at_1km_m) * (r_true / 1000.0)
                sigma_m = max(cep_m / 1.17741, 0.25)
                noise = ctx.rng.radar.normal(0.0, sigma_m, size=3)
                meas_pos = t_pos[loc_i] + noise
                var = sigma_m * sigma_m
                cov = np.diag([var, var, var])

                ctx.plots.eoir_plots.append(
                    EoirPlot(
                        t=ctx.t,
                        sensor_slot=eoir.slot,
                        sensor_pos=eoir_pos.copy(),
                        pos_enu=meas_pos,
                        cov_pos=cov,
                        is_false_plot=False,
                        true_slot=tslot,
                        est_rcs_m2=0.05,
                    )
                )

            # Reset dwell for targets no longer in FOV/LOS
            stale_keys = [
                k for k in self._eoir_dwell if k[0] == eoir.slot and k[1] not in seen_slots
            ]
            for k in stale_keys:
                del self._eoir_dwell[k]

    def _step_red_isr(self, ctx: EpisodeContext) -> None:
        if not self._red_isr_slots or not self._blue_site_slots:
            return
        state = ctx.state
        active_isr = [
            s
            for s in self._red_isr_slots
            if state.alive[s] and state.active[s] and state.comms_linked[s]
        ]
        if not active_isr:
            return

        alive_blue = [
            s for s in self._blue_site_slots if state.alive[s] and state.active[s]
        ]
        if not alive_blue:
            return

        viewsheds = ctx.compiled.viewsheds
        terrain = ctx.compiled.terrain
        intel_by_name = {tgt.name: i for i, tgt in enumerate(ctx.red_intel)}

        for isr_slot in active_isr:
            isr_pos = state.pos[isr_slot]
            for bslot in alive_blue:
                b_pos = state.pos[bslot]
                diff = b_pos - isr_pos
                r = float(np.linalg.norm(diff))
                if r <= 1.0 or r > _RED_ISR_EOIR_R_MAX_M:
                    continue

                # Symmetric viewshed pre-filter (O(1)) with los_dda fallback
                if (
                    viewsheds is not None
                    and hasattr(viewsheds, "grids")
                    and bslot in viewsheds.grids
                ):
                    vis = bool(
                        viewsheds.visible(
                            bslot, float(isr_pos[0]), float(isr_pos[1]), float(isr_pos[2])
                        )
                    )
                elif terrain is not None:
                    vis = bool(los_dda(terrain, isr_pos, b_pos, step_m=25.0))
                else:
                    vis = True

                if not vis:
                    continue

                b_name = state.name[bslot]
                cep_m = _RED_ISR_EOIR_CEP_AT_1KM_M * (r / 1000.0)
                sigma_m = max(cep_m / 1.17741, 0.5)
                is_refinement = (
                    b_name not in intel_by_name
                    or sigma_m <= self._isr_best_sigma_m[bslot] - 1e-6
                )
                if is_refinement:
                    noise = ctx.rng.intel_noise.normal(0.0, sigma_m, size=3)
                    est_pos = b_pos + noise
                    if terrain is not None:
                        est_pos[2] = float(
                            terrain.elevation(float(est_pos[0]), float(est_pos[1]))
                        )

                    dal_w = float(state.dal_weight[bslot])
                    updated = IntelTarget(name=b_name, pos_enu=est_pos, dal_weight=dal_w)
                    idx = intel_by_name.get(b_name)
                    if idx is not None:
                        ctx.red_intel[idx] = updated
                    else:
                        intel_by_name[b_name] = len(ctx.red_intel)
                        ctx.red_intel.append(updated)
                    self._isr_best_sigma_m[bslot] = sigma_m
                    emit_pos = est_pos
                else:
                    idx = intel_by_name.get(b_name)
                    emit_pos = (
                        ctx.red_intel[idx].pos_enu if idx is not None else b_pos
                    )

                pair_key = (isr_slot, bslot)
                last_emit = self._isr_last_emit_t.get(pair_key, -1e9)
                if is_refinement or (float(ctx.t) - last_emit >= 2.0):
                    self._isr_last_emit_t[pair_key] = float(ctx.t)
                    ctx.events.emit(
                        EventType.DETECT,
                        t=ctx.t,
                        tick=ctx.tick,
                        slot=isr_slot,
                        other=bslot,
                        verbose=False,
                        sensor="ISR_EOIR",
                        sigma_m=float(sigma_m),
                        range_m=float(r),
                        refined=bool(is_refinement),
                        pos=emit_pos.tolist(),
                    )

    def step(self, ctx: EpisodeContext) -> None:
        """Evaluate Blue ESM, Blue EO/IR, and Red ISR EO/IR on scheduled scan ticks."""
        if not self._esm_sites and not self._eoir_sites and not self._red_isr_slots:
            return

        tick = ctx.tick
        if (self._esm_sites or self._eoir_sites) and (tick % self._passive_period_ticks == 0):
            self._step_blue_esm(ctx)
            self._step_blue_eoir(ctx, dt_scan=self._passive_period_ticks * self._dt)

        if self._red_isr_slots and (tick % self._isr_period_ticks == 0):
            self._step_red_isr(ctx)


__all__ = [
    "EoirPlot",
    "PassiveSensorsSystem",
]
