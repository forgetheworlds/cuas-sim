"""Pulse-Doppler radar model with 1/R^3 clutter, micro-Doppler, and Swerling-1 Pd (SPEC §5.1).

Perfect-IFF Assumption:
    Blue friendly airborne platforms (e.g., ``AIR_INTERCEPTOR``) are assumed to carry
    ideal IFF transponders and are excluded from target evaluation so Blue radars report
    only hostile Red platforms plus clutter-band Poisson false alarms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cuas_sim.command.schemas import RadarConfig
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import EpisodeContext
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.core.state import Role, RwrState, Team


@dataclass(frozen=True)
class RadarPlot:
    """Single noisy spherical + Cartesian radar plot produced on a scan tick."""

    t: float
    sensor_slot: int
    sensor_pos: NDArray[np.float64]
    range_m: float
    az_rad: float
    el_rad: float
    vr_mps: float
    sigma_r_m: float
    sigma_az_rad: float
    sigma_el_rad: float
    pos_enu: NDArray[np.float64]
    snr: float
    rcs_est_m2: float
    is_false_plot: bool = False
    true_slot: int = -1


@dataclass(frozen=True)
class _CompiledRadarSite:
    slot: int
    cfg: RadarConfig
    scan_period_ticks: int
    mast_height_m: float
    cnr_ref_const: float


def aspect_rcs(
    base_rcs_m2: float | ArrayLike,
    target_vel: ArrayLike,
    los_vec: ArrayLike,
    aspect_modulation: float = 0.5,
) -> float | NDArray[np.float64]:
    """Modulate target RCS by aspect angle relative to radar line-of-sight.

    Broadside aspects (velocity perpendicular to LOS) yield higher RCS than nose/tail
    aspects while preserving positive values and zero-velocity safety.
    Supports both single vectors ``(3,)`` and batched ``(N, 3)`` arrays.
    """
    vel_arr = np.asarray(target_vel, dtype=np.float64)
    los_arr = np.asarray(los_vec, dtype=np.float64)
    base_arr = np.asarray(base_rcs_m2, dtype=np.float64)

    single = vel_arr.ndim == 1 and los_arr.ndim == 1 and base_arr.ndim == 0
    if vel_arr.ndim == 1:
        vel_arr = vel_arr[None, :]
    if los_arr.ndim == 1:
        los_arr = los_arr[None, :]

    v_norm = np.linalg.norm(vel_arr, axis=-1)
    l_norm = np.linalg.norm(los_arr, axis=-1)
    denom = v_norm * l_norm

    cos_theta = np.zeros_like(denom, dtype=np.float64)
    valid = denom > 1e-9
    dots = np.sum(vel_arr * los_arr, axis=-1)
    cos_theta = np.where(valid, np.clip(dots / np.where(valid, denom, 1.0), -1.0, 1.0), 0.0)

    # For zero-velocity targets (e.g. hovering rotorcraft), factor = 1.0
    factor = np.where(
        valid,
        1.0 + float(aspect_modulation) * (0.5 - cos_theta * cos_theta),
        1.0,
    )
    factor = np.maximum(factor, 0.1)
    out = np.maximum(base_arr * factor, 1e-6)
    if single:
        return float(out[0])
    return out


def clutter_cnr(
    range_m: float | ArrayLike,
    h_agl_m: float | ArrayLike,
    clutter_agl_m: float,
    cnr_ref_const: float,
) -> float | NDArray[np.float64]:
    """Compute pulse-limited ground clutter-to-noise ratio (SPEC §5.1).

    Inside the ground-clutter band (``h_agl_m < clutter_agl_m``), CNR scales strictly
    as ``cnr_ref_const / range_m**3``. Outside the clutter band, CNR is ``0.0``.
    """
    scalar = (
        np.ndim(range_m) == 0
        and np.ndim(h_agl_m) == 0
    )
    r_arr = np.maximum(np.asarray(range_m, dtype=np.float64), 1.0)
    h_arr = np.asarray(h_agl_m, dtype=np.float64)
    in_band = h_arr < float(clutter_agl_m)
    cnr = np.where(in_band, float(cnr_ref_const) / (r_arr * r_arr * r_arr), 0.0)
    if scalar:
        return float(cnr)
    return cnr


def grazing_multipath_factor(
    psi_g_rad: float | ArrayLike,
    min_factor: float = 0.35,
) -> float | NDArray[np.float64]:
    """Bounded grazing-angle multipath fading proxy ``F_mp(psi_g) in [min_factor, 1.0]``."""
    scalar = np.ndim(psi_g_rad) == 0
    psi = np.maximum(np.abs(np.asarray(psi_g_rad, dtype=np.float64)), 0.0)
    f_min = float(np.clip(min_factor, 0.0, 1.0))
    # Smooth transition across ~0.08 rad (~4.6 deg) grazing angle
    fade = 1.0 - np.exp(-((psi / 0.08) ** 2))
    out = np.clip(f_min + (1.0 - f_min) * fade, f_min, 1.0)
    if scalar:
        return float(out)
    return out


def radar_snr(
    range_m: float | ArrayLike,
    rcs_m2: float | ArrayLike,
    h_agl_m: float | ArrayLike,
    radial_vel_mps: float | ArrayLike,
    micro_doppler_rcs: float | ArrayLike,
    k_radar: float,
    clutter_agl_m: float,
    cnr_const: float,
    notch_mps: float,
    notch_attenuation: float = 0.05,
    grazing_rad: float | ArrayLike | None = None,
) -> float | NDArray[np.float64]:
    """Compute Pulse-Doppler radar SNR with 1/R^3 clutter, Doppler notch, and micro-Doppler.

    Inside the clutter band (``h_agl_m < clutter_agl_m``) and zero-Doppler notch
    (``|v_r| < notch_mps``), airframe RCS is attenuated by ``notch_attenuation``.
    ``micro_doppler_rcs`` is added outside notch attenuation so hovering quadcopters
    remain detectable in ground clutter.
    """
    scalar = (
        np.ndim(range_m) == 0
        and np.ndim(rcs_m2) == 0
        and np.ndim(h_agl_m) == 0
        and np.ndim(radial_vel_mps) == 0
        and np.ndim(micro_doppler_rcs) == 0
        and (grazing_rad is None or np.ndim(grazing_rad) == 0)
    )

    r_arr = np.maximum(np.asarray(range_m, dtype=np.float64), 1.0)
    rcs_arr = np.maximum(np.asarray(rcs_m2, dtype=np.float64), 0.0)
    h_arr = np.asarray(h_agl_m, dtype=np.float64)
    vr_arr = np.asarray(radial_vel_mps, dtype=np.float64)
    md_arr = np.maximum(np.asarray(micro_doppler_rcs, dtype=np.float64), 0.0)

    in_clutter = h_arr < float(clutter_agl_m)
    in_notch = np.abs(vr_arr) < float(notch_mps)
    att_rcs = np.where(in_clutter & in_notch, rcs_arr * float(notch_attenuation), rcs_arr)
    sigma_eff = att_rcs + md_arr

    cnr = clutter_cnr(r_arr, h_arr, clutter_agl_m, cnr_const)
    f_mp = 1.0 if grazing_rad is None else grazing_multipath_factor(grazing_rad)
    snr = (float(k_radar) * sigma_eff * f_mp) / ((r_arr**4) * (1.0 + cnr))

    if scalar:
        return float(snr)
    return snr


def swerling1_pd(
    snr: float | ArrayLike,
    p_fa: float | ArrayLike,
) -> float | NDArray[np.float64]:
    """Closed-form Swerling-1 detection probability: ``Pd = Pfa ** (1 / (1 + SNR))``."""
    scalar = np.ndim(snr) == 0 and np.ndim(p_fa) == 0
    snr_arr = np.maximum(np.asarray(snr, dtype=np.float64), 0.0)
    pfa_arr = np.clip(np.asarray(p_fa, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    pd = np.power(pfa_arr, 1.0 / (1.0 + snr_arr))
    if scalar:
        return float(pd)
    return pd


def _terrain_elevation_batch(
    terrain: Any,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float64]:
    if terrain is None:
        return np.zeros_like(x, dtype=np.float64)
    if hasattr(terrain, "elevation_array"):
        return np.asarray(terrain.elevation_array(x, y), dtype=np.float64)
    return np.array(
        [float(terrain.elevation(float(xi), float(yi))) for xi, yi in zip(x, y, strict=True)]
    )


def _los_visible_fallback(
    terrain: Any,
    p0: NDArray[np.float64],
    targets: NDArray[np.float64],
    n_samples: int = 16,
) -> NDArray[np.bool_]:
    """Lightweight vectorized terrain LOS check when precomputed viewsheds are absent."""
    m = targets.shape[0]
    if m == 0 or terrain is None:
        return np.ones(m, dtype=bool)
    s = np.linspace(0.05, 0.95, n_samples, dtype=np.float64)[None, :, None]  # (1, S, 1)
    pts = p0[None, None, :] + s * (targets[:, None, :] - p0[None, None, :])  # (M, S, 3)
    elev = _terrain_elevation_batch(terrain, pts[..., 0].ravel(), pts[..., 1].ravel()).reshape(
        m, n_samples
    )
    return np.all(pts[..., 2] >= elev, axis=1)


class RadarSystem:
    """Sensors stage implementing Pulse-Doppler radar scans, false plots, and RWR updates.

    Perfect-IFF Assumption:
        Only Red active platforms are evaluated for target detections; Blue friendly
        entities (including airborne interceptors) are assumed positively identified
        via IFF and never generate hostile target plots.
    """

    name: str = "sensors"

    def __init__(
        self,
        compiled: CompiledScenario | None = None,
        sigma_vr_mps: float = 1.0,
        aspect_modulation: float = 0.5,
        track_lock_gate_m: float = 150.0,
    ) -> None:
        self.sigma_vr_mps = float(sigma_vr_mps)
        self.aspect_modulation = float(aspect_modulation)
        self.track_lock_gate_m = float(track_lock_gate_m)
        self._radars: list[_CompiledRadarSite] = []
        self._compiled_id: int | None = None
        if compiled is not None:
            self._build_radar_table(compiled)

    def _build_radar_table(self, compiled: CompiledScenario) -> None:
        dt = float(compiled.scenario.sim.dt)
        radars: list[_CompiledRadarSite] = []
        for ent in compiled.entities:
            if ent.role != Role.RADAR_SITE or ent.site_config is None:
                continue
            rcfg = ent.site_config.radar
            if rcfg is None or not rcfg.enabled:
                continue
            period_ticks = max(1, round(1.0 / (float(rcfg.scan_hz) * dt)))
            mast = max(float(rcfg.sensor_mast_height_m), float(ent.site_config.mast_height_m))
            cnr_ref_const = float(rcfg.clutter_ref_cnr) * (float(rcfg.clutter_ref_range_m) ** 3)
            radars.append(
                _CompiledRadarSite(
                    slot=ent.slot,
                    cfg=rcfg,
                    scan_period_ticks=period_ticks,
                    mast_height_m=mast,
                    cnr_ref_const=cnr_ref_const,
                )
            )
        self._radars = radars
        self._compiled_id = id(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        """Reset radar internal state for a new episode."""
        if self._compiled_id != id(ctx.compiled):
            self._build_radar_table(ctx.compiled)

    def _confirmed_track_positions(self, ctx: EpisodeContext) -> NDArray[np.float64]:
        pic = ctx.picture_visible
        if pic.track_id.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        mask = pic.confirmed
        if pic.is_false_track is not None:
            mask = mask & (~pic.is_false_track)
        if not np.any(mask):
            return np.zeros((0, 3), dtype=np.float64)
        pos_ext, _ = pic.extrapolate(ctx.t)
        return pos_ext[mask]

    def step(self, ctx: EpisodeContext) -> None:
        """Execute radar scans on due scan ticks and populate ``ctx.plots.radar_plots``."""
        if not self._radars:
            return

        state = ctx.state
        tick = ctx.tick

        # Determine which radars are scheduled on this tick
        scheduled_radars = [r for r in self._radars if tick % r.scan_period_ticks == 0]
        if not scheduled_radars:
            return

        due_radars = [
            r for r in scheduled_radars if bool(state.alive[r.slot] and state.active[r.slot])
        ]
        red_mask = state.active_mask & (state.team == int(Team.RED))
        red_idx = np.flatnonzero(red_mask)
        if not due_radars:
            if red_idx.size > 0:
                state.rwr_state[red_idx] = int(RwrState.NONE)
                state.rwr_bearing_rad[red_idx] = np.float32(0.0)
            return

        terrain = ctx.compiled.terrain
        viewsheds = ctx.compiled.viewsheds
        confirmed_tracks = self._confirmed_track_positions(ctx)

        # Track RWR state across all scanning radars on this tick
        prev_rwr_state = state.rwr_state[red_idx].copy() if red_idx.size > 0 else np.zeros(0)
        new_rwr_state = np.full(red_idx.size, int(RwrState.NONE), dtype=np.int8)
        new_rwr_bearing = np.zeros(red_idx.size, dtype=np.float32)
        best_rwr_range = np.full(red_idx.size, np.inf, dtype=np.float64)
        lock_sources = np.full(red_idx.size, -1, dtype=np.int32)

        for rsite in due_radars:
            cfg = rsite.cfg
            radar_pos = state.pos[rsite.slot].copy()
            radar_pos[2] += rsite.mast_height_m

            if red_idx.size > 0:
                t_pos = state.pos[red_idx]
                t_vel = state.vel[red_idx]
                diff = t_pos - radar_pos[None, :]
                ranges = np.linalg.norm(diff, axis=1)
                in_range = (ranges > 1.0) & (ranges <= float(cfg.r_max_m))

                if viewsheds is not None and hasattr(viewsheds, "visible"):
                    vis = np.asarray(
                        viewsheds.visible(rsite.slot, t_pos[:, 0], t_pos[:, 1], t_pos[:, 2]),
                        dtype=bool,
                    )
                else:
                    vis = _los_visible_fallback(terrain, radar_pos, t_pos)

                illuminated = in_range & vis
                if np.any(illuminated):
                    illum_local = np.flatnonzero(illuminated)
                    illum_slots = red_idx[illum_local]
                    illum_diff = diff[illum_local]
                    illum_ranges = ranges[illum_local]
                    illum_pos = t_pos[illum_local]
                    illum_vel = t_vel[illum_local]

                    # RWR state & bearing update
                    bearings = np.arctan2(-illum_diff[:, 1], -illum_diff[:, 0])
                    locked = np.zeros(illum_local.size, dtype=bool)
                    if confirmed_tracks.shape[0] > 0:
                        dists_to_tracks = np.linalg.norm(
                            illum_pos[:, None, :] - confirmed_tracks[None, :, :],
                            axis=-1,
                        )
                        locked = np.min(dists_to_tracks, axis=1) <= self.track_lock_gate_m

                    for j, loc_i in enumerate(illum_local):
                        cand_state = (
                            int(RwrState.TRACK_LOCK) if locked[j] else int(RwrState.SEARCH)
                        )
                        if cand_state > new_rwr_state[loc_i] or (
                            cand_state == new_rwr_state[loc_i]
                            and illum_ranges[j] < best_rwr_range[loc_i]
                        ):
                            new_rwr_state[loc_i] = cand_state
                            new_rwr_bearing[loc_i] = np.float32(wrap_pi(float(bearings[j])))
                            best_rwr_range[loc_i] = illum_ranges[j]
                            if locked[j]:
                                lock_sources[loc_i] = rsite.slot

                    # Ground elevation & AGL height
                    ground_z = _terrain_elevation_batch(terrain, illum_pos[:, 0], illum_pos[:, 1])
                    h_agl = np.maximum(illum_pos[:, 2] - ground_z, 0.0)
                    horiz_r = np.maximum(np.hypot(illum_diff[:, 0], illum_diff[:, 1]), 1.0)
                    psi_g = np.arctan2(h_agl, horiz_r)

                    los_unit = illum_diff / illum_ranges[:, None]
                    vr = np.sum(los_unit * illum_vel, axis=1)

                    rcs_eff = np.asarray(
                        aspect_rcs(
                            state.base_rcs_m2[illum_slots],
                            illum_vel,
                            illum_diff,
                            aspect_modulation=self.aspect_modulation,
                        ),
                        dtype=np.float64,
                    )
                    snr_vals = np.asarray(
                        radar_snr(
                            range_m=illum_ranges,
                            rcs_m2=rcs_eff,
                            h_agl_m=h_agl,
                            radial_vel_mps=vr,
                            micro_doppler_rcs=state.micro_doppler_rcs[illum_slots],
                            k_radar=cfg.k_radar,
                            clutter_agl_m=cfg.clutter_agl_m,
                            cnr_const=rsite.cnr_ref_const,
                            notch_mps=cfg.notch_mps,
                            notch_attenuation=cfg.notch_attenuation,
                            grazing_rad=psi_g,
                        ),
                        dtype=np.float64,
                    )
                    pd_vals = np.asarray(swerling1_pd(snr_vals, cfg.p_fa), dtype=np.float64)
                    draws = ctx.rng.radar.random(illum_local.size)
                    det_indices = np.flatnonzero(draws < pd_vals)

                    if det_indices.size > 0:
                        noise = ctx.rng.radar.normal(
                            loc=0.0,
                            scale=np.array(
                                [
                                    cfg.sigma_r_m,
                                    cfg.sigma_az_rad,
                                    cfg.sigma_el_rad,
                                    self.sigma_vr_mps,
                                ],
                                dtype=np.float64,
                            ),
                            size=(det_indices.size, 4),
                        )
                        for k, det_i in enumerate(det_indices):
                            dx, dy, dz = illum_diff[det_i]
                            r_true = illum_ranges[det_i]
                            az_true = math.atan2(dy, dx)
                            el_true = math.atan2(dz, max(math.hypot(dx, dy), 1e-6))

                            r_m = max(float(r_true + noise[k, 0]), 1.0)
                            az_m = float(wrap_pi(az_true + noise[k, 1]))
                            el_m = float(
                                np.clip(el_true + noise[k, 2], -0.499 * math.pi, 0.499 * math.pi)
                            )
                            vr_m = float(vr[det_i] + noise[k, 3])

                            cos_el = math.cos(el_m)
                            pos_enu = radar_pos + np.array(
                                [
                                    r_m * cos_el * math.cos(az_m),
                                    r_m * cos_el * math.sin(az_m),
                                    r_m * math.sin(el_m),
                                ],
                                dtype=np.float64,
                            )
                            tslot = int(illum_slots[det_i])
                            ctx.plots.radar_plots.append(
                                RadarPlot(
                                    t=ctx.t,
                                    sensor_slot=rsite.slot,
                                    sensor_pos=radar_pos,
                                    range_m=r_m,
                                    az_rad=az_m,
                                    el_rad=el_m,
                                    vr_mps=vr_m,
                                    sigma_r_m=float(cfg.sigma_r_m),
                                    sigma_az_rad=float(cfg.sigma_az_rad),
                                    sigma_el_rad=float(cfg.sigma_el_rad),
                                    pos_enu=pos_enu,
                                    snr=float(snr_vals[det_i]),
                                    rcs_est_m2=float(rcs_eff[det_i]),
                                    is_false_plot=False,
                                    true_slot=tslot,
                                )
                            )
                            ctx.events.emit(
                                EventType.DETECT,
                                t=ctx.t,
                                tick=tick,
                                slot=rsite.slot,
                                other=tslot,
                                range_m=r_m,
                                snr=float(snr_vals[det_i]),
                            )

            # Poisson false alarm plots concentrated in ground clutter band
            if cfg.lambda_fa > 0.0:
                k_fa = int(ctx.rng.false_plots.poisson(float(cfg.lambda_fa)))
                if k_fa > 0:
                    r_min_fa = min(200.0, 0.1 * float(cfg.r_max_m))
                    r_fa = ctx.rng.false_plots.uniform(r_min_fa, float(cfg.r_max_m), size=k_fa)
                    az_fa = ctx.rng.false_plots.uniform(-math.pi, math.pi, size=k_fa)
                    max_clutter_h = max(float(cfg.clutter_agl_m), 15.0)
                    h_fa = ctx.rng.false_plots.uniform(5.0, max_clutter_h, size=k_fa)
                    x_fa = radar_pos[0] + r_fa * np.cos(az_fa)
                    y_fa = radar_pos[1] + r_fa * np.sin(az_fa)
                    z_ground_fa = _terrain_elevation_batch(terrain, x_fa, y_fa)
                    z_fa = z_ground_fa + h_fa
                    dz_fa = z_fa - radar_pos[2]
                    el_fa = np.arctan2(dz_fa, np.maximum(r_fa, 1.0))
                    r_3d_fa = np.hypot(r_fa, dz_fa)
                    vr_fa = ctx.rng.false_plots.normal(0.0, self.sigma_vr_mps, size=k_fa)

                    for i in range(k_fa):
                        pos_enu_fa = np.array([x_fa[i], y_fa[i], z_fa[i]], dtype=np.float64)
                        ctx.plots.radar_plots.append(
                            RadarPlot(
                                t=ctx.t,
                                sensor_slot=rsite.slot,
                                sensor_pos=radar_pos,
                                range_m=float(r_3d_fa[i]),
                                az_rad=float(wrap_pi(float(az_fa[i]))),
                                el_rad=float(el_fa[i]),
                                vr_mps=float(vr_fa[i]),
                                sigma_r_m=float(cfg.sigma_r_m),
                                sigma_az_rad=float(cfg.sigma_az_rad),
                                sigma_el_rad=float(cfg.sigma_el_rad),
                                pos_enu=pos_enu_fa,
                                snr=1.0,
                                rcs_est_m2=0.0,
                                is_false_plot=True,
                                true_slot=-1,
                            )
                        )
                        ctx.events.emit(
                            EventType.FALSE_PLOT,
                            t=ctx.t,
                            tick=tick,
                            slot=rsite.slot,
                            range_m=float(r_3d_fa[i]),
                        )

        # Commit RWR updates across all Red active slots
        if red_idx.size > 0:
            state.rwr_state[red_idx] = new_rwr_state
            state.rwr_bearing_rad[red_idx] = new_rwr_bearing
            for i, slot in enumerate(red_idx):
                if (
                    new_rwr_state[i] == int(RwrState.TRACK_LOCK)
                    and prev_rwr_state[i] != int(RwrState.TRACK_LOCK)
                ):
                    ctx.events.emit(
                        EventType.RWR_LOCK,
                        t=ctx.t,
                        tick=tick,
                        slot=int(slot),
                        other=int(lock_sources[i]),
                    )
