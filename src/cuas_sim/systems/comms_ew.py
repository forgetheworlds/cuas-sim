"""Friis N x N comms adjacency, directional comms/GNSS jammer, and GNSS drift (SPEC §5.3)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cuas_sim.command.schemas import JammerConfig
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import EpisodeContext
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.core.state import MAX_SLOTS, PlatformType, Role, Team
from cuas_sim.terrain.viewshed import los_dda

# Notional RF/EW link-budget constants (SPEC §5.3)
_SPEED_OF_LIGHT_MPS: float = 299_792_458.0
_COMMS_FREQ_HZ: float = 2.4e9  # notional 2.4 GHz tactical C2 datalink
_GNSS_FREQ_HZ: float = 1.57542e9  # notional L1 GNSS frequency
_LAMBDA_COMMS_M: float = _SPEED_OF_LIGHT_MPS / _COMMS_FREQ_HZ
_LAMBDA_GNSS_M: float = _SPEED_OF_LIGHT_MPS / _GNSS_FREQ_HZ
_COMMS_TX_POWER_W: float = 1.0  # notional 30 dBm transceiver
_COMMS_NOISE_FLOOR_W: float = 8.0e-14  # notional -101 dBm noise floor (5 MHz + NF)
_COMMS_SINR_MIN: float = 10.0  # notional 10 dB required link SNR/SINR
_GNSS_EFF_SIGNAL_W: float = 1.0e-12  # notional post-correlator GNSS effective signal


def friis_rx_power_w(
    tx_power_w: float,
    range_m: float | NDArray[np.float64],
    wavelength_m: float = _LAMBDA_COMMS_M,
) -> float | NDArray[np.float64]:
    """Compute free-space Friis received power ``P_tx * (lambda / (4*pi*R))^2``."""
    r_arr = np.maximum(np.asarray(range_m, dtype=np.float64), 1.0)
    fspl_inv = (float(wavelength_m) / (4.0 * math.pi * r_arr)) ** 2
    p_rx = float(tx_power_w) * fspl_inv
    if np.ndim(range_m) == 0:
        return float(p_rx)
    return p_rx


@dataclass(frozen=True)
class _CompiledJammer:
    slot: int
    team: int
    cfg: JammerConfig
    mast_height_m: float
    half_bw_rad: float
    js_threshold_lin: float


class CommsEwSystem:
    """Stage 2: 5 Hz Friis N x N link graph, directional EW jammers, and sqrt(dt) GNSS drift."""

    name: str = "comms_ew"

    def __init__(
        self,
        compiled: CompiledScenario | None = None,
        *,
        enable_friis: bool | None = None,
    ) -> None:
        self._force_friis = enable_friis
        self._dt: float = 0.02
        self._policy_interval: int = 5
        self._comms_interval: int = 10
        self._mobile_slots: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._blue_slots: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._red_slots: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._blue_hub_slots: tuple[int, ...] = ()
        self._relay_slots: set[int] = set()
        self._isr_slots: set[int] = set()
        self._jammers: list[_CompiledJammer] = []
        self._red_gcs_pos: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._friis_enabled: bool = False
        self._static_los_cache: dict[tuple[int, int], bool] = {}

        # Per-episode transition tracking
        self._prev_comms_linked: NDArray[np.bool_] = np.ones(MAX_SLOTS, dtype=np.bool_)
        self._prev_gnss_jammed: NDArray[np.bool_] = np.zeros(MAX_SLOTS, dtype=np.bool_)
        self._comms_jammed_by: NDArray[np.int32] = np.full(MAX_SLOTS, -1, dtype=np.int32)
        self._gnss_jammed_by: NDArray[np.int32] = np.full(MAX_SLOTS, -1, dtype=np.int32)
        self._gnss_drift_rate: NDArray[np.float64] = np.zeros(MAX_SLOTS, dtype=np.float64)

        self._compiled_id: int | None = None
        if compiled is not None:
            self._configure(compiled)

    def _configure(self, compiled: CompiledScenario) -> None:
        sim = compiled.scenario.sim
        self._dt = float(sim.dt)
        self._policy_interval = max(1, round(1.0 / (float(sim.policy_hz) * self._dt)))
        self._comms_interval = max(1, round(1.0 / (5.0 * self._dt)))

        mobile: list[int] = []
        blue_all: list[int] = []
        red_all: list[int] = []
        blue_bunkers: list[int] = []
        blue_sites: list[int] = []
        relays: set[int] = set()
        isr_slots: set[int] = set()
        jammers: list[_CompiledJammer] = []

        for ent in compiled.entities:
            if ent.platform_type != PlatformType.STATIC_SITE:
                mobile.append(ent.slot)
            if ent.team == Team.BLUE:
                blue_all.append(ent.slot)
                if ent.platform_type == PlatformType.STATIC_SITE:
                    blue_sites.append(ent.slot)
                if ent.role == Role.COMMAND_BUNKER:
                    blue_bunkers.append(ent.slot)
            elif ent.team == Team.RED:
                red_all.append(ent.slot)
                if ent.role == Role.ISR:
                    isr_slots.add(ent.slot)

            if ent.role == Role.RELAY:
                relays.add(ent.slot)

            if ent.site_config is not None and ent.site_config.jammer is not None:
                jcfg = ent.site_config.jammer
                if jcfg.enabled:
                    mast = max(
                        float(jcfg.sensor_mast_height_m), float(ent.site_config.mast_height_m)
                    )
                    jammers.append(
                        _CompiledJammer(
                            slot=ent.slot,
                            team=int(ent.team),
                            cfg=jcfg,
                            mast_height_m=mast,
                            half_bw_rad=0.5 * math.radians(float(jcfg.beamwidth_deg)),
                            js_threshold_lin=10.0 ** (float(jcfg.js_threshold_db) / 10.0),
                        )
                    )

        self._mobile_slots = np.asarray(mobile, dtype=np.intp)
        self._blue_slots = np.asarray(blue_all, dtype=np.intp)
        self._red_slots = np.asarray(red_all, dtype=np.intp)
        if blue_bunkers:
            self._blue_hub_slots = tuple(blue_bunkers)
        elif blue_sites:
            # Fallback primary site if no explicit COMMAND_BUNKER exists
            best_site = max(blue_sites, key=lambda s: float(compiled.entities[s].dal_weight))
            self._blue_hub_slots = (best_site,)
        else:
            self._blue_hub_slots = ()
        self._relay_slots = relays
        self._isr_slots = isr_slots
        self._jammers = jammers

        # Virtual Red GCS placed at Red non-relay launch origin furthest from Blue centroid
        terrain = compiled.terrain
        blue_pts = [compiled.entities[s].pos[:2] for s in blue_sites]
        if blue_pts:
            bx = float(np.mean([p[0] for p in blue_pts]))
            by = float(np.mean([p[1] for p in blue_pts]))
        else:
            bx, by = 0.0, 0.0

        red_groups = compiled.scenario.red.groups
        non_relay_groups = [g for g in red_groups if g.role != "RELAY"] or list(red_groups)
        if non_relay_groups:
            anchor = max(
                non_relay_groups,
                key=lambda g: math.hypot(
                    float(g.start_xy_m[0]) - bx, float(g.start_xy_m[1]) - by
                ),
            )
            gx, gy = float(anchor.start_xy_m[0]), float(anchor.start_xy_m[1])
        else:
            gx, gy = -2500.0, 0.0
        gz = (float(terrain.elevation(gx, gy)) if terrain is not None else 0.0) + 20.0
        self._red_gcs_pos = np.array([gx, gy, gz], dtype=np.float64)

        self._friis_enabled = (
            bool(self._force_friis)
            if self._force_friis is not None
            else bool(self._jammers or self._relay_slots)
        )
        self._static_los_cache.clear()
        if self._friis_enabled and terrain is not None and len(blue_sites) > 1:
            pairs_a: list[NDArray[np.float64]] = []
            pairs_b: list[NDArray[np.float64]] = []
            pair_keys: list[tuple[int, int]] = []
            for idx_i in range(len(blue_sites)):
                sa = blue_sites[idx_i]
                ea = compiled.entities[sa]
                mast_a = float(ea.site_config.mast_height_m if ea.site_config else 4.0)
                za = float(terrain.elevation(ea.pos[0], ea.pos[1])) + mast_a
                pa = np.array([ea.pos[0], ea.pos[1], za], dtype=np.float64)
                for idx_j in range(idx_i + 1, len(blue_sites)):
                    sb = blue_sites[idx_j]
                    eb = compiled.entities[sb]
                    mast_b = float(eb.site_config.mast_height_m if eb.site_config else 4.0)
                    zb = float(terrain.elevation(eb.pos[0], eb.pos[1])) + mast_b
                    pb = np.array([eb.pos[0], eb.pos[1], zb], dtype=np.float64)
                    pairs_a.append(pa)
                    pairs_b.append(pb)
                    pair_keys.append((sa, sb))
            if pair_keys:
                vis_arr = np.asarray(
                    los_dda(terrain, np.stack(pairs_a), np.stack(pairs_b), step_m=25.0),
                    dtype=bool,
                )
                for (sa, sb), ok in zip(pair_keys, vis_arr, strict=True):
                    self._static_los_cache[(sa, sb)] = bool(ok)
                    self._static_los_cache[(sb, sa)] = bool(ok)

        self._compiled_id = id(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        """Reset EW state deterministically for a new episode."""
        if self._compiled_id != id(ctx.compiled):
            self._configure(ctx.compiled)
        for s in self._isr_slots:
            if not bool(ctx.state.emitting_rf[s]):
                ctx.state.comms_linked[s] = False
        self._prev_comms_linked[:] = ctx.state.comms_linked
        self._prev_gnss_jammed.fill(False)
        self._comms_jammed_by.fill(-1)
        self._gnss_jammed_by.fill(-1)
        self._gnss_drift_rate.fill(0.0)

    def _check_jammer_los(
        self,
        ctx: EpisodeContext,
        j: _CompiledJammer,
        j_pos: NDArray[np.float64],
        target_pos: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        viewsheds = ctx.compiled.viewsheds
        if viewsheds is not None and hasattr(viewsheds, "grids") and j.slot in viewsheds.grids:
            return np.asarray(
                viewsheds.visible(j.slot, target_pos[:, 0], target_pos[:, 1], target_pos[:, 2]),
                dtype=bool,
            )
        terrain = ctx.compiled.terrain
        if terrain is not None:
            p0 = np.broadcast_to(j_pos, target_pos.shape)
            return np.asarray(los_dda(terrain, p0, target_pos, step_m=25.0), dtype=bool)
        return np.ones(target_pos.shape[0], dtype=bool)

    def _update_gnss_jamming_and_drift(self, ctx: EpisodeContext) -> None:
        state = ctx.state
        mob_all = self._mobile_slots
        if mob_all.size == 0:
            return

        active_mob = mob_all[state.alive[mob_all] & state.active[mob_all]]
        if active_mob.size == 0:
            return

        # 1. Update GNSS jammer exposure when jammers exist
        if self._jammers:
            t_pos = state.pos[active_mob]
            t_teams = state.team[active_mob]
            n_mob = active_mob.size
            jammed_now = np.zeros(n_mob, dtype=bool)
            jam_source = np.full(n_mob, -1, dtype=np.int32)
            max_drift_rate = np.zeros(n_mob, dtype=np.float64)
            total_gnss_jam_w = np.zeros(n_mob, dtype=np.float64)

            # Accumulate jamming power from all active jammers covering each opposing mobile slot
            best_jam_power = np.zeros(n_mob, dtype=np.float64)
            cand_drift_rate = np.zeros(n_mob, dtype=np.float64)
            min_js_lin = np.full(n_mob, np.inf, dtype=np.float64)

            for j in self._jammers:
                if not (state.alive[j.slot] and state.active[j.slot]):
                    continue
                if float(j.cfg.gnss_jam_power_w) <= 0.0:
                    continue
                j_pos = state.pos[j.slot].copy()
                j_pos[2] += j.mast_height_m

                diff = t_pos - j_pos[None, :]
                ranges = np.linalg.norm(diff, axis=1)
                az = np.arctan2(diff[:, 1], diff[:, 0])
                ang_off = np.abs(
                    np.asarray(wrap_pi(az - float(j.cfg.azimuth_rad)), dtype=np.float64)
                )

                in_cone = (
                    (t_teams != j.team)
                    & (ranges > 1e-3)
                    & (ranges <= float(j.cfg.r_max_m))
                    & (ang_off <= j.half_bw_rad + 1e-9)
                )
                if not np.any(in_cone):
                    continue

                cone_idx = np.flatnonzero(in_cone)
                vis = self._check_jammer_los(ctx, j, j_pos, t_pos[cone_idx])
                if not np.any(vis):
                    continue

                hit_idx = cone_idx[vis]
                p_jam = np.asarray(
                    friis_rx_power_w(
                        float(j.cfg.gnss_jam_power_w),
                        ranges[hit_idx],
                        wavelength_m=_LAMBDA_GNSS_M,
                    ),
                    dtype=np.float64,
                )
                total_gnss_jam_w[hit_idx] += p_jam
                min_js_lin[hit_idx] = np.minimum(min_js_lin[hit_idx], j.js_threshold_lin)
                cand_drift_rate[hit_idx] = np.maximum(
                    cand_drift_rate[hit_idx], float(j.cfg.gnss_drift_rate_mps_sqrt)
                )
                better = p_jam > best_jam_power[hit_idx]
                if np.any(better):
                    b_sub = hit_idx[better]
                    best_jam_power[b_sub] = p_jam[better]
                    jam_source[b_sub] = j.slot

            exceeded = (total_gnss_jam_w > 0.0) & (
                (total_gnss_jam_w / _GNSS_EFF_SIGNAL_W) >= min_js_lin
            )
            jammed_now[exceeded] = True
            max_drift_rate[exceeded] = cand_drift_rate[exceeded]

            for local_i, slot_np in enumerate(active_mob):
                slot = int(slot_np)
                was_jammed = bool(self._prev_gnss_jammed[slot])
                now_jammed = bool(jammed_now[local_i])
                state.gnss_jammed[slot] = now_jammed
                self._gnss_jammed_by[slot] = int(jam_source[local_i]) if now_jammed else -1
                self._gnss_drift_rate[slot] = float(max_drift_rate[local_i]) if now_jammed else 0.0

                if now_jammed and not was_jammed:
                    ctx.events.emit(
                        EventType.GNSS_DRIFT_ACTIVE,
                        t=ctx.t,
                        tick=ctx.tick,
                        slot=slot,
                        other=int(jam_source[local_i]),
                    )
                elif was_jammed and not now_jammed:
                    # Reacquire GNSS fix upon leaving jammer footprint
                    state.nav_pos[slot] = state.pos[slot]
                    state.nav_vel[slot] = state.vel[slot]
                self._prev_gnss_jammed[slot] = now_jammed

            # Accumulate 50 Hz sqrt(dt) random-walk drift on GNSS-jammed nav_pos
            jammed_slots = active_mob[state.gnss_jammed[active_mob]]
            if jammed_slots.size > 0:
                sigma_step = self._gnss_drift_rate[jammed_slots] * math.sqrt(self._dt)
                drift_inc = (
                    ctx.rng.gnss_drift.normal(0.0, 1.0, size=(jammed_slots.size, 3))
                    * sigma_step[:, None]
                )
                state.nav_pos[jammed_slots] += drift_inc

        # 2. Nominal GNSS noise for unjammed active mobile entities at policy_interval (10 Hz)
        if ctx.tick % self._policy_interval == 0:
            unjammed_slots = active_mob[~state.gnss_jammed[active_mob]]
            if unjammed_slots.size > 0:
                if not self._friis_enabled:
                    state.comms_linked[unjammed_slots] = True
                pos_noise = ctx.rng.gnss_drift.normal(0.0, 0.35, size=(unjammed_slots.size, 3))
                vel_noise = ctx.rng.gnss_drift.normal(0.0, 0.10, size=(unjammed_slots.size, 3))
                state.nav_pos[unjammed_slots] = state.pos[unjammed_slots] + pos_noise
                state.nav_vel[unjammed_slots] = state.vel[unjammed_slots] + vel_noise

    def _compute_comms_jam_at_nodes(
        self,
        ctx: EpisodeContext,
        node_slots: list[int],
        node_pos: NDArray[np.float64],
        node_team: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32]]:
        n = len(node_slots)
        j_power = np.zeros(n, dtype=np.float64)
        min_js_lin = np.full(n, np.inf, dtype=np.float64)
        best_jslot = np.full(n, -1, dtype=np.int32)
        if not self._jammers or n == 0:
            return j_power, min_js_lin, best_jslot

        state = ctx.state
        best_p = np.zeros(n, dtype=np.float64)
        for j in self._jammers:
            if j.team == node_team:
                continue
            if not (state.alive[j.slot] and state.active[j.slot]):
                continue
            if float(j.cfg.comms_jam_power_w) <= 0.0:
                continue

            j_pos = state.pos[j.slot].copy()
            j_pos[2] += j.mast_height_m
            diff = node_pos - j_pos[None, :]
            ranges = np.linalg.norm(diff, axis=1)
            az = np.arctan2(diff[:, 1], diff[:, 0])
            ang_off = np.abs(np.asarray(wrap_pi(az - float(j.cfg.azimuth_rad)), dtype=np.float64))

            in_cone = (
                (ranges > 1e-3)
                & (ranges <= float(j.cfg.r_max_m))
                & (ang_off <= j.half_bw_rad + 1e-9)
            )
            if not np.any(in_cone):
                continue

            cone_idx = np.flatnonzero(in_cone)
            vis = self._check_jammer_los(ctx, j, j_pos, node_pos[cone_idx])
            if not np.any(vis):
                continue

            hit_idx = cone_idx[vis]
            p_jam = np.asarray(
                friis_rx_power_w(
                    float(j.cfg.comms_jam_power_w),
                    ranges[hit_idx],
                    wavelength_m=_LAMBDA_COMMS_M,
                ),
                dtype=np.float64,
            )
            j_power[hit_idx] += p_jam
            min_js_lin[hit_idx] = np.minimum(min_js_lin[hit_idx], j.js_threshold_lin)
            better = p_jam > best_p[hit_idx]
            if np.any(better):
                b_sub = hit_idx[better]
                best_p[b_sub] = p_jam[better]
                best_jslot[b_sub] = j.slot

        return j_power, min_js_lin, best_jslot

    def _solve_team_friis_graph(
        self,
        ctx: EpisodeContext,
        team: int,
        node_slots: list[int],
        hub_slots: list[int],
        virtual_hub_pos: NDArray[np.float64] | None,
    ) -> None:
        if not node_slots:
            return

        state = ctx.state
        terrain = ctx.compiled.terrain

        # Build coordinate array for all team nodes (+ optional virtual GCS hub at index N)
        n_real = len(node_slots)
        has_virtual = virtual_hub_pos is not None
        n_total = n_real + (1 if has_virtual else 0)

        pos = np.empty((n_total, 3), dtype=np.float64)
        for i, slot in enumerate(node_slots):
            p = state.pos[slot].copy()
            if state.platform_type[slot] == int(PlatformType.STATIC_SITE):
                ent = ctx.compiled.entities[slot]
                mast = float(ent.site_config.mast_height_m) if ent.site_config is not None else 4.0
                p[2] += mast
            pos[i] = p
        if has_virtual and virtual_hub_pos is not None:
            pos[n_real] = virtual_hub_pos

        j_power, min_js_lin, best_jslot = self._compute_comms_jam_at_nodes(
            ctx, node_slots, pos[:n_real], team
        )

        # Pairwise distances & Friis received power across all N x N pairs
        diff = pos[None, :, :] - pos[:, None, :]  # (N_tot, N_tot, 3)
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)

        s_rx = np.asarray(
            friis_rx_power_w(_COMMS_TX_POWER_W, dist, wavelength_m=_LAMBDA_COMMS_M),
            dtype=np.float64,
        )
        np.fill_diagonal(s_rx, 0.0)

        # Evaluate directed link viability (i -> j) before terrain LOS check
        j_at_rx = np.zeros(n_total, dtype=np.float64)
        j_at_rx[:n_real] = j_power
        js_lim = np.full(n_total, np.inf, dtype=np.float64)
        js_lim[:n_real] = min_js_lin

        sinr = s_rx / (_COMMS_NOISE_FLOOR_W + j_at_rx[None, :])
        rf_ok = sinr >= _COMMS_SINR_MIN
        if np.any(j_at_rx > 0.0):
            jam_cut = (j_at_rx[None, :] > 0.0) & (
                (j_at_rx[None, :] / np.maximum(s_rx, 1e-30)) >= js_lim[None, :]
            )
            rf_ok = rf_ok & (~jam_cut)

        # Terrain LOS check only for RF-viable candidate edges (using static cache when available)
        adj = np.zeros((n_total, n_total), dtype=bool)
        cand_i: list[int] = []
        cand_j: list[int] = []
        los_p0: list[NDArray[np.float64]] = []
        los_p1: list[NDArray[np.float64]] = []

        for i in range(n_total):
            for j in range(n_total):
                if i == j or not rf_ok[i, j]:
                    continue
                if i < n_real and j < n_real:
                    cached = self._static_los_cache.get((node_slots[i], node_slots[j]))
                    if cached is not None:
                        adj[i, j] = cached
                        continue
                if terrain is None:
                    adj[i, j] = True
                else:
                    cand_i.append(i)
                    cand_j.append(j)
                    los_p0.append(pos[i])
                    los_p1.append(pos[j])

        if cand_i and terrain is not None:
            vis = np.asarray(
                los_dda(terrain, np.stack(los_p0), np.stack(los_p1), step_m=35.0),
                dtype=bool,
            )
            for idx_e, ok in enumerate(vis):
                adj[cand_i[idx_e], cand_j[idx_e]] = bool(ok)

        # Multi-hop BFS from hubs (hubs and Role.RELAY nodes can forward)
        slot_to_idx = {s: idx for idx, s in enumerate(node_slots)}
        reachable = np.zeros(n_total, dtype=bool)
        queue: deque[int] = deque()

        if has_virtual:
            reachable[n_real] = True
            queue.append(n_real)
        for hs in hub_slots:
            h_idx = slot_to_idx.get(hs)
            if h_idx is not None:
                reachable[h_idx] = True
                queue.append(h_idx)

        can_forward = np.zeros(n_total, dtype=bool)
        if has_virtual:
            can_forward[n_real] = True
        for i, s in enumerate(node_slots):
            if s in hub_slots or (s in self._relay_slots and bool(state.emitting_rf[s])):
                can_forward[i] = True

        while queue:
            u = queue.popleft()
            if not can_forward[u]:
                continue
            nbrs = np.flatnonzero(adj[u] & (~reachable))
            for v in nbrs:
                reachable[v] = True
                if can_forward[v]:
                    queue.append(int(v))

        # Commit comms_linked and emit JAM_LINK_CUT on jammed True -> False transitions
        for i, slot in enumerate(node_slots):
            linked_now = bool(reachable[i])
            if slot in self._isr_slots and not bool(state.emitting_rf[slot]):
                linked_now = False
            was_linked = bool(self._prev_comms_linked[slot])
            state.comms_linked[slot] = linked_now
            if was_linked and not linked_now and j_power[i] > 0.0:
                ctx.events.emit(
                    EventType.JAM_LINK_CUT,
                    t=ctx.t,
                    tick=ctx.tick,
                    slot=int(slot),
                    other=int(best_jslot[i]),
                )
            self._prev_comms_linked[slot] = linked_now

    def step(self, ctx: EpisodeContext) -> None:
        """Advance 5 Hz Friis comms graph, directional jamming, and 50 Hz GNSS drift."""
        # Fast O(1) guard when no jammers/relays are configured (preserves M0 throughput)
        if not self._friis_enabled and not self._jammers:
            if ctx.tick % self._policy_interval != 0 or self._mobile_slots.size == 0:
                return
            state = ctx.state
            mob_idx = self._mobile_slots[
                state.alive[self._mobile_slots]
                & state.active[self._mobile_slots]
                & (~state.gnss_jammed[self._mobile_slots])
            ]
            if mob_idx.size == 0:
                return
            state.comms_linked[mob_idx] = True
            for s in self._isr_slots:
                if not bool(state.emitting_rf[s]):
                    state.comms_linked[s] = False
            pos_noise = ctx.rng.gnss_drift.normal(0.0, 0.35, size=(mob_idx.size, 3))
            vel_noise = ctx.rng.gnss_drift.normal(0.0, 0.10, size=(mob_idx.size, 3))
            state.nav_pos[mob_idx] = state.pos[mob_idx] + pos_noise
            state.nav_vel[mob_idx] = state.vel[mob_idx] + vel_noise
            return

        # 1. 50 Hz GNSS jammer cone/viewshed + sqrt(dt) random walk & 10 Hz nominal noise
        self._update_gnss_jamming_and_drift(ctx)

        # 2. 5 Hz Friis N x N comms adjacency + COMMS_RELAY multi-hop + directional comms jammer
        if not self._friis_enabled or (ctx.tick % self._comms_interval != 0):
            return

        state = ctx.state
        if self._blue_slots.size > 0:
            blue_active = [
                int(s) for s in self._blue_slots if state.alive[s] and state.active[s]
            ]
            blue_hubs = [
                int(s) for s in self._blue_hub_slots if state.alive[s] and state.active[s]
            ]
            self._solve_team_friis_graph(
                ctx,
                team=int(Team.BLUE),
                node_slots=blue_active,
                hub_slots=blue_hubs,
                virtual_hub_pos=None,
            )

        if self._red_slots.size > 0:
            red_active = [
                int(s) for s in self._red_slots if state.alive[s] and state.active[s]
            ]
            self._solve_team_friis_graph(
                ctx,
                team=int(Team.RED),
                node_slots=red_active,
                hub_slots=[],
                virtual_hub_pos=self._red_gcs_pos,
            )


__all__ = [
    "CommsEwSystem",
    "friis_rx_power_w",
]
