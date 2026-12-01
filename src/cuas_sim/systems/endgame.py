"""Continuous swept-segment CPA endgame and Hopkinson-Cranz blast damage (SPEC §5.5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from cuas_sim.core.events import EventType
from cuas_sim.core.state import PlatformType, Team, VulnClass, WorldState

# Notional Hopkinson-Cranz scaled distance Z = R / W^(1/3) [m / kg^(1/3)] probit parameters.
# pk = ndtr((ln(Z_50) - ln(Z)) / sigma_ln_z), strictly decreasing in R, strictly increasing in W.
_HC_PROBIT_PARAMS: dict[str, tuple[float, float]] = {
    "soft_radar_truck": (4.5, 0.45),  # notional
    "medium_vehicle": (3.2, 0.45),  # notional
    "light_launcher": (3.2, 0.45),  # notional
    "shorad_emplacement": (2.6, 0.45),  # notional
    "hardened_command_bunker": (1.2, 0.45),  # notional
}

_VULN_INT_MAP: dict[int, str] = {
    int(VulnClass.NONE): "none",
    int(VulnClass.SOFT_RADAR_TRUCK): "soft_radar_truck",
    int(VulnClass.MEDIUM_VEHICLE): "medium_vehicle",
    int(VulnClass.HARDENED_COMMAND_BUNKER): "hardened_command_bunker",
}

_ROLE_VULN_ALIAS: dict[str, str] = {
    "radar_site": "soft_radar_truck",
    "esm_site": "soft_radar_truck",
    "eoir_site": "soft_radar_truck",
    "jammer_site": "soft_radar_truck",
    "launcher_site": "light_launcher",
    "shorad_site": "shorad_emplacement",
    "command_bunker": "hardened_command_bunker",
    "dal_asset": "medium_vehicle",
}


def swept_segment_cpa(
    p0_a: ArrayLike,
    p1_a: ArrayLike,
    p0_b: ArrayLike,
    p1_b: ArrayLike,
    dt: float = 1.0,
) -> tuple[float, float, float]:
    """Exact continuous swept-segment Closest Point of Approach over s in [0, 1].

    Computes s* = clip(-(dp0 . dv) / ||dv||^2, 0, 1) minimizing ||p_a(s) - p_b(s)||.

    Returns:
        (d_cpa, s_star, rel_speed)
    """
    a0 = np.asarray(p0_a, dtype=np.float64)
    a1 = np.asarray(p1_a, dtype=np.float64)
    b0 = np.asarray(p0_b, dtype=np.float64)
    b1 = np.asarray(p1_b, dtype=np.float64)

    dp0 = a0 - b0
    dv = (a1 - a0) - (b1 - b0)
    dv_sq = float(np.dot(dv, dv))
    if dv_sq <= 1e-18:
        return float(np.linalg.norm(dp0)), 0.0, 0.0

    s_star = float(np.clip(-float(np.dot(dp0, dv)) / dv_sq, 0.0, 1.0))
    d_cpa = float(np.linalg.norm(dp0 + s_star * dv))
    rel_speed = math.sqrt(dv_sq) / max(float(dt), 1e-12)
    return d_cpa, s_star, rel_speed


def swept_segment_cpa_batch(
    p0_a: ArrayLike,
    p1_a: ArrayLike,
    p0_b: ArrayLike,
    p1_b: ArrayLike,
    dt: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized swept-segment CPA for (N, 3) pairs or (N, 1, 3) x (1, M, 3)."""
    a0 = np.asarray(p0_a, dtype=np.float64)
    a1 = np.asarray(p1_a, dtype=np.float64)
    b0 = np.asarray(p0_b, dtype=np.float64)
    b1 = np.asarray(p1_b, dtype=np.float64)

    dp0 = a0 - b0
    dv = (a1 - a0) - (b1 - b0)
    dv_sq = np.sum(dv * dv, axis=-1)
    dot = np.sum(dp0 * dv, axis=-1)

    has_motion = dv_sq > 1e-18
    safe_dv_sq = np.where(has_motion, dv_sq, 1.0)
    s_star = np.where(has_motion, np.clip(-dot / safe_dv_sq, 0.0, 1.0), 0.0)

    closest = dp0 + s_star[..., None] * dv
    d_cpa = np.linalg.norm(closest, axis=-1)
    rel_speed = np.sqrt(dv_sq) / max(float(dt), 1e-12)
    return d_cpa, s_star, rel_speed


def prox_frag_pk(
    d_cpa: float,
    rel_speed: float,
    r_fuze: float,
    in_cone: bool = True,
) -> float:
    """Proximity fragmentation kill/damage probability at CPA (SPEC §5.5).

    Zero outside r_fuze or outside the directional fuze cone; high lethality in the core
    zone and steep decay across the outer zone and high crossing velocities.
    """
    if not in_cone or r_fuze <= 0.0 or d_cpa < 0.0 or d_cpa > r_fuze:
        return 0.0

    u = float(d_cpa) / float(r_fuze)
    p_dist = 0.95 * math.exp(-3.5 * (u ** 2.5))
    v_factor = 1.0 / (1.0 + (max(float(rel_speed), 0.0) / 400.0) ** 2)
    return float(min(1.0, max(0.0, p_dist * v_factor)))


def hopkinson_cranz_pk(
    distance_m: float,
    warhead_mass_kg: float,
    vuln_class: int | str = "soft_radar_truck",
) -> float:
    """Hopkinson-Cranz scaled blast damage probability P_k(Z) via smooth probit (SPEC §5.5).

    Z = R / W^(1/3) [m / kg^(1/3)].
    Strictly decreasing in R, strictly increasing in W, and invariant at equal Z.
    """
    w = float(warhead_mass_kg)
    r = float(distance_m)
    if w <= 0.0 or r < 0.0:
        return 0.0

    if isinstance(vuln_class, int):
        key = _VULN_INT_MAP.get(int(vuln_class), "soft_radar_truck")
    else:
        raw_key = str(vuln_class).strip().lower()
        key = _ROLE_VULN_ALIAS.get(raw_key, raw_key)

    if key == "none":
        return 0.0
    if key not in _HC_PROBIT_PARAMS:
        raise ValueError(f"Unknown Hopkinson-Cranz vuln_class: {vuln_class!r}")

    if r == 0.0:
        return 1.0

    z50, sigma_ln_z = _HC_PROBIT_PARAMS[key]
    z = r / (w ** (1.0 / 3.0))
    probit_arg = (math.log(z50) - math.log(z)) / sigma_ln_z
    return float(ndtr(probit_arg))


def _destroy_slot(state: WorldState, slot: int) -> None:
    state.alive[slot] = False
    state.active[slot] = False
    state.hp[slot] = np.float32(0.0)


def _swept_cpa_scalar(
    ax0: float,
    ay0: float,
    az0: float,
    ax1: float,
    ay1: float,
    az1: float,
    bx0: float,
    by0: float,
    bz0: float,
    bx1: float,
    by1: float,
    bz1: float,
    inv_dt: float,
) -> tuple[float, float, float]:
    dx0 = ax0 - bx0
    dy0 = ay0 - by0
    dz0 = az0 - bz0
    dvx = (ax1 - ax0) - (bx1 - bx0)
    dvy = (ay1 - ay0) - (by1 - by0)
    dvz = (az1 - az0) - (bz1 - bz0)
    dv_sq = dvx * dvx + dvy * dvy + dvz * dvz
    if dv_sq <= 1e-18:
        return math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0), 0.0, 0.0
    s_star = -(dx0 * dvx + dy0 * dvy + dz0 * dvz) / dv_sq
    if s_star < 0.0:
        s_star = 0.0
    elif s_star > 1.0:
        s_star = 1.0
    cx = dx0 + s_star * dvx
    cy = dy0 + s_star * dvy
    cz = dz0 + s_star * dvz
    return math.sqrt(cx * cx + cy * cy + cz * cz), s_star, math.sqrt(dv_sq) * inv_dt


def step_endgame(ctx: Any) -> None:
    """Evaluate 50 Hz swept-segment CPA intersections, warheads, blast damage, and CFIT."""
    state: WorldState = ctx.state
    active_slots = np.flatnonzero(state.allocated & state.alive & state.active).tolist()
    if not active_slots:
        return

    team_arr = state.team
    ptype_arr = state.platform_type
    blue_team = int(Team.BLUE)
    red_team = int(Team.RED)
    int_ptype = int(PlatformType.AIR_INTERCEPTOR)
    static_ptype = int(PlatformType.STATIC_SITE)

    int_slots: list[int] = []
    red_slots: list[int] = []
    blue_sites: list[int] = []
    for s in active_slots:
        t_s = int(team_arr[s])
        if t_s == red_team:
            red_slots.append(s)
        elif t_s == blue_team:
            pt_s = int(ptype_arr[s])
            if pt_s == int_ptype:
                int_slots.append(s)
            elif pt_s == static_ptype:
                blue_sites.append(s)

    if not int_slots and not red_slots:
        return

    dt = float(ctx.compiled.scenario.sim.dt)
    inv_dt = 1.0 / max(dt, 1e-12)
    t = float(ctx.t)
    tick = int(ctx.tick)

    icfg = ctx.compiled.scenario.blue.interceptor
    warhead_mode = str(icfg.warhead_mode)
    is_htk = warhead_mode == "HIT_TO_KILL"
    r_fuze = float(icfg.fuze_radius_m)

    pos_arr = state.pos
    prev_arr = state.prev_pos
    alive_arr = state.alive
    rad_arr = state.bounding_radius_m
    contact_arr = state.terrain_contact

    # 1. Blue interceptors vs. active Red platforms
    if int_slots and red_slots:
        red_kin: list[
            tuple[int, float, float, float, float, float, float, float, float, float, float]
        ] = []
        for rslot in red_slots:
            rx0 = float(prev_arr[rslot, 0])
            ry0 = float(prev_arr[rslot, 1])
            rz0 = float(prev_arr[rslot, 2])
            rx1 = float(pos_arr[rslot, 0])
            ry1 = float(pos_arr[rslot, 1])
            rz1 = float(pos_arr[rslot, 2])
            red_kin.append(
                (
                    rslot,
                    rx0,
                    ry0,
                    rz0,
                    rx1,
                    ry1,
                    rz1,
                    abs(rx1 - rx0),
                    abs(ry1 - ry0),
                    abs(rz1 - rz0),
                    float(rad_arr[rslot]),
                )
            )

        for islot in int_slots:
            if not alive_arr[islot]:
                continue
            ix0 = float(prev_arr[islot, 0])
            iy0 = float(prev_arr[islot, 1])
            iz0 = float(prev_arr[islot, 2])
            ix1 = float(pos_arr[islot, 0])
            iy1 = float(pos_arr[islot, 1])
            iz1 = float(pos_arr[islot, 2])
            idx_abs = abs(ix1 - ix0)
            idy_abs = abs(iy1 - iy0)
            idz_abs = abs(iz1 - iz0)
            vix = ix1 - ix0
            viy = iy1 - iy0
            viz = iz1 - iz0
            vi_norm = math.sqrt(vix * vix + viy * viy + viz * viz)
            ri = float(rad_arr[islot])

            best_s = 2.0
            best_d = float("inf")
            best_rslot = -1
            best_v_rel = 0.0
            best_r_sum = 0.0

            for (
                rslot,
                rx0,
                ry0,
                rz0,
                rx1,
                ry1,
                rz1,
                rdx_abs,
                rdy_abs,
                rdz_abs,
                rr,
            ) in red_kin:
                if not alive_arr[rslot]:
                    continue
                r_sum = ri + rr
                thresh = r_sum if is_htk else (r_sum if r_sum > r_fuze else r_fuze)
                if abs(ix0 - rx0) > thresh + idx_abs + rdx_abs:
                    continue
                if abs(iy0 - ry0) > thresh + idy_abs + rdy_abs:
                    continue
                if abs(iz0 - rz0) > thresh + idz_abs + rdz_abs:
                    continue

                d_val, s_val, v_rel = _swept_cpa_scalar(
                    ix0,
                    iy0,
                    iz0,
                    ix1,
                    iy1,
                    iz1,
                    rx0,
                    ry0,
                    rz0,
                    rx1,
                    ry1,
                    rz1,
                    inv_dt,
                )
                if d_val > thresh:
                    continue

                # Check directional proximity fuze cone (forward hemisphere at CPA)
                # before candidate selection so out-of-cone misses never shadow valid hits.
                if not is_htk and d_val > r_sum and vi_norm > 1e-9 and d_val > 1e-9:
                    vrx = rx1 - rx0
                    vry = ry1 - ry0
                    vrz = rz1 - rz0
                    dx_cpa = (rx0 + s_val * vrx) - (ix0 + s_val * vix)
                    dy_cpa = (ry0 + s_val * vry) - (iy0 + s_val * viy)
                    dz_cpa = (rz0 + s_val * vrz) - (iz0 + s_val * viz)
                    cos_cone = (dx_cpa * vix + dy_cpa * viy + dz_cpa * viz) / (
                        d_val * vi_norm
                    )
                    if cos_cone < -0.25:
                        continue

                if s_val < best_s or (s_val == best_s and d_val < best_d):
                    best_s = s_val
                    best_d = d_val
                    best_rslot = rslot
                    best_v_rel = v_rel
                    best_r_sum = r_sum

            if best_rslot < 0:
                continue

            rslot = best_rslot
            d_val = best_d
            s_val = best_s
            v_rel = best_v_rel
            r_sum = best_r_sum

            if is_htk or d_val <= r_sum:
                _destroy_slot(state, islot)
                _destroy_slot(state, rslot)
                ctx.events.emit(
                    EventType.DIRECT_IMPACT,
                    t=t,
                    tick=tick,
                    slot=islot,
                    other=rslot,
                    d_cpa=d_val,
                    s_star=s_val,
                    rel_speed=v_rel,
                )
                ctx.events.emit(
                    EventType.ENTITY_DESTROYED,
                    t=t,
                    tick=tick,
                    slot=rslot,
                    other=islot,
                    cause="DIRECT_IMPACT",
                )
                ctx.events.emit(
                    EventType.ENTITY_DESTROYED,
                    t=t,
                    tick=tick,
                    slot=islot,
                    other=rslot,
                    cause="DIRECT_IMPACT",
                )
            else:
                pk = prox_frag_pk(d_val, v_rel, r_fuze, in_cone=True)
                _destroy_slot(state, islot)
                ctx.events.emit(
                    EventType.PROX_DETONATE,
                    t=t,
                    tick=tick,
                    slot=islot,
                    other=rslot,
                    d_cpa=d_val,
                    s_star=s_val,
                    rel_speed=v_rel,
                    pk=pk,
                )
                if float(ctx.rng.endgame.random()) < pk:
                    _destroy_slot(state, rslot)
                    ctx.events.emit(
                        EventType.ENTITY_DESTROYED,
                        t=t,
                        tick=tick,
                        slot=rslot,
                        other=islot,
                        cause="PROX_FRAG",
                    )
                elif pk > 0.0:
                    new_hp = max(0.0, float(state.hp[rslot]) - 0.5 * pk)
                    state.hp[rslot] = np.float32(new_hp)
                    if new_hp <= 0.0:
                        _destroy_slot(state, rslot)
                        ctx.events.emit(
                            EventType.ENTITY_DESTROYED,
                            t=t,
                            tick=tick,
                            slot=rslot,
                            other=islot,
                            cause="PROX_FRAG",
                        )
                ctx.events.emit(
                    EventType.ENTITY_DESTROYED,
                    t=t,
                    tick=tick,
                    slot=islot,
                    other=rslot,
                    cause="PROX_DETONATE",
                )

    # 1b. Same-team airborne mid-air collisions (swept-segment CPA)
    fw_ptype = int(PlatformType.AIR_FIXED_WING)
    quad_ptype = int(PlatformType.AIR_QUADCOPTER)
    red_air_slots = [
        s for s in red_slots if alive_arr[s] and int(ptype_arr[s]) in (fw_ptype, quad_ptype)
    ]
    owner_arr = state.owner_slot
    launch_arr = state.launch_time_s
    for check_group, is_int_group in ((red_air_slots, False), (int_slots, True)):
        ng = len(check_group)
        if ng < 2:
            continue
        for i in range(ng):
            a = check_group[i]
            if not alive_arr[a]:
                continue
            ax0, ay0, az0 = float(prev_arr[a, 0]), float(prev_arr[a, 1]), float(prev_arr[a, 2])
            ax1, ay1, az1 = float(pos_arr[a, 0]), float(pos_arr[a, 1]), float(pos_arr[a, 2])
            adx = abs(ax1 - ax0)
            ady = abs(ay1 - ay0)
            adz = abs(az1 - az0)
            ra = float(rad_arr[a])
            for j in range(i + 1, ng):
                b = check_group[j]
                if not alive_arr[b]:
                    continue
                if (
                    is_int_group
                    and int(owner_arr[a]) == int(owner_arr[b])
                    and (
                        t - float(launch_arr[a]) < 0.25
                        or t - float(launch_arr[b]) < 0.25
                    )
                ):
                    continue
                r_sum = ra + float(rad_arr[b])
                bx0, by0, bz0 = float(prev_arr[b, 0]), float(prev_arr[b, 1]), float(prev_arr[b, 2])
                bx1, by1, bz1 = float(pos_arr[b, 0]), float(pos_arr[b, 1]), float(pos_arr[b, 2])
                if abs(ax0 - bx0) > r_sum + adx + abs(bx1 - bx0):
                    continue
                if abs(ay0 - by0) > r_sum + ady + abs(by1 - by0):
                    continue
                if abs(az0 - bz0) > r_sum + adz + abs(bz1 - bz0):
                    continue
                d_val, s_val, v_rel = _swept_cpa_scalar(
                    ax0, ay0, az0, ax1, ay1, az1,
                    bx0, by0, bz0, bx1, by1, bz1,
                    inv_dt,
                )
                if d_val <= r_sum:
                    _destroy_slot(state, a)
                    _destroy_slot(state, b)
                    ctx.events.emit(
                        EventType.DIRECT_IMPACT,
                        t=t,
                        tick=tick,
                        slot=a,
                        other=b,
                        cause="MIDAIR_COLLISION",
                        d_cpa=d_val,
                        s_star=s_val,
                        rel_speed=v_rel,
                    )
                    ctx.events.emit(
                        EventType.ENTITY_DESTROYED,
                        t=t,
                        tick=tick,
                        slot=a,
                        other=b,
                        cause="MIDAIR_COLLISION",
                    )
                    ctx.events.emit(
                        EventType.ENTITY_DESTROYED,
                        t=t,
                        tick=tick,
                        slot=b,
                        other=a,
                        cause="MIDAIR_COLLISION",
                    )
                    break

    # 2. Interceptor terrain contact (CFIT)
    for islot in int_slots:
        if alive_arr[islot] and contact_arr[islot]:
            _destroy_slot(state, islot)
            ctx.events.emit(EventType.CFIT, t=t, tick=tick, slot=islot)
            ctx.events.emit(
                EventType.ENTITY_DESTROYED,
                t=t,
                tick=tick,
                slot=islot,
                cause="CFIT",
            )

    if not red_slots:
        return

    # 3. Red warhead entities vs. Blue STATIC_SITEs & terrain_contact CFIT
    vuln_arr = state.vuln_class
    warhead_arr = state.warhead_mass_kg
    none_vuln = int(VulnClass.NONE)

    site_kin: list[
        tuple[int, float, float, float, float, float, float, float, float, float, float, int]
    ] = []
    for bslot in blue_sites:
        sx0 = float(prev_arr[bslot, 0])
        sy0 = float(prev_arr[bslot, 1])
        sz0 = float(prev_arr[bslot, 2])
        sx1 = float(pos_arr[bslot, 0])
        sy1 = float(pos_arr[bslot, 1])
        sz1 = float(pos_arr[bslot, 2])
        site_kin.append(
            (
                bslot,
                sx0,
                sy0,
                sz0,
                sx1,
                sy1,
                sz1,
                abs(sx1 - sx0),
                abs(sy1 - sy0),
                abs(sz1 - sz0),
                float(rad_arr[bslot]),
                int(vuln_arr[bslot]),
            )
        )

    for rslot in red_slots:
        if not alive_arr[rslot]:
            continue

        w_kg = float(warhead_arr[rslot])
        det_x = 0.0
        det_y = 0.0
        det_z = 0.0
        has_det = False
        primary_site: int | None = None
        impact_dist = float("inf")
        has_contact = bool(contact_arr[rslot])

        if w_kg > 0.0 and site_kin:
            rx0 = float(prev_arr[rslot, 0])
            ry0 = float(prev_arr[rslot, 1])
            rz0 = float(prev_arr[rslot, 2])
            rx1 = float(pos_arr[rslot, 0])
            ry1 = float(pos_arr[rslot, 1])
            rz1 = float(pos_arr[rslot, 2])
            rdx_abs = abs(rx1 - rx0)
            rdy_abs = abs(ry1 - ry0)
            rdz_abs = abs(rz1 - rz0)
            rr = float(rad_arr[rslot])

            best_site_s = 2.0
            for (
                bslot,
                sx0,
                sy0,
                sz0,
                sx1,
                sy1,
                sz1,
                sdx_abs,
                sdy_abs,
                sdz_abs,
                sr,
                _,
            ) in site_kin:
                if not alive_arr[bslot]:
                    continue
                r_hit = rr + sr
                if abs(rx0 - sx0) > r_hit + rdx_abs + sdx_abs:
                    continue
                if abs(ry0 - sy0) > r_hit + rdy_abs + sdy_abs:
                    continue
                if abs(rz0 - sz0) > r_hit + rdz_abs + sdz_abs:
                    continue
                d_s, s_s, _ = _swept_cpa_scalar(
                    rx0,
                    ry0,
                    rz0,
                    rx1,
                    ry1,
                    rz1,
                    sx0,
                    sy0,
                    sz0,
                    sx1,
                    sy1,
                    sz1,
                    inv_dt,
                )
                if d_s <= r_hit and s_s < best_site_s:
                    best_site_s = s_s
                    primary_site = bslot
                    impact_dist = d_s
                    det_x = rx0 + s_s * (rx1 - rx0)
                    det_y = ry0 + s_s * (ry1 - ry0)
                    det_z = rz0 + s_s * (rz1 - rz0)
                    has_det = True

            if not has_det and has_contact:
                w_term = 10.0 * (w_kg ** (1.0 / 3.0))
                best_dist = float("inf")
                best_bslot = -1
                best_thresh = 0.0
                for bslot, _, _, _, sx1, sy1, sz1, _, _, _, sr, _ in site_kin:
                    if not alive_arr[bslot]:
                        continue
                    dx_p = sx1 - rx1
                    dy_p = sy1 - ry1
                    dz_p = sz1 - rz1
                    dist_p = math.sqrt(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p)
                    if dist_p < best_dist:
                        best_dist = dist_p
                        best_bslot = bslot
                        sr_plus = sr + 15.0
                        best_thresh = sr_plus if sr_plus > w_term else w_term
                if best_bslot >= 0 and best_dist <= best_thresh:
                    primary_site = best_bslot
                    impact_dist = best_dist
                    det_x = rx1
                    det_y = ry1
                    det_z = rz1
                    has_det = True

        if has_det:
            _destroy_slot(state, rslot)
            ctx.events.emit(
                EventType.DIRECT_IMPACT,
                t=t,
                tick=tick,
                slot=rslot,
                other=primary_site,
                d_cpa=impact_dist,
                warhead_mass_kg=w_kg,
            )
            ctx.events.emit(
                EventType.ENTITY_DESTROYED,
                t=t,
                tick=tick,
                slot=rslot,
                other=primary_site,
                cause="WARHEAD_DETONATION",
            )
            # Apply Hopkinson-Cranz blast damage across nearby alive Blue sites
            for bslot, _, _, _, _sx1, _sy1, _sz1, _, _, _, sr, vc in site_kin:
                if not alive_arr[bslot]:
                    continue
                if vc == none_vuln:
                    if bslot == primary_site and impact_dist <= float(rad_arr[rslot]) + sr:
                        _destroy_slot(state, bslot)
                        ctx.events.emit(
                            EventType.ENTITY_DESTROYED,
                            t=t,
                            tick=tick,
                            slot=bslot,
                            other=rslot,
                            cause="BLAST",
                            distance_m=impact_dist,
                            pk=1.0,
                        )
                    continue
                dx_b = float(pos_arr[bslot, 0]) - det_x
                dy_b = float(pos_arr[bslot, 1]) - det_y
                dz_b = float(pos_arr[bslot, 2]) - det_z
                dist = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b)
                pk = hopkinson_cranz_pk(dist, w_kg, vc)
                if pk <= 1e-6:
                    continue
                if float(ctx.rng.endgame.random()) < pk:
                    _destroy_slot(state, bslot)
                    ctx.events.emit(
                        EventType.ENTITY_DESTROYED,
                        t=t,
                        tick=tick,
                        slot=bslot,
                        other=rslot,
                        cause="BLAST",
                        distance_m=dist,
                        pk=pk,
                    )
                else:
                    new_hp = max(0.0, float(state.hp[bslot]) - 0.5 * pk)
                    state.hp[bslot] = np.float32(new_hp)
                    if new_hp <= 0.0:
                        _destroy_slot(state, bslot)
                        ctx.events.emit(
                            EventType.ENTITY_DESTROYED,
                            t=t,
                            tick=tick,
                            slot=bslot,
                            other=rslot,
                            cause="BLAST",
                            distance_m=dist,
                            pk=pk,
                        )
        elif has_contact:
            _destroy_slot(state, rslot)
            ctx.events.emit(
                EventType.CFIT,
                t=t,
                tick=tick,
                slot=rslot,
                pos=pos_arr[rslot].tolist(),
            )
            ctx.events.emit(
                EventType.ENTITY_DESTROYED,
                t=t,
                tick=tick,
                slot=rslot,
                cause="CFIT",
            )


class EndgameStage:
    """Canonical Engine stage wrapper around step_endgame and optional ShoradSystem."""

    name: str = "endgame"

    def __init__(self, shorad: Any = None) -> None:
        self._shorad = shorad

    def reset(self, ctx: Any) -> None:
        if self._shorad is not None:
            self._shorad.reset(ctx)

    def step(self, ctx: Any) -> None:
        step_endgame(ctx)
        if self._shorad is not None:
            self._shorad.step_and_resolve(ctx)
