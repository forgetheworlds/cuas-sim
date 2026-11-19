"""Swept-segment CPA endgame: HIT_TO_KILL, PROX_FRAG, AIRBURST_SUBMUNITION, Hopkinson-Cranz (SPEC §5.5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cuas_sim.core.enums import Mode, PlatformType, Team


def swept_cpa(p0_a, v_a, p0_b, v_b, dt: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Exact continuous CPA over [0, dt] for two constant-velocity segments.

    Returns (t_star in [0,dt], d_cpa, pos_a_at_cpa, pos_b_at_cpa).
    """
    r0 = np.asarray(p0_a, float) - np.asarray(p0_b, float)
    v = np.asarray(v_a, float) - np.asarray(v_b, float)
    vv = float(np.dot(v, v))
    if vv < 1e-12:
        t_star = 0.0
    else:
        t_star = float(np.clip(-np.dot(r0, v) / vv, 0.0, dt))
    pa = np.asarray(p0_a, float) + np.asarray(v_a, float) * t_star
    pb = np.asarray(p0_b, float) + np.asarray(v_b, float) * t_star
    d = float(np.linalg.norm(pa - pb))
    return t_star, d, pa, pb


def hopkinson_cranz_Z(R: float, W_kg: float) -> float:
    return float(R / max(W_kg, 1e-9) ** (1.0 / 3.0))


def hopkinson_cranz_damage(Z: float, soft: bool = True) -> float:
    """Simple logistic damage in [0,1]; soft_radar_truck more fragile than hardened bunker.

    Binary HP kill fallback: damage >= 0.5 -> kill.  Monotonic decreasing in Z.
    """
    if soft:
        # ~P(kill) ~ 0.9 at Z=1, ~0.5 at Z=2.5, ~0.1 at Z=5
        z50, k = 2.5, 1.2
    else:
        z50, k = 1.2, 2.0
    return float(1.0 / (1.0 + np.exp(k * (Z - z50))))


def airburst_lambda(miss_m: float, r_cone: float, n_sub: int, a_proj: float) -> float:
    """Expected fragment hits: uniform areal density inside the forward cone disk."""
    if miss_m > r_cone or r_cone <= 0:
        return 0.0
    area = np.pi * r_cone * r_cone
    rho = n_sub / area
    return float(rho * a_proj)


def airburst_pk(miss_m: float, r_cone: float = 15.0, n_sub: int = 150, a_proj: float = 0.2) -> float:
    lam = airburst_lambda(miss_m, r_cone, n_sub, a_proj)
    return float(1.0 - np.exp(-lam))


def lead_error_from_jink(a_mps2: float, t_tof: float) -> float:
    """Analytic lead miss for constant lateral accel over shell flight time: 0.5 a t^2."""
    return float(0.5 * a_mps2 * t_tof * t_tof)


@dataclass
class EndgameParams:
    prox_fuze_m: float = 2.5
    prox_kill_m: float = 1.5
    airburst_cone_m: float = 15.0
    airburst_n_sub: int = 150
    airburst_area_m2: float = 0.2


class EndgameSystem:
    def __init__(self, params: EndgameParams | None = None):
        self.p = params or EndgameParams()

    def step(self, state, prev_pos, dt: float, events, rng) -> None:
        """Evaluate all interceptor-vs-red and red-warhead-vs-blue-asset pairs via swept CPA."""
        alive = state.allocated & state.alive
        reds = np.flatnonzero(alive & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC))
        blues_ix = np.flatnonzero(
            alive & (state.team == Team.BLUE) & (state.platform_type == PlatformType.INTERCEPTOR)
            & (state.mode != Mode.STOWED)
        )
        # HIT_TO_KILL / PROX_FRAG: interceptor vs red UAV
        for bi in blues_ix:
            for ri in reds:
                t_star, d, pa, pb = swept_cpa(prev_pos[bi], state.vel[bi], prev_pos[ri], state.vel[ri], dt)
                rsum = float(state.bounding_radius_m[bi] + state.bounding_radius_m[ri])
                if d <= rsum:
                    # HIT_TO_KILL
                    state.alive[ri] = False
                    state.hp[ri] = 0.0
                    state.mode[ri] = Mode.DESTROYED
                    state.alive[bi] = False
                    state.hp[bi] = 0.0
                    state.mode[bi] = Mode.DESTROYED
                    events.append(
                        {
                            "t": float(state.t + t_star),
                            "type": "DIRECT_IMPACT",
                            "entity_id": int(ri),
                            "effector_id": int(bi),
                            "miss_m": d,
                        }
                    )
                    events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)})
                    continue
                if d <= self.p.prox_fuze_m and state.warhead_mass_kg[bi] > 0:
                    # PROX_FRAG — lethality falls with miss
                    pk = float(np.exp(-((d / self.p.prox_kill_m) ** 2)))
                    if rng.random() < pk:
                        state.alive[ri] = False
                        state.hp[ri] = 0.0
                        state.mode[ri] = Mode.DESTROYED
                        events.append(
                            {
                                "t": float(state.t + t_star),
                                "type": "PROX_DETONATE",
                                "entity_id": int(ri),
                                "effector_id": int(bi),
                                "miss_m": d,
                                "pk": pk,
                            }
                        )
                        events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)})
                    else:
                        state.hp[ri] = max(0.0, float(state.hp[ri]) - 0.3 * pk)
                        events.append(
                            {
                                "t": float(state.t + t_star),
                                "type": "PROX_DETONATE",
                                "entity_id": int(ri),
                                "effector_id": int(bi),
                                "miss_m": d,
                                "pk": pk,
                            }
                        )
                    state.alive[bi] = False
                    state.hp[bi] = 0.0
                    state.mode[bi] = Mode.DESTROYED

        # Red warhead vs Blue static assets (Hopkinson-Cranz)
        assets = np.flatnonzero(alive & (state.team == Team.BLUE) & (state.platform_type == PlatformType.STATIC))
        for ri in reds:
            if state.warhead_mass_kg[ri] <= 0:
                continue
            for ai in assets:
                t_star, d, pa, pb = swept_cpa(prev_pos[ri], state.vel[ri], prev_pos[ai], state.vel[ai], dt)
                rsum = float(state.bounding_radius_m[ri] + state.bounding_radius_m[ai])
                if d > max(rsum, 30.0):
                    continue
                # Detonate at CPA (impact or HOB)
                Z = hopkinson_cranz_Z(max(d, 0.1), float(state.warhead_mass_kg[ri]))
                soft = state.role[ai] != 12  # DEFENDED_ASSET hardened fallback: role==12 soft? use soft for radar
                # Radar/launcher = soft; defended asset = hardened
                from cuas_sim.core.enums import Role

                soft = state.role[ai] != Role.DEFENDED_ASSET
                dmg = hopkinson_cranz_damage(Z, soft=soft)
                state.hp[ai] = max(0.0, float(state.hp[ai]) - dmg)
                events.append(
                    {
                        "t": float(state.t + t_star),
                        "type": "DIRECT_IMPACT" if d <= rsum else "PROX_DETONATE",
                        "entity_id": int(ai),
                        "effector_id": int(ri),
                        "miss_m": d,
                        "Z": Z,
                        "damage": dmg,
                    }
                )
                if state.hp[ai] <= 0.5:
                    state.alive[ai] = False
                    state.mode[ai] = Mode.DESTROYED
                    events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ai)})
                # Expend the red warhead
                state.alive[ri] = False
                state.hp[ri] = 0.0
                state.mode[ri] = Mode.DESTROYED
                events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)})
                break
