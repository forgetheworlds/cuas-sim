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


def hopkinson_cranz_damage(Z: float, soft: bool = True, probit: bool = True) -> float:
    """Asset-class damage in [0,1]; soft_radar_truck vs hardened_command_bunker.

    Default uses a logistic/probit-style curve (monotonic decreasing in Z). Binary HP kill
    fallback: damage >= 0.5 -> kill when probit params omitted at call site.
    """
    from scipy.stats import norm

    if soft:
        # soft_radar_truck (engagement-level): ~0.5 at Z≈4 (≈8 m for 8 kg), ~0.9 at Z≈2
        z50, sigma = 4.0, 1.5
    else:
        # hardened_command_bunker — still requires very short R
        z50, sigma = 1.5, 0.8
    if probit:
        # Φ((z50 - Z)/sigma) — higher Z → less damage
        return float(np.clip(norm.cdf((z50 - Z) / sigma), 0.0, 1.0))
    k = 1.2 if soft else 2.0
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
    prox_fuze_m: float = 3.0
    prox_kill_m: float = 2.5
    airburst_cone_m: float = 15.0
    airburst_n_sub: int = 150
    airburst_area_m2: float = 0.2


class EndgameSystem:
    def __init__(self, params: EndgameParams | None = None):
        self.p = params or EndgameParams()
        self._pending_bursts: list[dict] = []

    def reset(self) -> None:
        self._pending_bursts.clear()

    def queue_airbursts(self, bursts: list[dict], t_now: float) -> None:
        """Schedule SHORAD bursts to detonate at t_now + t_tof (evaluated each step)."""
        for b in bursts:
            self._pending_bursts.append({**b, "det_t": t_now + float(b["t_tof"])})

    def _process_airbursts(self, state, events, rng) -> None:
        from cuas_sim.core.enums import Team

        remain = []
        for b in self._pending_bursts:
            if state.t + 1e-12 < b["det_t"]:
                remain.append(b)
                continue
            burst = b["burst_pos"]
            reds = np.flatnonzero(state.allocated & state.alive & (state.team == Team.RED))
            for ri in reds:
                miss = float(np.linalg.norm(state.pos[ri] - burst))
                pk = airburst_pk(miss, b["r_cone"], b["n_sub"], b["a_proj"])
                if pk <= 0.0:
                    continue
                if rng.random() < pk:
                    state.alive[ri] = False
                    state.hp[ri] = 0.0
                    from cuas_sim.core.enums import Mode
                    state.mode[ri] = Mode.DESTROYED
                    events.append(
                        {
                            "t": float(b["det_t"]),
                            "type": "SHORAD_BURST",
                            "entity_id": int(ri),
                            "effector_id": int(b["site_id"]),
                            "miss_m": miss,
                            "pk": pk,
                        }
                    )
                    events.append({"t": float(b["det_t"]), "type": "ENTITY_DESTROYED", "entity_id": int(ri)})
        self._pending_bursts = remain

    def step(self, state, prev_pos, dt: float, events, rng) -> None:
        """Swept CPA endgame.

        Order matters: evaluate Red warheads against Blue assets using the pre-tick alive
        mask BEFORE interceptor kills clear ``alive``. Otherwise a same-tick prox kill
        suppresses legitimate HOB/impact damage (M1 DOE failure mode).
        """
        self._process_airbursts(state, events, rng)
        alive0 = (state.allocated & state.alive).copy()
        reds0 = np.flatnonzero(
            alive0 & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC)
        )
        assets = np.flatnonzero(
            alive0 & (state.team == Team.BLUE) & (state.platform_type == PlatformType.STATIC)
        )
        # --- Red warhead vs Blue assets (Hopkinson-Cranz), using snapshot reds0 ---
        expended = set()
        for ri in reds0:
            if float(state.warhead_mass_kg[ri]) <= 0:
                continue
            best = None  # (d_eff, t_star, ai, d, d_xy)
            for ai in assets:
                if not state.alive[ai]:
                    continue
                t_star, d, pa, pb = swept_cpa(prev_pos[ri], state.vel[ri], prev_pos[ai], state.vel[ai], dt)
                rsum = float(state.bounding_radius_m[ri] + state.bounding_radius_m[ai])
                d_xy = float(np.linalg.norm((pa - pb)[:2]))
                # Terminal HOB gate: horizontal envelope (soft trucks ~120 m, hardened ~60 m)
                # Engagement-level short HOB / kamikaze gate (not a 120 m "near miss" waste)
                hob_xy = 35.0 if int(state.vuln_class[ai]) == 0 else 20.0
                hob_z = 40.0 if int(state.vuln_class[ai]) == 0 else 25.0
                dz = abs(float(pa[2] - pb[2]))
                if d_xy > hob_xy or dz > hob_z:
                    continue
                # Fuse height cap ~5 m AGL-equivalent for C-UAS warheads
                d_eff = float(np.hypot(d_xy, min(dz, 5.0)))
                if best is None or d_eff < best[0]:
                    best = (d_eff, t_star, int(ai), d, d_xy)
            if best is None:
                continue
            d_eff, t_star, ai, d, d_xy = best
            Z = hopkinson_cranz_Z(max(d_eff, 0.1), float(state.warhead_mass_kg[ri]))
            soft = int(state.vuln_class[ai]) == 0
            dmg = hopkinson_cranz_damage(Z, soft=soft)
            rsum = float(state.bounding_radius_m[ri] + state.bounding_radius_m[ai])
            impact = d <= rsum
            # SPEC §5.5: detonate on direct impact or short HOB — do not expend on a
            # glancing ~12 m pass that yields only ~5% soft damage.
            short_hob = d_xy <= 8.0
            meaningful = dmg >= 0.45
            if not (impact or short_hob or meaningful):
                continue
            state.hp[ai] = max(0.0, float(state.hp[ai]) - dmg)
            events.append(
                {
                    "t": float(state.t + t_star),
                    "type": "DIRECT_IMPACT" if d <= float(state.bounding_radius_m[ri] + state.bounding_radius_m[ai]) else "PROX_DETONATE",
                    "entity_id": int(ai),
                    "effector_id": int(ri),
                    "miss_m": d,
                    "miss_xy_m": d_xy,
                    "Z": Z,
                    "damage": dmg,
                }
            )
            if state.hp[ai] <= 0.5:
                state.alive[ai] = False
                state.mode[ai] = Mode.DESTROYED
                events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ai)})
            state.alive[ri] = False
            state.hp[ri] = 0.0
            state.mode[ri] = Mode.DESTROYED
            state.warhead_mass_kg[ri] = 0.0
            expended.add(int(ri))
            events.append({"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)})

        # --- HIT_TO_KILL / PROX_FRAG: interceptor vs remaining red ---
        alive = state.allocated & state.alive
        reds = np.flatnonzero(alive & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC))
        blues_ix = np.flatnonzero(
            alive
            & (state.team == Team.BLUE)
            & (state.platform_type == PlatformType.INTERCEPTOR)
            & (state.mode != Mode.STOWED)
        )
        for bi in blues_ix:
            if not state.alive[bi]:
                continue
            for ri in reds:
                if not state.alive[ri] or int(ri) in expended:
                    continue
                t_star, d, pa, pb = swept_cpa(prev_pos[bi], state.vel[bi], prev_pos[ri], state.vel[ri], dt)
                rsum = float(state.bounding_radius_m[bi] + state.bounding_radius_m[ri])
                if d <= rsum:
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
