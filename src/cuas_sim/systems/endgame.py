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
    prox_fuze_m: float = 6.0  # outer fuze zone (partial damage); lethal core ~prox_kill_m
    prox_kill_m: float = 3.0  # pk = exp(-(d/3)^2): ~0.78 @1.5 m, 0.37 @3 m (SPEC §5.5)
    airburst_cone_m: float = 15.0
    airburst_n_sub: int = 150
    airburst_area_m2: float = 0.2
    strike_hob_fuze_m: float = 4.0  # Red proximity/HOB fuze (armed only in TERMINAL_DIVE)
    blast_z_max: float = 12.0  # beyond this scaled distance blast damage is negligible


def _near(prev_pos, vel, radius, i: int, js: np.ndarray, dt: float, extra_m: float) -> np.ndarray:
    """Conservative broad phase for swept CPA: keep only partners whose CPA over [0, dt] *can* be within
    r_i + r_j + extra_m (triangle-inequality lower bound |r0| - |v_rel| dt).  Pairs dropped here can never
    fuze, so
    the narrow phase (and every event / RNG draw) is unchanged; it only removes per-pair Python overhead."""
    if js.size == 0:
        return js
    r0 = np.sqrt(np.sum((prev_pos[js] - prev_pos[i]) ** 2, axis=1))
    vr = np.sqrt(np.sum((vel[js] - vel[i]) ** 2, axis=1))
    thr = radius[js].astype(float) + float(radius[i]) + extra_m + 1.0
    return js[r0 - vr * dt <= thr]


class EndgameSystem:
    def __init__(self, params: EndgameParams | None = None):
        self.p = params or EndgameParams()
        self._pending_bursts: list[dict] = []
        self.installation = (
            None  # M5: systems.installation.InstallationSystem (structures), set by the engine
        )
        self.inst_rng = None
        self.profiles = None  # M5-scale: ProfileTable (per-slot vulnerable area for calibrated AHEAD bursts)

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
            if reds.size:
                # Vectorised broad phase: Pk == 0 outside the cone radius (conservative margin keeps it exact)
                dv = state.pos[reds] - burst
                reds = reds[np.sqrt(np.sum(dv * dv, axis=1)) <= float(b["r_cone"]) + 1e-3]
            for ri in reds:
                miss = float(np.linalg.norm(state.pos[ri] - burst))
                a_proj = b["a_proj"]
                if a_proj is None:  # calibrated: target's presented vulnerable area
                    P = self.profiles
                    a_proj = float(P.vuln_area_m2[ri]) if (P is not None and P.has[ri]) else 0.2
                pk = airburst_pk(miss, b["r_cone"], b["n_sub"], a_proj)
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

    def _detonate(self, state, ri: int, burst, assets, events, kind: str, t_off: float = 0.0) -> None:
        """Detonate Red warhead ``ri`` at ``burst``; blast every alive Blue static asset in range.

        Hopkinson-Cranz: R = max(|burst - asset| - r_asset, 0.5) m, Z = R / W^(1/3); damage from the
        asset-class probit is applied as an HP decrement (asset destroyed at HP <= 0.5).
        """
        W = float(state.warhead_mass_kg[ri])
        t_ev = float(state.t + t_off)
        self.blast_sites(
            state,
            burst,
            W,
            assets,
            events,
            t_ev,
            effector=int(ri),
            kind=kind,
            shield=self._site_shield(state, burst, assets),
        )
        if self.installation is not None:
            self.installation.apply_blast(np.asarray(burst, float), W, t_ev, int(ri), events, self.inst_rng)
        events.append(
            {
                "t": t_ev,
                "type": "WARHEAD_DETONATION",
                "entity_id": int(ri),
                "kind": kind,
                "pos": [float(x) for x in burst],
            }
        )
        state.warhead_mass_kg[ri] = 0.0
        if state.alive[ri]:
            state.alive[ri] = False
            state.hp[ri] = 0.0
            state.mode[ri] = Mode.DESTROYED
            events.append({"t": t_ev, "type": "ENTITY_DESTROYED", "entity_id": int(ri)})

    SITE_BODY_H_M = 3.0  # nominal vehicle / shelter body height of a Blue static site (for wall shielding)

    def _site_shield(self, state, burst, assets) -> dict | None:
        """M5: shielded height fraction of each Blue static site behind an installation wall / HESCO revetment
        (same blast-shadow model as structures, ``InstallationLayout.wall_shield_top``); None without one."""
        inst = self.installation
        if inst is None or len(assets) == 0 or not len(inst.L.wseg):
            return None
        a = np.asarray(assets, int)
        b = np.asarray(burst, float)
        top = inst.L.wall_shield_top(b, state.pos[a, :2], float(b[2]))
        from cuas_sim.terrain.installation import WALL_TOP_MARGIN_M

        frac = np.where(
            np.isfinite(top),
            np.clip((top + WALL_TOP_MARGIN_M - state.pos[a, 2]) / self.SITE_BODY_H_M, 0.0, 1.0),
            0.0,
        )
        return {int(i): float(f) for i, f in zip(a, frac) if f > 0.0}

    def blast_sites(
        self,
        state,
        burst,
        W: float,
        assets,
        events,
        t_ev: float,
        effector=None,
        kind: str = "BLAST",
        shield: dict | None = None,
    ) -> None:
        """Hopkinson-Cranz blast of charge ``W`` at ``burst`` against alive Blue static sites ``assets``.

        ``shield`` (M5): {slot: shielded height fraction}; that fraction takes Z x ``WALL_Z_FACTOR``."""
        for ai in assets:
            if not state.alive[ai]:
                continue
            dist = float(np.linalg.norm(np.asarray(burst) - state.pos[ai]))
            R = max(dist - float(state.bounding_radius_m[ai]), 0.5)
            Z = hopkinson_cranz_Z(R, W)
            if Z > self.p.blast_z_max:
                continue
            dmg = hopkinson_cranz_damage(Z, soft=int(state.vuln_class[ai]) == 0)
            if shield and int(ai) in shield:
                from cuas_sim.terrain.installation import WALL_Z_FACTOR

                f = shield[int(ai)]
                dmg = (1.0 - f) * dmg + f * hopkinson_cranz_damage(
                    Z * WALL_Z_FACTOR, soft=int(state.vuln_class[ai]) == 0
                )
            state.hp[ai] = max(0.0, float(state.hp[ai]) - dmg)
            ev = {
                "t": t_ev,
                "type": kind,
                "entity_id": int(ai),
                "miss_m": dist,
                "R_m": R,
                "Z": Z,
                "damage": dmg,
            }
            if effector is not None:
                ev = {
                    "t": t_ev,
                    "type": kind,
                    "entity_id": int(ai),
                    "effector_id": int(effector),
                    "miss_m": dist,
                    "R_m": R,
                    "Z": Z,
                    "damage": dmg,
                }
            events.append(ev)
            if state.hp[ai] <= 0.5:
                state.alive[ai] = False
                state.mode[ai] = Mode.DESTROYED
                d = {"t": t_ev, "type": "ENTITY_DESTROYED", "entity_id": int(ai)}
                if effector is not None:
                    d["effector_id"] = int(effector)
                events.append(d)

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
        # --- Red warhead vs Blue assets (Hopkinson-Cranz), using pre-tick snapshot reds0 ---
        expended: set[int] = set()
        # (a) Ground burst: an armed strike that impacted terrain this tick detonates there.
        cfit_now = {int(e["entity_id"]) for e in events if e.get("type") == "CFIT"}
        for ri in np.flatnonzero(state.allocated & (state.team == Team.RED) & (state.warhead_mass_kg > 0)):
            if int(ri) in cfit_now:
                self._detonate(state, int(ri), state.pos[ri].copy(), assets, events, "GROUND_BURST")
                expended.add(int(ri))
        # (b) Contact / proximity (HOB) fuze against Blue static assets via swept CPA.
        # Vectorised broad phase over all (red, asset) pairs with the same conservative bound as ``_near``: a red
        # with no candidate asset and outside the installation bounding box cannot fuze this tick.
        cand_reds = reds0
        if reds0.size and assets.size:
            r0 = np.sqrt(np.sum((prev_pos[reds0][:, None, :] - prev_pos[assets][None, :, :]) ** 2, axis=2))
            vr = np.sqrt(np.sum((state.vel[reds0][:, None, :] - state.vel[assets][None, :, :]) ** 2, axis=2))
            thr = (state.bounding_radius_m[reds0].astype(float)[:, None] + state.bounding_radius_m[assets].astype(float)[None, :]
                   + self.p.strike_hob_fuze_m + 2.0)
            near_any = np.any(r0 - vr * dt <= thr, axis=1)
        else:
            near_any = np.zeros(reds0.size, bool)
        if self.installation is not None and reds0.size:
            x0, x1, y0, y1, ztop = self.installation._bb
            pr = state.pos[reds0]
            near_any |= (pr[:, 0] >= x0 - 1) & (pr[:, 0] <= x1 + 1) & (pr[:, 1] >= y0 - 1) & (pr[:, 1] <= y1 + 1) & (
                pr[:, 2] <= ztop + 1)
        cand_reds = reds0[near_any]
        for ri in cand_reds:
            if int(ri) in expended or float(state.warhead_mass_kg[ri]) <= 0:
                continue
            armed_prox = int(state.mode[ri]) == int(Mode.TERMINAL_DIVE)
            best = None
            for ai in _near(
                prev_pos, state.vel, state.bounding_radius_m, ri, assets, dt, self.p.strike_hob_fuze_m
            ):
                t_star, d, pa, pb = swept_cpa(prev_pos[ri], state.vel[ri], prev_pos[ai], state.vel[ai], dt)
                rsum = float(state.bounding_radius_m[ri] + state.bounding_radius_m[ai])
                fuze = d <= rsum or (armed_prox and d <= rsum + self.p.strike_hob_fuze_m)
                if fuze and (best is None or d < best[1]):
                    best = (t_star, d, pa, int(ai), d <= rsum)
            if best is None and self.installation is not None and self.installation.near_base(state.pos[ri]):
                # M5: contact / HOB fuze on installation structures (box-surface distance at end of tick)
                hob = self.p.strike_hob_fuze_m if armed_prox else 0.0
                fz, _ = self.installation.contact_check(
                    state.pos[ri][None, :], np.array([float(state.bounding_radius_m[ri])]), np.array([hob])
                )
                if fz[0]:
                    self._detonate(state, int(ri), state.pos[ri].copy(), assets, events, "STRUCTURE_IMPACT")
                    expended.add(int(ri))
                continue
            if best is None:
                continue
            t_star, d, pa, ai, contact = best
            self._detonate(
                state,
                int(ri),
                pa,
                assets,
                events,
                "DIRECT_IMPACT" if contact else "PROX_DETONATE",
                t_off=t_star,
            )
            expended.add(int(ri))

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
            for ri in _near(prev_pos, state.vel, state.bounding_radius_m, bi, reds, dt, self.p.prox_fuze_m):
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
                            "killed": True,
                        }
                    )
                    events.append(
                        {"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)}
                    )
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
                                "killed": True,
                            }
                        )
                        events.append(
                            {"t": float(state.t + t_star), "type": "ENTITY_DESTROYED", "entity_id": int(ri)}
                        )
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
                                "killed": False,
                            }
                        )
                    state.alive[bi] = False
                    state.hp[bi] = 0.0
                    state.mode[bi] = Mode.DESTROYED
