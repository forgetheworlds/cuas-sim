"""MOEs, CER/DAL/leaker/CFIT, CRN CIs, Model Validity Envelope (SPEC §1.2, §6.2, §8.4)."""

from __future__ import annotations

from collections import Counter

import numpy as np

VALIDITY_ENVELOPE = """\
Model Validity Envelope (SPEC §8.4)
-----------------------------------
(1) 3-DOF point-mass + actuator/autopilot lag (no 6-DOF aero / stall / spin).
(2) Analytical 1/R^3 clutter + bounded grazing factor (no coherent two-ray rough-surface multipath).
(3) Analytical EO/IR & passive ESM (no computer-vision / pixel sensing).
(4) Discrete-time 50 Hz swept-segment CPA (no continuous-time event queue).
(5) DEM resolution vs. flight AGL caveat: parametric / 30 m tiles are coarse relative to 20–80 m AGL NOE.

Results are comparative evidence under these sensor, kinematic, and doctrinal assumptions —
not unqualified proof, and not "emergence from physics alone."
"""

# Roles that count as Defended Asset List (DAL) for scoring — not only the hardened bunker.
DAL_ROLES = ()  # filled below after import-safe constants

TERMINAL_ENVELOPE_M = 200.0  # horizontal radius for "terminal attack envelope"


def print_validity_envelope(file=None) -> None:
    print(VALIDITY_ENVELOPE, file=file)


def summarize_events(events: list[dict]) -> dict:
    return dict(Counter(e["type"] for e in events))


def terminal_envelope_hit(strike_pos, asset_pos, radius_m: float = TERMINAL_ENVELOPE_M) -> bool:
    """True if strike is inside the horizontal terminal attack envelope of an asset."""
    sp = np.asarray(strike_pos, float).reshape(-1)[:2]
    ap = np.asarray(asset_pos, float).reshape(-1)[:2]
    return float(np.linalg.norm(sp - ap)) <= float(radius_m)


def dal_asset_indices(state) -> np.ndarray:
    from cuas_sim.core.enums import Role, Team

    roles = {Role.DEFENDED_ASSET, Role.RADAR_SITE, Role.LAUNCHER_SITE}
    return np.flatnonzero(state.allocated & (state.team == Team.BLUE) & np.isin(state.role, list(roles)))


def loss_breakdown(events: list[dict], red_ids: set[int]) -> dict:
    """AAR-style Red loss causes: SHORAD / INTERCEPTOR / CFIT / ENERGY / OTHER."""
    causes = {"SHORAD": 0, "INTERCEPTOR": 0, "CFIT": 0, "ENERGY": 0, "WARHEAD_EXPENDED": 0, "OTHER": 0}
    # Map entity_id -> cause from destroying events
    for e in events:
        eid = e.get("entity_id")
        if eid not in red_ids:
            continue
        typ = e.get("type")
        if typ == "CFIT":
            causes["CFIT"] += 1
        elif typ == "ENTITY_DESTROYED":
            # look backward for cause on same entity
            pass
    # Better: classify from kill events that name red as entity_id
    killed = set()
    for e in events:
        eid = e.get("entity_id")
        if eid not in red_ids or eid in killed:
            continue
        typ = e.get("type")
        if typ == "CFIT":
            causes["CFIT"] += 1
            killed.add(eid)
        elif typ in ("PROX_DETONATE", "DIRECT_IMPACT") and e.get("effector_id") is not None:
            # Blue effector killed red
            causes["INTERCEPTOR"] += 1
            killed.add(eid)
        elif typ == "SHORAD_BURST" and e.get("effector_id") is not None and "pk" in e:
            causes["SHORAD"] += 1
            killed.add(eid)
        elif typ == "ENTITY_DESTROYED" and e.get("effector_id") is None:
            # May be self-warhead expend — counted when we see warhead impact on blue with effector=red
            pass
    for e in events:
        if e.get("type") in ("DIRECT_IMPACT", "PROX_DETONATE") and e.get("effector_id") in red_ids:
            causes["WARHEAD_EXPENDED"] += 1
    return causes


def episode_moes(state, events: list[dict], cfg) -> dict:
    """DAL value destroyed (weighted soft+hard), terminal-envelope leaker, CER, CFIT, loss breakdown."""
    from cuas_sim.core.enums import PlatformType, Role, Team
    from cuas_sim.io.costs import DEFAULT_COSTS

    red_slots = np.flatnonzero(
        state.allocated & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC)
    )
    red_cost = float(np.sum(state.unit_cost[red_slots])) if red_slots.size else 0.0
    strikes = [int(i) for i in red_slots if state.role[i] == Role.STRIKE]

    dal = dal_asset_indices(state)
    if dal.size:
        dmg_frac = 1.0 - np.clip(state.hp[dal], 0, 1)
        dmg_frac = np.maximum(dmg_frac, (~state.alive[dal]).astype(float))
        # Prefer explicit BlueDefenseOrder.dal_weights (by site name → slot order via role)
        dw = {}
        blue = getattr(cfg, "blue", None)
        if blue is not None:
            raw = getattr(blue, "dal_weights", None)
            if isinstance(raw, dict):
                dw = dict(raw)
            elif hasattr(blue, "get"):
                dw = dict(blue.get("dal_weights") or {})
        if dw:
            # Map site-name weights onto DAL slots by role priority radar/launcher/bunker
            role_to_w = {}
            for name, w in dw.items():
                nl = str(name).lower()
                if "radar" in nl:
                    role_to_w[int(Role.RADAR_SITE)] = float(w)
                elif "launch" in nl:
                    role_to_w[int(Role.LAUNCHER_SITE)] = float(w)
                elif "bunker" in nl or "dal" in nl or "defend" in nl:
                    role_to_w[int(Role.DEFENDED_ASSET)] = float(w)
            weights = np.array([role_to_w.get(int(state.role[i]), float(state.unit_cost[i])) for i in dal], float)
        else:
            weights = state.unit_cost[dal].astype(float)
        dal_destroyed = float(np.sum(weights * dmg_frac) / max(float(np.sum(weights)), 1.0))
    else:
        dal_destroyed = 0.0

    # Leaker / penetration: strike entered terminal envelope of any DAL asset during the
    # episode (TERMINAL_ENVELOPE event) OR warhead damaged a DAL asset — NOT mere overflight.
    term_ids = {
        int(e["entity_id"])
        for e in events
        if e.get("type") == "TERMINAL_ENVELOPE" and e.get("entity_id") is not None
    }
    warhead_on_dal = False
    dal_set = set(map(int, dal)) if dal.size else set()
    for e in events:
        if e.get("type") in ("DIRECT_IMPACT", "PROX_DETONATE") and e.get("entity_id") in dal_set:
            if float(e.get("damage", 0) or 0) >= 0.05:
                warhead_on_dal = True
    leaked_strikes = set(i for i in strikes if i in term_ids)
    if dal.size:
        for i in strikes:
            for ai in dal:
                if terminal_envelope_hit(state.pos[i], state.pos[ai], TERMINAL_ENVELOPE_M):
                    leaked_strikes.add(i)
    penetrate = 1.0 if (leaked_strikes or warhead_on_dal or dal_destroyed > 0.05) else 0.0

    ix_expended = int(np.sum((state.platform_type == PlatformType.INTERCEPTOR) & (state.mode != 1)))
    shorad_fires = sum(1 for e in events if e["type"] == "SHORAD_BURST" and "pk" not in e)
    blue_mun_cost = ix_expended * DEFAULT_COSTS["AIR_INTERCEPTOR"] + shorad_fires * DEFAULT_COSTS["SHORAD_BURST"]
    blue_asset_lost = float(
        np.sum(
            state.unit_cost[
                state.allocated
                & (state.team == Team.BLUE)
                & (state.platform_type == PlatformType.STATIC)
                & (~state.alive)
            ]
        )
    )
    cer = (blue_asset_lost + blue_mun_cost) / max(red_cost, 1.0)
    cfit_n = sum(1 for e in events if e["type"] == "CFIT" and e.get("entity_id") in set(map(int, red_slots)))
    cfit_rate = cfit_n / max(len(strikes) if strikes else len(red_slots), 1)
    red_alive = int(np.sum(state.alive[red_slots])) if red_slots.size else 0
    return {
        "dal_value_destroyed": dal_destroyed,
        "leaker_rate": float(penetrate),
        "terminal_envelope_strikes": len(leaked_strikes),
        "warhead_on_dal": bool(warhead_on_dal),
        "cer": cer,
        "cfit_rate": float(cfit_rate),
        "red_alive": red_alive,
        "red_cost": red_cost,
        "blue_munitions_cost": blue_mun_cost,
        "blue_assets_lost_cost": blue_asset_lost,
        "interceptors_expended": ix_expended,
        "shorad_fires": shorad_fires,
        "loss_breakdown": loss_breakdown(events, set(map(int, red_slots))),
        "events": summarize_events(events),
    }


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    from scipy.stats import norm

    z = float(norm.ppf(1 - alpha / 2))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(p), float(max(0.0, centre - half)), float(min(1.0, centre + half))


def mean_ci(xs: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    xs = np.asarray(xs, float)
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = float(xs.mean())
    if n == 1:
        return m, m, m
    from scipy.stats import t as student_t

    se = float(xs.std(ddof=1) / np.sqrt(n))
    half = float(student_t.ppf(1 - alpha / 2, n - 1) * se)
    return m, m - half, m + half


def paired_diff_ci(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), alpha)
