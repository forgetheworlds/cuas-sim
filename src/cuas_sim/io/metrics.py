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

TERMINAL_ENVELOPE_M = (
    200.0  # horizontal radius of the "terminal attack envelope" (see systems/red_terminal.py)
)

LOSS_CAUSES = ("SHORAD", "INTERCEPTOR", "CFIT", "ENERGY", "WARHEAD_EXPENDED", "SURVIVED")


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
    """Blue static sites carrying a Defended-Asset-List weight (radar, launcher, bunker, ...)."""
    from cuas_sim.core.enums import Team

    return np.flatnonzero(state.allocated & (state.team == Team.BLUE) & (state.dal_weight > 0))


def loss_breakdown(events: list[dict], red_ids: set[int], alive_ids: set[int] | None = None) -> dict:
    """Per-Red-platform fate (first terminal cause), SPEC §6.4 AAR categories.

    SHORAD (airburst kill) / INTERCEPTOR (hit-to-kill or prox-frag kill) / CFIT (terrain impact
    *not* during a committed terminal dive) / ENERGY (battery/fuel exhausted) /
    WARHEAD_EXPENDED (fuzed on or dived into a Blue asset) / SURVIVED (alive at horizon).
    """
    causes = dict.fromkeys(LOSS_CAUSES, 0)
    fate: dict[int, str] = {}
    diving: set[int] = set()
    for e in events:
        eid = e.get("entity_id")
        typ = e.get("type")
        if typ == "TERMINAL_DIVE":
            diving.add(int(eid))
        if eid not in red_ids or eid in fate:
            continue
        if typ == "SHORAD_BURST" and "pk" in e:
            fate[eid] = "SHORAD"
        elif typ in ("PROX_DETONATE", "DIRECT_IMPACT") and "damage" not in e:
            # Blue interceptor event naming a Red entity; prox-frag outer-zone misses don't kill
            if e.get("killed", typ == "DIRECT_IMPACT"):
                fate[eid] = "INTERCEPTOR"
        elif typ == "CFIT":
            fate[eid] = "WARHEAD_EXPENDED" if eid in diving else "CFIT"
        elif typ == "ENERGY_DEPLETED":
            fate[eid] = "ENERGY"
        elif typ == "WARHEAD_DETONATION":
            fate[eid] = "WARHEAD_EXPENDED"
    for rid in red_ids:
        if rid in fate:
            causes[fate[rid]] += 1
        elif alive_ids is not None and rid in alive_ids:
            causes["SURVIVED"] += 1
    return causes


def _sites_cost(state, mask) -> float:
    return float(np.sum(state.unit_cost[mask]))


def episode_moes(state, events: list[dict], cfg, installation=None) -> dict:
    """DAL value destroyed (DAL-weighted), terminal-envelope leaker, CER, CFIT, loss breakdown.

    M5: with an ``installation`` (systems.installation.InstallationSystem) the DAL is the union of the
    weighted Blue
    static sites and the weighted structures, normalised by the total weight; structure losses enter CER.
    """
    from cuas_sim.core.enums import PlatformType, Role, Team
    from cuas_sim.io.costs import DEFAULT_COSTS

    red_slots = np.flatnonzero(
        state.allocated & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC)
    )
    red_ids = set(map(int, red_slots))
    red_cost = float(np.sum(state.unit_cost[red_slots])) if red_slots.size else 0.0
    strikes = [int(i) for i in red_slots if state.role[i] == Role.STRIKE]

    dal = dal_asset_indices(state)
    per_asset = {}
    if dal.size:
        dmg_frac = 1.0 - np.clip(state.hp[dal], 0, 1)
        dmg_frac = np.maximum(dmg_frac, (~state.alive[dal]).astype(float))
        w = state.dal_weight[dal].astype(float)
        dal_destroyed = float(np.sum(w * dmg_frac) / max(float(np.sum(w)), 1e-9))
        for k, i in enumerate(dal):
            per_asset[int(i)] = {
                "role": int(state.role[i]),
                "weight": float(w[k]),
                "damage": float(dmg_frac[k]),
            }
    else:
        dal_destroyed = 0.0
    dal_sites = dal_destroyed  # Blue static DAL slots only: comparable with / without an installation
    inst_summary = None
    if installation is not None:
        sw = installation.L.weight
        sd = installation.damage_frac()
        w_slots = float(np.sum(state.dal_weight[dal])) if dal.size else 0.0
        num = (dal_destroyed * w_slots) + float(np.sum(sw * sd))
        dal_destroyed = float(num / max(w_slots + float(np.sum(sw)), 1e-9))
        inst_summary = installation.summary()

    # Leaker / penetration (SPEC §6.2): a Red STRIKE platform reached the terminal attack envelope
    # of a DAL asset (TERMINAL_ENVELOPE event, emitted only while alive) or its warhead damaged a
    # DAL asset.  Mere overflight of an easting is NOT a leak.
    term_ids = {int(e["entity_id"]) for e in events if e.get("type") == "TERMINAL_ENVELOPE"}
    dal_set = set(map(int, dal)) if dal.size else set()
    warhead_on_dal = any(
        e.get("type") in ("DIRECT_IMPACT", "PROX_DETONATE", "GROUND_BURST", "STRUCTURE_IMPACT")
        and e.get("entity_id") in dal_set
        and e.get("effector_id") in red_ids
        and float(e.get("damage", 0) or 0) >= 0.05
        for e in events
    )
    warhead_on_site = warhead_on_dal
    if installation is not None and not warhead_on_dal:
        warhead_on_dal = any(
            e.get("type") == "STRUCTURE_HIT"
            and e.get("effector_id") in red_ids
            and installation.L.weight[int(e["structure_id"])] > 0
            and float(e.get("damage", 0) or 0) >= 0.05
            for e in events
        )
    leaked_strikes = {i for i in strikes if i in term_ids}
    for i in strikes:  # alive at horizon inside the envelope (events may be absent in unit tests)
        if (
            state.alive[i]
            and dal.size
            and any(terminal_envelope_hit(state.pos[i], state.pos[a]) for a in dal)
        ):
            leaked_strikes.add(i)
    penetrate = 1.0 if (leaked_strikes or warhead_on_dal) else 0.0
    # site-only leaker (M5): the envelope / warhead criterion restricted to Blue static DAL slots, so that a
    # base with
    # a 1.7 km installation footprint is not scored as "more leaky" merely for being larger
    if installation is not None:
        site_env = {int(e["entity_id"]) for e in events if e.get("type") == "TERMINAL_ENVELOPE_SITE"}
        leaked_sites = {i for i in strikes if i in site_env}
        for i in strikes:
            if (
                state.alive[i]
                and dal.size
                and any(terminal_envelope_hit(state.pos[i], state.pos[a]) for a in dal)
            ):
                leaked_sites.add(i)
    else:
        leaked_sites = leaked_strikes
    penetrate_sites = 1.0 if (leaked_sites or warhead_on_site) else 0.0

    ix_mask = (state.platform_type == PlatformType.INTERCEPTOR) & state.allocated
    ix_expended = int(np.sum(ix_mask & (state.mode != 1)))  # Mode.STOWED == 1
    shorad_fires = sum(1 for e in events if e["type"] == "SHORAD_BURST" and "pk" not in e)
    blue_mun_cost = (
        ix_expended * DEFAULT_COSTS["AIR_INTERCEPTOR"] + shorad_fires * DEFAULT_COSTS["SHORAD_BURST"]
    )
    blue_asset_lost = _sites_cost(
        state,
        state.allocated
        & (state.team == Team.BLUE)
        & (state.platform_type == PlatformType.STATIC)
        & (~state.alive),
    )
    cer_sites = (blue_asset_lost + blue_mun_cost) / max(red_cost, 1.0)
    if inst_summary is not None:
        blue_asset_lost += inst_summary["structure_cost_lost"]
    scale = {}
    if getattr(cfg, "calibration", None):
        # M5-scale calibrated costing: per-slot interceptor cost, gun cost per *round*, magazine depletion
        from cuas_sim.platforms.profiles import get_calibration

        cal = get_calibration(cfg.calibration)
        rounds = int(sum(int(e.get("rounds", 0)) for e in events if e["type"] == "SHORAD_BURST" and "pk" not in e))
        ix_cost = float(np.sum(state.unit_cost[ix_mask & (state.mode != 1)]))
        blue_mun_cost = ix_cost + rounds * float(cal.shorad.get("round_cost", 0.0))
        n_ix = int(np.sum(ix_mask))
        n_guns = int(np.sum(state.allocated & (state.role == Role.SHORAD_SITE)))
        site_ammo = [s.ammo for s in cfg.blue.sites if s.role == "shorad" and s.ammo is not None]
        if site_ammo:  # defense_scaling ratio mode: per-gun ready rounds (unarmed emplacements carry 0)
            mag = float(max(sum(site_ammo), 1))
        else:
            mag = float(cal.shorad.get("ammo", 1)) * max(n_guns, 1)
        killed = [i for i in red_slots if not state.alive[i]]
        shot = {int(e["entity_id"]) for e in events if e.get("killed") or (e["type"] == "SHORAD_BURST" and "pk" in e)}
        red_killed_cost = float(np.sum(state.unit_cost[[i for i in killed if i in shot]])) if shot else 0.0
        scale = {
            "gun_rounds_fired": rounds,
            "gun_magazine_frac": rounds / mag,
            "interceptor_magazine_frac": ix_expended / max(n_ix, 1),
            "red_shot_down": len(shot & red_ids),
            "red_shot_down_cost": red_killed_cost,
            "blue_cost_per_kill": blue_mun_cost / max(len(shot & red_ids), 1),
            # cost-exchange (munitions only): Blue munitions spent / Red value shot down (<1 favours Blue)
            "munitions_exchange_ratio": blue_mun_cost / max(red_killed_cost, 1.0),
            "n_red": len(red_slots),
        }
    cer = (blue_asset_lost + blue_mun_cost) / max(red_cost, 1.0)
    cfit_n = sum(1 for e in events if e["type"] == "CFIT" and e.get("entity_id") in red_ids)
    alive_ids = {int(i) for i in red_slots if state.alive[i]}
    lb = loss_breakdown(events, red_ids, alive_ids)
    n_air = max(len(red_slots), 1)
    out = {
        "dal_value_destroyed": dal_destroyed,
        "dal_per_asset": per_asset,
        "dal_sites_destroyed": dal_sites,
        "leaker_rate": float(penetrate),
        "leaker_rate_sites": float(penetrate_sites),
        "strike_leak_frac_sites": len(leaked_sites) / max(len(strikes), 1),
        "cer_sites": cer_sites,
        "blue_asset_lost_cost": float(blue_asset_lost),
        "strike_leak_frac": len(leaked_strikes) / max(len(strikes), 1),
        "terminal_envelope_strikes": len(leaked_strikes),
        "warhead_on_dal": bool(warhead_on_dal),
        "cer": cer,
        "cfit_rate": float(lb["CFIT"] / n_air),
        "cfit_events": cfit_n,
        "red_alive": len(alive_ids),
        "red_cost": red_cost,
        "blue_munitions_cost": blue_mun_cost,
        "blue_assets_lost_cost": blue_asset_lost,
        "interceptors_expended": ix_expended,
        "shorad_fires": shorad_fires,
        "loss_breakdown": lb,
        "events": summarize_events(events),
    }
    if inst_summary is not None:
        out["installation"] = inst_summary
    out.update(scale)
    return out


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


def red_score(m: dict) -> float:
    """Single Red objective shared by the M1 DOE tuner, DOE evaluation and the M2 gauntlet.

    score = DAL value destroyed (primary, [0,1]) + 0.25 * fraction of strike platforms that reached
    a terminal attack envelope − 0.10 * CFIT rate.  Higher is better for Red.  (CER is reported but
    deliberately not optimised: it rewards Blue over-expenditure, not mission effect.)
    """
    return float(
        m.get("dal_value_destroyed", 0.0)
        + 0.25 * m.get("strike_leak_frac", m.get("leaker_rate", 0.0))
        - 0.10 * m.get("cfit_rate", 0.0)
    )
