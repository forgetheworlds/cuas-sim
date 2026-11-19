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


def print_validity_envelope(file=None) -> None:
    print(VALIDITY_ENVELOPE, file=file)


def summarize_events(events: list[dict]) -> dict:
    return dict(Counter(e["type"] for e in events))


def episode_moes(state, events: list[dict], cfg) -> dict:
    """DAL value destroyed, leaker rate, CER, CFIT rate."""
    from cuas_sim.core.enums import PlatformType, Role, Team
    from cuas_sim.io.costs import DEFAULT_COSTS

    red_slots = np.flatnonzero(state.allocated & (state.team == Team.RED) & (state.platform_type != PlatformType.STATIC))
    red_cost = float(np.sum(state.unit_cost[red_slots])) if red_slots.size else 0.0
    # DAL: defended assets' value fraction destroyed
    dal = np.flatnonzero(state.allocated & (state.team == Team.BLUE) & (state.role == Role.DEFENDED_ASSET))
    if dal.size:
        weights = state.unit_cost[dal]
        lost = weights * (~state.alive[dal]).astype(float)
        # also count HP damage
        dmg = weights * (1.0 - np.clip(state.hp[dal], 0, 1))
        dal_destroyed = float(np.sum(np.maximum(lost, dmg)) / max(float(np.sum(weights)), 1.0))
    else:
        dal_destroyed = 0.0
    # Leaker: red strike that reached near DAL alive or destroyed it
    leakers = 0
    strikes = [i for i in red_slots if state.role[i] in (Role.STRIKE, Role.DECOY, Role.ISR)]
    if dal.size and strikes:
        dal_x = float(np.mean(state.pos[dal, 0]))
        for i in strikes:
            dmin = float(np.min(np.linalg.norm(state.pos[i] - state.pos[dal], axis=1)))
            dxy = float(np.min(np.linalg.norm(state.pos[i, :2] - state.pos[dal, :2], axis=1)))
            if dxy < 200.0 or (state.alive[i] and state.pos[i, 0] > dal_x - 50.0):
                leakers += 1
        penetrate = 1.0 if (leakers > 0 or dal_destroyed > 0.05) else 0.0
    else:
        penetrate = float(leakers > 0)
    # Blue munitions
    ix_expended = int(
        np.sum((state.platform_type == PlatformType.INTERCEPTOR) & (state.mode != 1))  # not STOWED
    )
    shorad_bursts = sum(1 for e in events if e["type"] == "SHORAD_BURST" and "effector_id" not in e)
    # Count SHORAD fire events (site-originated)
    shorad_fires = sum(1 for e in events if e["type"] == "SHORAD_BURST" and e.get("track_id") is not None and "effector_id" not in e)
    if shorad_fires == 0:
        shorad_fires = sum(1 for e in events if e["type"] == "SHORAD_BURST" and "pk" not in e)
    blue_mun_cost = ix_expended * DEFAULT_COSTS["AIR_INTERCEPTOR"] + shorad_fires * DEFAULT_COSTS["SHORAD_BURST"]
    blue_asset_lost = float(
        np.sum(
            state.unit_cost[
                state.allocated & (state.team == Team.BLUE) & (state.platform_type == PlatformType.STATIC) & (~state.alive)
            ]
        )
    )
    cer = (blue_asset_lost + blue_mun_cost) / max(red_cost, 1.0)
    cfit_n = sum(1 for e in events if e["type"] == "CFIT" and e.get("entity_id") in set(map(int, red_slots)))
    cfit_rate = cfit_n / max(len(strikes), 1)
    red_alive = int(np.sum(state.alive[red_slots])) if red_slots.size else 0
    return {
        "dal_value_destroyed": dal_destroyed,
        "leaker_rate": float(penetrate),
        "cer": cer,
        "cfit_rate": float(cfit_rate),
        "red_alive": red_alive,
        "red_cost": red_cost,
        "blue_munitions_cost": blue_mun_cost,
        "blue_assets_lost_cost": blue_asset_lost,
        "interceptors_expended": ix_expended,
        "shorad_fires": shorad_fires,
        "events": summarize_events(events),
    }


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson score 95% CI for a binomial proportion."""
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
    """CRN paired difference mean CI (a - b)."""
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), alpha)
