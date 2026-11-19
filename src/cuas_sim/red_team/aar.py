"""Kill-chain After-Action Report compiler (SPEC §6.4 / §7.2).

Compresses one episode (events + final WorldState) into a compact causal JSON for strategy agents.
Raw trajectories are never included.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from cuas_sim.core.enums import Role, Team
from cuas_sim.io.metrics import LOSS_CAUSES, episode_moes, red_score

ROLE_NAMES = {
    int(Role.RADAR_SITE): "radar",
    int(Role.LAUNCHER_SITE): "launcher",
    int(Role.DEFENDED_ASSET): "bunker",
    int(Role.SHORAD_SITE): "shorad",
    int(Role.ESM_SITE): "esm",
    int(Role.EO_IR_SITE): "eo_ir",
    int(Role.JAMMER_SITE): "jammer",
    int(Role.INTERCEPTOR): "interceptor",
}
RED_ROLE = {int(Role.STRIKE): "strike", int(Role.DECOY): "decoy", int(Role.ISR): "isr"}


def score_from_metrics(m: dict) -> float:
    return red_score(m)


def compile_aar(result, cfg) -> dict[str, Any]:
    st = result.state
    events = result.events
    m = result.metrics if getattr(result, "metrics", None) else episode_moes(st, events, cfg)
    reds = [int(i) for i in np.flatnonzero(st.allocated & (st.team == Team.RED))]
    red_set = set(reds)

    first_detect: dict[int, dict] = {}
    first_engage: dict[int, float] = {}
    fate: dict[int, str] = {}
    t_term: dict[int, float] = {}
    for e in events:
        typ, eid = e.get("type"), e.get("entity_id")
        if typ in ("DETECT", "ESM_BEARING") and eid in red_set and eid not in first_detect:
            sid = e.get("sensor_id")
            sensor = (
                ROLE_NAMES.get(int(st.role[sid]), "sensor") if sid is not None else e.get("modality", "?")
            )
            first_detect[eid] = {
                "t": round(float(e["t"]), 2),
                "sensor": "esm" if typ == "ESM_BEARING" else sensor,
            }
        if typ == "TERMINAL_ENVELOPE" and eid in red_set:
            t_term.setdefault(eid, float(e["t"]))
    # engagement time per Red entity: interceptor kill/fuze or SHORAD burst naming it
    for e in events:
        eid = e.get("entity_id")
        if (
            eid in red_set
            and e.get("type") in ("PROX_DETONATE", "DIRECT_IMPACT", "SHORAD_BURST")
            and "damage" not in e
        ):
            first_engage.setdefault(eid, float(e["t"]))
    margins = [first_engage[i] - first_detect[i]["t"] for i in first_engage if i in first_detect]

    lb = m.get("loss_breakdown") or {}
    per_platform = []
    diving = {int(e["entity_id"]) for e in events if e.get("type") == "TERMINAL_DIVE"}
    for i in reds:
        cause = "SURVIVED" if st.alive[i] else "UNKNOWN"
        for e in events:
            if e.get("entity_id") != i:
                continue
            typ = e.get("type")
            if typ == "SHORAD_BURST" and "pk" in e:
                cause = "SHORAD"
                break
            if (
                typ in ("PROX_DETONATE", "DIRECT_IMPACT")
                and "damage" not in e
                and e.get("killed", typ == "DIRECT_IMPACT")
            ):
                cause = "INTERCEPTOR"
                break
            if typ == "CFIT":
                cause = "WARHEAD_EXPENDED" if i in diving else "CFIT"
                break
            if typ == "ENERGY_DEPLETED":
                cause = "ENERGY"
                break
            if typ == "WARHEAD_DETONATION":
                cause = "WARHEAD_EXPENDED"
                break
        fate[i] = cause
        per_platform.append(
            {
                "slot": i,
                "role": RED_ROLE.get(int(st.role[i]), "?"),
                "fate": cause,
                "first_detect": first_detect.get(i),
                "reached_envelope_t": round(t_term[i], 2) if i in t_term else None,
                "terminal_dive": i in diving,
                "gnss_drift_m": round(float(np.linalg.norm(st.nav_pos[i] - st.pos[i])), 1)
                if st.gnss_jammed[i]
                else 0.0,
            }
        )

    dal_hits = defaultdict(float)
    for e in events:
        if e.get("type") in ("DIRECT_IMPACT", "PROX_DETONATE", "GROUND_BURST") and "damage" in e:
            dal_hits[ROLE_NAMES.get(int(st.role[e["entity_id"]]), "site")] += float(e["damage"])

    comms = float(np.mean(st.comms_linked[reds])) if reds else 1.0
    jam_cut = sum(1 for e in events if e.get("type") == "JAM_LINK_CUT")
    gnss = [p["gnss_drift_m"] for p in per_platform if p["gnss_drift_m"] > 0]
    return {
        "scenario": getattr(cfg, "name", "unknown"),
        "seed": int(getattr(cfg, "master_seed", 0)),
        "metrics": {
            "red_score": red_score(m),
            "dal_value_destroyed": float(m.get("dal_value_destroyed", 0.0)),
            "leaker_rate": float(m.get("leaker_rate", 0.0)),
            "strike_leak_frac": float(m.get("strike_leak_frac", 0.0)),
            "cer": float(m.get("cer", 0.0)),
            "cfit_rate": float(m.get("cfit_rate", 0.0)),
            "warhead_on_dal": bool(m.get("warhead_on_dal", False)),
        },
        "loss_breakdown": {k: int(lb.get(k, 0)) for k in LOSS_CAUSES},
        "platforms": per_platform,
        "damage_by_site_role": {k: round(v, 3) for k, v in dal_hits.items()},
        "blue_expenditure": {
            "interceptors_expended": int(m.get("interceptors_expended", 0)),
            "shorad_bursts": int(m.get("shorad_fires", 0)),
            "munitions_cost": float(m.get("blue_munitions_cost", 0.0)),
        },
        "unmask_to_engage_margin_s": {
            "mean": float(np.mean(margins)) if margins else None,
            "n": len(margins),
        },
        "comms_uptime_frac": comms,
        "jam_link_cuts": jam_cut,
        "gnss_drift_m": {
            "mean": float(np.mean(gnss)) if gnss else 0.0,
            "max": float(np.max(gnss)) if gnss else 0.0,
            "n_jammed": len(gnss),
        },
    }


def aggregate_aars(aars: list[dict]) -> dict:
    """Roll up episode AARs for one candidate on one suite (what the strategy agent reads)."""
    if not aars:
        return {}
    loss = defaultdict(int)
    loss_by_role: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    detect_sensor = defaultdict(int)
    for a in aars:
        for k, v in (a.get("loss_breakdown") or {}).items():
            loss[k] += int(v)
        for p in a.get("platforms", []):
            loss_by_role[p["role"]][p["fate"]] += 1
            if p.get("first_detect"):
                detect_sensor[p["first_detect"]["sensor"]] += 1
    n_plat = max(sum(loss.values()), 1)
    dmg = defaultdict(float)
    for a in aars:
        for k, v in a.get("damage_by_site_role", {}).items():
            dmg[k] += v / len(aars)
    margins = [
        a["unmask_to_engage_margin_s"]["mean"]
        for a in aars
        if a["unmask_to_engage_margin_s"]["mean"] is not None
    ]
    M = lambda k: float(np.mean([a["metrics"][k] for a in aars]))  # noqa: E731
    return {
        "n": len(aars),
        "score_mean": M("red_score"),
        "dal_mean": M("dal_value_destroyed"),
        "leaker_mean": M("leaker_rate"),
        "strike_leak_frac_mean": M("strike_leak_frac"),
        "cfit_mean": M("cfit_rate"),
        "loss_breakdown": dict(loss),
        "loss_frac": {k: v / n_plat for k, v in loss.items()},
        "loss_by_role": {r: dict(v) for r, v in loss_by_role.items()},
        "first_detecting_sensor": dict(detect_sensor),
        "mean_damage_by_site_role": {k: round(v, 3) for k, v in dmg.items()},
        "unmask_to_engage_margin_s": float(np.mean(margins)) if margins else None,
        "interceptors_expended_mean": float(
            np.mean([a["blue_expenditure"]["interceptors_expended"] for a in aars])
        ),
        "shorad_bursts_mean": float(np.mean([a["blue_expenditure"]["shorad_bursts"] for a in aars])),
        "comms_uptime_mean": float(np.mean([a["comms_uptime_frac"] for a in aars])),
        "gnss_drift_max_m": float(np.max([a["gnss_drift_m"]["max"] for a in aars])),
    }
