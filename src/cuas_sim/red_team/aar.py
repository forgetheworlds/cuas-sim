"""Kill-chain After-Action Report compiler (SPEC §6.4 / §7.2)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from cuas_sim.io.metrics import episode_moes


def compile_aar(result, cfg) -> dict[str, Any]:
    """Compress episode result into compact causal JSON for strategy agents."""
    state = result.state
    events = result.events
    metrics = result.metrics if getattr(result, "metrics", None) else episode_moes(state, events, cfg)

    first_detect: dict[int, dict] = {}
    for e in events:
        if e.get("type") != "DETECT":
            continue
        eid = e.get("entity_id")
        if eid is None or eid in first_detect:
            continue
        first_detect[int(eid)] = {
            "t": float(e.get("t", 0.0)),
            "sensor": e.get("sensor") or e.get("effector_id") or e.get("site_id"),
        }

    # Unmask-to-intercept: first DETECT → first INTERCEPTOR_LAUNCH / SHORAD on that entity
    margins = []
    launch_by_track: dict[int, float] = {}
    for e in events:
        if e.get("type") == "INTERCEPTOR_LAUNCH":
            tid = e.get("track_id")
            if tid is not None and tid not in launch_by_track:
                launch_by_track[int(tid)] = float(e["t"])
    for eid, det in first_detect.items():
        # Approximate: use any launch after detect
        later = [t for t in launch_by_track.values() if t >= det["t"]]
        if later:
            margins.append(float(min(later) - det["t"]))

    gnss = []
    if hasattr(state, "gnss_jammed"):
        red = np.flatnonzero(state.allocated & (state.team == 1))
        for i in red:
            if bool(state.gnss_jammed[i]):
                drift = float(np.linalg.norm(state.nav_pos[i] - state.pos[i]))
                gnss.append(drift)

    comms_up = 1.0
    if hasattr(state, "comms_linked"):
        red = np.flatnonzero(state.allocated & (state.team == 1))
        if red.size:
            comms_up = float(np.mean(state.comms_linked[red]))

    return {
        "scenario": getattr(cfg, "name", "unknown"),
        "seed": int(getattr(cfg, "master_seed", 0)),
        "metrics": {
            "dal_value_destroyed": float(metrics.get("dal_value_destroyed", 0.0)),
            "leaker_rate": float(metrics.get("leaker_rate", 0.0)),
            "cer": float(metrics.get("cer", 0.0)),
            "cfit_rate": float(metrics.get("cfit_rate", 0.0)),
            "warhead_on_dal": bool(metrics.get("warhead_on_dal", False)),
        },
        "loss_breakdown": dict(metrics.get("loss_breakdown") or {}),
        "blue_expenditure": {
            "interceptors_expended": int(metrics.get("interceptors_expended", 0)),
            "shorad_fires": int(metrics.get("shorad_fires", 0)),
            "munitions_cost": float(metrics.get("blue_munitions_cost", 0.0)),
        },
        "first_detecting_sensor": {str(k): v for k, v in first_detect.items()},
        "unmask_to_intercept_margin_s": {
            "mean": float(np.mean(margins)) if margins else None,
            "n": len(margins),
        },
        "comms_uptime_frac": comms_up,
        "gnss_drift_m": {
            "mean": float(np.mean(gnss)) if gnss else 0.0,
            "max": float(np.max(gnss)) if gnss else 0.0,
            "n_jammed": len(gnss),
        },
        "event_counts": dict(metrics.get("events") or {}),
    }


def aggregate_aars(aars: list[dict]) -> dict:
    """Roll up multiple episode AARs for a candidate generation."""
    if not aars:
        return {}
    loss = defaultdict(int)
    for a in aars:
        for k, v in (a.get("loss_breakdown") or {}).items():
            loss[k] += int(v)
    leaks = [a["metrics"]["leaker_rate"] for a in aars]
    dals = [a["metrics"]["dal_value_destroyed"] for a in aars]
    cfits = [a["metrics"]["cfit_rate"] for a in aars]
    return {
        "n": len(aars),
        "leaker_mean": float(np.mean(leaks)),
        "dal_mean": float(np.mean(dals)),
        "cfit_mean": float(np.mean(cfits)),
        "loss_breakdown": dict(loss),
        "score_mean": float(np.mean([score_from_metrics(a["metrics"]) for a in aars])),
    }


def score_from_metrics(m: dict) -> float:
    return float(
        m.get("leaker_rate", 0.0)
        + 0.75 * m.get("dal_value_destroyed", 0.0)
        - 0.25 * m.get("cfit_rate", 0.0)
        - 0.02 * min(m.get("cer", 0.0), 10.0)
    )
