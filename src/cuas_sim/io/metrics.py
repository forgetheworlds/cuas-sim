"""MOEs, CER, CRN paired confidence intervals, and logical Parquet hashing (SPEC §6.2, §8.2).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE, Scenario
from cuas_sim.systems.guidance import can_engage

SCIENTIFIC_FRAMING: str = (
    "Comparative evidence under stated notional sensor, kinematic, and doctrinal "
    "assumptions (SPEC §1.2) — not unqualified proof."
)


def wilson_ci(
    successes: int | float,
    n: int,
    z: float = 1.959963984540054,
) -> dict[str, float]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return {"p": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    k = max(0.0, min(float(n), float(successes)))
    nf = float(n)
    p_hat = k / nf
    z2 = z * z
    denom = 1.0 + z2 / nf
    center = (p_hat + z2 / (2.0 * nf)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * nf)) / nf)
    return {
        "p": float(p_hat),
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
        "n": int(n),
    }


def mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute sample mean, std, and two-sided Student-t confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    m = float(np.mean(arr))
    if n == 1:
        return {"mean": m, "std": 0.0, "low": m, "high": m, "n": 1}
    s = float(np.std(arr, ddof=1))
    alpha = 1.0 - float(confidence)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=n - 1))
    half = t_crit * s / math.sqrt(float(n))
    return {
        "mean": m,
        "std": s,
        "low": float(m - half),
        "high": float(m + half),
        "n": n,
    }


def paired_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute paired mean difference (a - b) and two-sided Student-t CI for CRN comparisons."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Paired sequences must have identical shape, got {arr_a.shape} vs {arr_b.shape}"
        )
    diff = arr_a - arr_b
    n = int(diff.size)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_d = float(np.mean(diff))
    if n == 1:
        return (mean_d, mean_d, mean_d)
    sd = float(np.std(diff, ddof=1))
    if sd <= 0.0:
        return (mean_d, mean_d, mean_d)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * float(alpha), df=n - 1))
    half = t_crit * sd / math.sqrt(float(n))
    return (mean_d, float(mean_d - half), float(mean_d + half))


def bootstrap_ci(
    values: Sequence[float],
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Compute sample mean and two-sided percentile bootstrap CI (mean, low, high)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_v = float(np.mean(arr))
    if n == 1 or float(np.std(arr, ddof=0)) <= 0.0:
        return (mean_v, mean_v, mean_v)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(max(1, int(n_resamples)), n))
    boot_means = np.mean(arr[idx], axis=1)
    q_low = 100.0 * (0.5 * float(alpha))
    q_high = 100.0 * (1.0 - 0.5 * float(alpha))
    low, high = np.percentile(boot_means, [q_low, q_high])
    return (mean_v, float(low), float(high))


def compute_episode_metrics(
    scenario: Scenario,
    result: Any,
) -> dict[str, Any]:
    """Compute canonical SPEC §6.2 episode MOEs from an EpisodeResult (no core.state)."""
    raw = dict(getattr(result, "metrics", {}) or {})
    events: list[dict[str, Any]] = list(getattr(result, "events", []) or [])

    if "dal_value_destroyed" in raw and "cer" in raw and "p_penetrate" in raw:
        out = dict(raw)
        out.setdefault("master_seed", int(getattr(result, "master_seed", 0)))
        out.setdefault("ticks", int(getattr(result, "ticks", 0)))
        out.setdefault("t_end", float(getattr(result, "t_end", 0.0)))
        out.setdefault("shorad_bursts", 0)
        out.setdefault("red_killed_by_shorad", 0)
        return out

    # Fallback event-only computation if Engine metrics were not pre-populated
    total_dal = sum(float(s.dal_weight) for s in scenario.blue.sites)
    site_costs = {
        "RADAR_SITE": float(scenario.costs.radar_site),
        "ESM_SITE": float(scenario.costs.esm_site),
        "EOIR_SITE": float(scenario.costs.eoir_site),
        "JAMMER_SITE": float(scenario.costs.jammer_site),
        "LAUNCHER_SITE": float(scenario.costs.launcher_site),
        "SHORAD_SITE": float(scenario.costs.shorad_site),
        "COMMAND_BUNKER": float(scenario.costs.command_bunker),
    }

    red_cost_committed = 0.0
    n_red_total = 0
    n_red_strike = 0
    for grp in scenario.red.groups:
        n_red_total += grp.count
        if grp.role == "STRIKE" or grp.warhead_mass_kg > 0.0:
            n_red_strike += grp.count
        if grp.unit_cost is not None:
            uc = float(grp.unit_cost)
        elif grp.role == "DECOY":
            uc = float(scenario.costs.decoy)
        elif grp.platform == "AIR_QUADCOPTER":
            uc = float(scenario.costs.quadcopter)
        else:
            uc = float(scenario.costs.fixed_wing)
        red_cost_committed += uc * grp.count

    interceptors_launched = sum(1 for ev in events if ev.get("type") == "INTERCEPTOR_LAUNCH")
    shorad_bursts = sum(1 for ev in events if ev.get("type") == "SHORAD_BURST")
    red_cfit = sum(1 for ev in events if ev.get("type") == "CFIT")
    red_killed_by_int = sum(
        1
        for ev in events
        if ev.get("type") == "ENTITY_DESTROYED"
        and ev.get("cause") in {"DIRECT_IMPACT", "PROX_FRAG"}
    )
    red_killed_by_shorad = sum(
        1
        for ev in events
        if ev.get("type") == "ENTITY_DESTROYED" and ev.get("cause") == "SHORAD_BURST"
    )
    red_penetrated = sum(
        1
        for ev in events
        if ev.get("type") == "ENTITY_DESTROYED" and ev.get("cause") == "WARHEAD_DETONATION"
    )
    blue_loss_cost = 0.0
    dal_destroyed_abs = 0.0
    site_idx_map: dict[int, Any] = {}
    slot_cursor = 0
    for site in scenario.blue.sites:
        site_idx_map[slot_cursor] = site
        slot_cursor += 1
        if site.launcher is not None and site.launcher.enabled:
            slot_cursor += site.launcher.ammo
    for ev in events:
        if ev.get("type") == "ENTITY_DESTROYED" and ev.get("cause") == "BLAST":
            bslot = ev.get("slot")
            if bslot in site_idx_map:
                site = site_idx_map[bslot]
                dal_destroyed_abs += float(site.dal_weight)
                blue_loss_cost += site_costs[site.role]

    dal_value_destroyed = dal_destroyed_abs / total_dal if total_dal > 0.0 else 0.0
    blue_munitions_cost = (
        float(interceptors_launched) * float(scenario.blue.interceptor.unit_cost)
        + float(shorad_bursts) * float(scenario.costs.shorad_burst)
    )
    cer = (blue_loss_cost + blue_munitions_cost) / max(red_cost_committed, 1.0)
    p_penetrate = float(red_penetrated) / max(n_red_strike, 1)
    cfit_rate = float(red_cfit) / max(n_red_total, 1)

    return {
        "master_seed": int(getattr(result, "master_seed", 0)),
        "ticks": int(getattr(result, "ticks", 0)),
        "t_end": float(getattr(result, "t_end", 0.0)),
        "dal_value_destroyed": float(min(1.0, max(0.0, dal_value_destroyed))),
        "p_penetrate": float(min(1.0, max(0.0, p_penetrate))),
        "cer": float(cer),
        "cfit_rate": float(min(1.0, max(0.0, cfit_rate))),
        "blue_loss_cost": float(blue_loss_cost),
        "blue_munitions_cost": float(blue_munitions_cost),
        "red_cost_committed": float(red_cost_committed),
        "interceptors_launched": int(interceptors_launched),
        "shorad_bursts": int(shorad_bursts),
        "n_red_total": int(n_red_total),
        "n_red_strike": int(n_red_strike),
        "red_killed_by_interceptor": int(red_killed_by_int),
        "red_killed_by_shorad": int(red_killed_by_shorad),
        "red_cfit": int(red_cfit),
        "red_penetrated": int(red_penetrated),
        "any_penetration": bool(red_penetrated > 0),
    }


def summarize_sweep(episode_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize multi-episode sweep MOEs with 95% confidence intervals (SPEC §8.3)."""
    n = len(episode_metrics)
    dal_vals = [float(m["dal_value_destroyed"]) for m in episode_metrics]
    p_pen_vals = [float(m["p_penetrate"]) for m in episode_metrics]
    cer_vals = [float(m["cer"]) for m in episode_metrics]
    cfit_vals = [float(m["cfit_rate"]) for m in episode_metrics]
    int_vals = [float(m["interceptors_launched"]) for m in episode_metrics]
    shorad_vals = [float(m.get("shorad_bursts", 0)) for m in episode_metrics]
    kill_vals = [float(m.get("red_killed_by_interceptor", 0)) for m in episode_metrics]
    shorad_kill_vals = [float(m.get("red_killed_by_shorad", 0)) for m in episode_metrics]

    tot_strike = sum(int(m.get("n_red_strike", 0)) for m in episode_metrics)
    tot_pen = sum(int(m.get("red_penetrated", 0)) for m in episode_metrics)
    ep_pen = sum(1 for m in episode_metrics if bool(m.get("any_penetration", False)))
    tot_red = sum(int(m.get("n_red_total", 0)) for m in episode_metrics)
    tot_cfit = sum(int(m.get("red_cfit", 0)) for m in episode_metrics)

    return {
        "n_episodes": n,
        "scientific_framing": SCIENTIFIC_FRAMING,
        "dal_value_destroyed": mean_ci(dal_vals),
        "p_penetrate_mean": mean_ci(p_pen_vals),
        "p_penetrate_wilson": wilson_ci(tot_pen, tot_strike),
        "episode_penetration_rate_wilson": wilson_ci(ep_pen, n),
        "cer": mean_ci(cer_vals),
        "cfit_rate_mean": mean_ci(cfit_vals),
        "cfit_rate_wilson": wilson_ci(tot_cfit, tot_red),
        "interceptors_launched": mean_ci(int_vals),
        "shorad_bursts": mean_ci(shorad_vals),
        "red_killed_by_interceptor": mean_ci(kill_vals),
        "red_killed_by_shorad": mean_ci(shorad_kill_vals),
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }


def logical_hash(run_dir: Path | str) -> str:
    """Compute a deterministic SHA-256 hash over logical Parquet values and sorted events.

    Never hashes raw Parquet container bytes (which embed timestamps/writer metadata).
    """
    rdir = Path(run_dir)
    hasher = hashlib.sha256()

    frames_path = rdir / "frames.parquet"
    if frames_path.exists():
        ftable = pq.read_table(frames_path)
        fnames = list(ftable.column_names)
        fcols = {name: ftable[name].to_numpy(zero_copy_only=False) for name in fnames}
        if ftable.num_rows > 0:
            order = np.lexsort((fcols["entity_id"], fcols["t"]))
        else:
            order = np.zeros(0, dtype=np.intp)
        hasher.update(b"FRAMES\n")
        for name in fnames:
            arr = np.ascontiguousarray(fcols[name][order])
            hasher.update(f"{name}:{arr.dtype.str}:{arr.shape}\n".encode("ascii"))
            hasher.update(arr.tobytes())

    tracks_path = rdir / "tracks.parquet"
    if tracks_path.exists():
        ttable = pq.read_table(tracks_path)
        tnames = list(ttable.column_names)
        tcols = {name: ttable[name].to_numpy(zero_copy_only=False) for name in tnames}
        if ttable.num_rows > 0:
            order = np.lexsort((tcols["track_id"], tcols["t"]))
        else:
            order = np.zeros(0, dtype=np.intp)
        hasher.update(b"TRACKS\n")
        for name in tnames:
            arr = np.ascontiguousarray(tcols[name][order])
            hasher.update(f"{name}:{arr.dtype.str}:{arr.shape}\n".encode("ascii"))
            hasher.update(arr.tobytes())

    events_path = rdir / "events.jsonl"
    if events_path.exists():
        raw_events: list[dict[str, Any]] = []
        with events_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    raw_events.append(json.loads(s))
        canonical_lines: list[tuple[int, str, int, int, str]] = []
        for ev in raw_events:
            canon = json.dumps(ev, sort_keys=True, separators=(",", ":"))
            slot_val = -1 if ev.get("slot") is None else int(ev["slot"])
            other_val = -1 if ev.get("other") is None else int(ev["other"])
            canonical_lines.append(
                (int(ev.get("tick", 0)), str(ev.get("type", "")), slot_val, other_val, canon)
            )
        canonical_lines.sort()
        hasher.update(b"EVENTS\n")
        for _, _, _, _, canon in canonical_lines:
            hasher.update(canon.encode("utf-8"))
            hasher.update(b"\n")

    return hasher.hexdigest()


__all__ = [
    "MODEL_VALIDITY_ENVELOPE",
    "SCIENTIFIC_FRAMING",
    "bootstrap_ci",
    "can_engage",
    "compute_episode_metrics",
    "logical_hash",
    "mean_ci",
    "paired_diff_ci",
    "summarize_sweep",
    "wilson_ci",
]
