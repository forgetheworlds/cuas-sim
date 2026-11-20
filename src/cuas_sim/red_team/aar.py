"""Structured Kill-Chain After-Action Report (AAR) compiler (SPEC §6.4, §7.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE
from cuas_sim.io.metrics import SCIENTIFIC_FRAMING

_LOSS_CAUSES: tuple[str, ...] = (
    "SHORAD",
    "INTERCEPTOR",
    "CFIT",
    "ENERGY",
    "PENETRATED",
    "SURVIVED",
)

_SENSOR_NAMES: tuple[str, ...] = (
    "RADAR",
    "PASSIVE_ESM",
    "EO_IR",
    "NONE",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else {}


def _load_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                events.append(json.loads(s))
    return events


def _viewshed_visible(
    vs_entry: dict[str, Any] | None,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Evaluate serialized ViewshedSet grid from meta.json for a single site."""
    if not vs_entry or "min_visible_alt" not in vs_entry:
        return np.ones(x.shape[0], dtype=bool)
    grid = np.asarray(vs_entry["min_visible_alt"], dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        return np.ones(x.shape[0], dtype=bool)

    xmin = float(vs_entry.get("xmin", -4000.0))
    ymin = float(vs_entry.get("ymin", -4000.0))
    dx = max(float(vs_entry.get("dx", 25.0)), 1e-6)
    dy = max(float(vs_entry.get("dy", 25.0)), 1e-6)
    nx, ny = grid.shape

    fx = np.clip((x - xmin) / dx, 0.0, float(nx - 1))
    fy = np.clip((y - ymin) / dy, 0.0, float(ny - 1))
    ix = np.clip(np.rint(fx).astype(np.intp), 0, nx - 1)
    iy = np.clip(np.rint(fy).astype(np.intp), 0, ny - 1)
    return z >= grid[ix, iy] - 1e-3


def _build_red_warhead_map(meta: dict[str, Any]) -> dict[int, float]:
    """Map Red entity_id -> warhead_mass_kg using meta.json scenario groups."""
    entities = meta.get("entities", [])
    groups = meta.get("scenario", {}).get("red", {}).get("groups", [])
    group_warhead: dict[str, float] = {
        str(g.get("name", "")): float(g.get("warhead_mass_kg", 0.0)) for g in groups
    }

    out: dict[int, float] = {}
    for ent in entities:
        if ent.get("team") != "RED":
            continue
        eid = int(ent.get("entity_id", ent.get("slot", -1)))
        if eid < 0:
            continue
        name = str(ent.get("name", ""))
        wh = 0.0
        if "warhead_mass_kg" in ent:
            wh = float(ent["warhead_mass_kg"])
        else:
            # Compiled names are formatted as "<group.name>_<idx>"
            for gname, gwh in group_warhead.items():
                if name.startswith(f"{gname}_"):
                    wh = gwh
                    break
            else:
                if ent.get("role") == "STRIKE":
                    wh = 1.0
        out[eid] = wh
    return out


def _estimate_gnss_drift_from_frames(
    t_arr: np.ndarray,
    eid_arr: np.ndarray,
    jammed_arr: np.ndarray,
    alive_arr: np.ndarray,
    red_ids: list[int],
    dt: float,
    drift_rate: float,
) -> tuple[float, float, float, float, float]:
    """Compute mean/max active & end-tick 3D Brownian GNSS drift from jammed durations."""
    if t_arr.size == 0 or not red_ids:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    all_drifts: list[float] = []
    end_drifts: list[float] = []
    jammed_ticks = 0
    total_active_ticks = 0

    coef = math.sqrt(8.0 / math.pi)
    for rid in red_ids:
        mask = (eid_arr == rid) & alive_arr
        if not np.any(mask):
            continue
        t_r = t_arr[mask]
        j_r = jammed_arr[mask]
        order = np.argsort(t_r, kind="mergesort")
        t_r = t_r[order]
        j_r = j_r[order]

        total_active_ticks += int(j_r.size)
        jammed_ticks += int(np.count_nonzero(j_r))

        t_jam = 0.0
        prev_t = float(t_r[0]) if t_r.size > 0 else 0.0
        last_drift = 0.0
        for idx in range(j_r.size):
            cur_t = float(t_r[idx])
            step_dt = dt if idx == 0 else max(dt, cur_t - prev_t)
            prev_t = cur_t
            if bool(j_r[idx]):
                t_jam += step_dt
                d_est = drift_rate * coef * math.sqrt(max(t_jam, 0.0))
            else:
                t_jam = 0.0
                d_est = 0.0
            all_drifts.append(d_est)
            last_drift = d_est
        end_drifts.append(last_drift)

    if not all_drifts:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    jam_frac = float(jammed_ticks / max(total_active_ticks, 1))
    return (
        float(np.mean(all_drifts)),
        float(np.max(all_drifts)),
        float(np.mean(end_drifts)) if end_drifts else 0.0,
        float(np.max(end_drifts)) if end_drifts else 0.0,
        jam_frac,
    )


def compile_aar(
    run_dir: Path | str,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compile a compact Kill-Chain After-Action Report (``aar.json``) from a run bundle.

    Reads ``meta.json``, ``metrics.json``, ``events.jsonl``, ``frames.parquet``, and
    ``tracks.parquet`` without dumping raw 50 Hz trajectory arrays into the JSON output.
    """
    rdir = Path(run_dir)
    meta = _load_json(rdir / "meta.json")
    metrics_doc = _load_json(rdir / "metrics.json")
    ep_metrics = dict(metrics_doc.get("episode", metrics_doc))
    events = _load_events(rdir / "events.jsonl")

    dt = float(meta.get("dt", 0.02))
    entities = list(meta.get("entities", []))
    red_entities = [e for e in entities if e.get("team") == "RED"]
    blue_sites = [
        e for e in entities if e.get("team") == "BLUE" and e.get("platform_type") == "STATIC_SITE"
    ]
    red_ids = [int(e.get("entity_id", e.get("slot", -1))) for e in red_entities]
    red_id_set = set(red_ids)
    red_meta_by_id = {
        int(e.get("entity_id", e.get("slot", -1))): e for e in red_entities
    }
    red_warhead_by_id = _build_red_warhead_map(meta)

    blue_site_xy = np.array(
        [e.get("pos_xy_m", [0.0, 0.0]) for e in blue_sites],
        dtype=np.float64,
    ) if blue_sites else np.zeros((0, 2), dtype=np.float64)

    # Load frames.parquet columns via PyArrow
    frames_path = rdir / "frames.parquet"
    if frames_path.exists():
        ftable = pq.read_table(frames_path)
        f_names = set(ftable.column_names)
        f_t = ftable["t"].to_numpy(zero_copy_only=False) if ftable.num_rows > 0 else np.zeros(0)
        f_eid = (
            ftable["entity_id"].to_numpy(zero_copy_only=False)
            if ftable.num_rows > 0
            else np.zeros(0, dtype=np.int32)
        )
        f_x = ftable["x"].to_numpy(zero_copy_only=False) if ftable.num_rows > 0 else np.zeros(0)
        f_y = ftable["y"].to_numpy(zero_copy_only=False) if ftable.num_rows > 0 else np.zeros(0)
        f_z = ftable["z"].to_numpy(zero_copy_only=False) if ftable.num_rows > 0 else np.zeros(0)
        f_alive = (
            ftable["alive"].to_numpy(zero_copy_only=False)
            if ftable.num_rows > 0
            else np.zeros(0, dtype=bool)
        )
        f_energy = (
            ftable["energy"].to_numpy(zero_copy_only=False)
            if ftable.num_rows > 0
            else np.zeros(0, dtype=np.float32)
        )
        f_comms = (
            ftable["comms_linked"].to_numpy(zero_copy_only=False)
            if ftable.num_rows > 0
            else np.zeros(0, dtype=bool)
        )
        f_jammed = (
            ftable["gnss_jammed"].to_numpy(zero_copy_only=False)
            if ftable.num_rows > 0
            else np.zeros(0, dtype=bool)
        )
        has_nav_cols = {"nav_x", "nav_y", "nav_z"} <= f_names and ftable.num_rows > 0
        f_nav_x = ftable["nav_x"].to_numpy(zero_copy_only=False) if has_nav_cols else None
        f_nav_y = ftable["nav_y"].to_numpy(zero_copy_only=False) if has_nav_cols else None
        f_nav_z = ftable["nav_z"].to_numpy(zero_copy_only=False) if has_nav_cols else None
    else:
        f_t = f_x = f_y = f_z = np.zeros(0, dtype=np.float64)
        f_eid = np.zeros(0, dtype=np.int32)
        f_alive = f_comms = f_jammed = np.zeros(0, dtype=bool)
        f_energy = np.zeros(0, dtype=np.float32)
        has_nav_cols = False
        f_nav_x = f_nav_y = f_nav_z = None

    red_row_mask = np.isin(f_eid, list(red_id_set)) if f_eid.size > 0 and red_id_set else np.zeros(
        0, dtype=bool
    )
    red_active_mask = red_row_mask & f_alive

    # 1. Comms uptime fraction across active Red ticks
    if np.any(red_active_mask):
        comms_uptime_frac = float(np.mean(f_comms[red_active_mask]))
    elif np.any(red_row_mask):
        comms_uptime_frac = float(np.mean(f_comms[red_row_mask]))
    else:
        comms_uptime_frac = 1.0

    # 2. GNSS drift (m): exact if nav_x/y/z recorded, else 3D Brownian drift from jammed durations
    if has_nav_cols and f_nav_x is not None and f_nav_y is not None and f_nav_z is not None:
        if np.any(red_active_mask):
            d_xyz = np.stack(
                [
                    f_nav_x[red_active_mask] - f_x[red_active_mask],
                    f_nav_y[red_active_mask] - f_y[red_active_mask],
                    f_nav_z[red_active_mask] - f_z[red_active_mask],
                ],
                axis=-1,
            )
            norms = np.linalg.norm(d_xyz, axis=-1)
            drift_mean = float(np.mean(norms))
            drift_max = float(np.max(norms))
            end_vals: list[float] = []
            for rid in red_ids:
                rm = red_active_mask & (f_eid == rid)
                if np.any(rm):
                    end_idx = int(np.flatnonzero(rm)[int(np.argmax(f_t[rm]))])
                    end_vals.append(
                        float(
                            math.sqrt(
                                (float(f_nav_x[end_idx] - f_x[end_idx])) ** 2
                                + (float(f_nav_y[end_idx] - f_y[end_idx])) ** 2
                                + (float(f_nav_z[end_idx] - f_z[end_idx])) ** 2
                            )
                        )
                    )
            drift_end_mean = float(np.mean(end_vals)) if end_vals else 0.0
            drift_end_max = float(np.max(end_vals)) if end_vals else 0.0
            jam_frac = float(np.mean(f_jammed[red_active_mask]))
        else:
            drift_mean = drift_max = drift_end_mean = drift_end_max = jam_frac = 0.0
    else:
        blue_cfg_sites = meta.get("scenario", {}).get("blue", {}).get("sites", [])
        drift_rates = [
            float(s["jammer"].get("gnss_drift_rate_mps_sqrt", 1.5))
            for s in blue_cfg_sites
            if isinstance(s.get("jammer"), dict) and s["jammer"].get("enabled", False)
        ]
        eff_drift_rate = max(drift_rates) if drift_rates else 1.5
        drift_mean, drift_max, drift_end_mean, drift_end_max, jam_frac = (
            _estimate_gnss_drift_from_frames(
                f_t,
                f_eid,
                f_jammed,
                f_alive,
                red_ids,
                dt=dt,
                drift_rate=eff_drift_rate,
            )
        )

    # 3. Parse events for detections, track confirmations, and Red terminal outcomes
    first_radar_t: dict[int, float] = {}
    first_esm_t: dict[int, float] = {}
    red_destroyed: dict[int, tuple[float, str]] = {}
    red_cfit_t: dict[int, float] = {}
    track_confirmed_events: list[tuple[float, np.ndarray]] = []
    ev_interceptors = 0
    ev_shorad = 0

    for ev in events:
        et = str(ev.get("type", ""))
        t_val = float(ev.get("t", 0.0))
        slot = ev.get("slot")
        other = ev.get("other")

        if et == "DETECT" and other is not None and ev.get("sensor") != "ISR_EOIR":
            rslot = int(other)
            if rslot in red_id_set and (rslot not in first_radar_t or t_val < first_radar_t[rslot]):
                first_radar_t[rslot] = t_val
        elif et == "ESM_BEARING" and other is not None:
            rslot = int(other)
            if rslot in red_id_set and (rslot not in first_esm_t or t_val < first_esm_t[rslot]):
                first_esm_t[rslot] = t_val
        elif et == "TRACK_CONFIRMED" and isinstance(ev.get("pos"), list):
            track_confirmed_events.append((t_val, np.asarray(ev["pos"], dtype=np.float64)))
        elif et == "ENTITY_DESTROYED" and slot is not None:
            sl = int(slot)
            if sl in red_id_set and sl not in red_destroyed:
                red_destroyed[sl] = (t_val, str(ev.get("cause", "UNKNOWN")))
        elif et == "CFIT" and slot is not None:
            sl = int(slot)
            if sl in red_id_set and sl not in red_cfit_t:
                red_cfit_t[sl] = t_val
        elif et == "INTERCEPTOR_LAUNCH":
            ev_interceptors += 1
        elif et == "SHORAD_BURST":
            ev_shorad += 1

    # Infer EO/IR first detection times using EO/IR site range, viewshed, and dwell_s
    first_eoir_t: dict[int, float] = {}
    blue_cfg_sites = meta.get("scenario", {}).get("blue", {}).get("sites", [])
    vs_by_slot: dict[int, dict[str, Any]] = {
        int(v["site_slot"]): v
        for v in meta.get("viewsheds", {}).get("sites", [])
        if "site_slot" in v
    }
    eoir_specs: list[tuple[int, float, float, float, float, float]] = []
    for bs in blue_sites:
        bslot = int(bs.get("entity_id", bs.get("slot", -1)))
        bname = bs.get("name", "")
        scfg = next((s for s in blue_cfg_sites if s.get("name") == bname), None)
        ecfg = scfg.get("eoir") if scfg else None
        if isinstance(ecfg, dict) and ecfg.get("enabled", False):
            xy = bs.get("pos_xy_m", [0.0, 0.0])
            eoir_specs.append(
                (
                    bslot,
                    float(xy[0]),
                    float(xy[1]),
                    float(ecfg.get("r_max_m", 2500.0)),
                    float(ecfg.get("dwell_s", 0.5)),
                    float(ecfg.get("fov_deg", 360.0)),
                )
            )

    if eoir_specs and f_t.size > 0:
        for eslot, ex, ey, r_max, dwell_req, _fov_deg in eoir_specs:
            # Check when this EO/IR site itself is alive
            site_mask = f_eid == eslot
            site_dead_t = float("inf")
            if np.any(site_mask & (~f_alive)):
                site_dead_t = float(np.min(f_t[site_mask & (~f_alive)]))
            vs_entry = vs_by_slot.get(eslot)

            for rid in red_ids:
                rm = (f_eid == rid) & f_alive & (f_t < site_dead_t)
                if not np.any(rm):
                    continue
                tr = f_t[rm]
                xr = f_x[rm]
                yr = f_y[rm]
                zr = f_z[rm]
                order = np.argsort(tr, kind="mergesort")
                tr, xr, yr, zr = tr[order], xr[order], yr[order], zr[order]
                dist_xy = np.hypot(xr - ex, yr - ey)
                in_rng = dist_xy <= r_max
                if not np.any(in_rng):
                    continue
                vis = _viewshed_visible(vs_entry, xr, yr, zr)
                seen = in_rng & vis
                if not np.any(seen):
                    continue
                dwell_acc = 0.0
                prev_t = float(tr[0])
                for k in range(seen.size):
                    cur_t = float(tr[k])
                    step_dt = dt if k == 0 else max(dt, cur_t - prev_t)
                    prev_t = cur_t
                    if bool(seen[k]):
                        dwell_acc += step_dt
                        if dwell_acc + 1e-9 >= dwell_req:
                            if rid not in first_eoir_t or cur_t < first_eoir_t[rid]:
                                first_eoir_t[rid] = cur_t
                            break
                    else:
                        dwell_acc = 0.0

    # Match TRACK_CONFIRMED events to nearest Red entity position at confirmation time
    first_track_t: dict[int, float] = {}
    if track_confirmed_events and f_t.size > 0 and np.any(red_row_mask):
        r_t = f_t[red_row_mask]
        r_eid = f_eid[red_row_mask]
        r_pos = np.stack(
            [f_x[red_row_mask], f_y[red_row_mask], f_z[red_row_mask]],
            axis=-1,
        )
        for tc_t, tc_pos in track_confirmed_events:
            near_t = np.abs(r_t - tc_t) <= (1.5 * dt + 1e-6)
            if not np.any(near_t):
                continue
            cand_pos = r_pos[near_t]
            cand_eid = r_eid[near_t]
            dists = np.linalg.norm(cand_pos - tc_pos[None, :], axis=-1)
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) <= 350.0:
                rid = int(cand_eid[best_i])
                if rid not in first_track_t or tc_t < first_track_t[rid]:
                    first_track_t[rid] = tc_t

    # Also inspect tracks.parquet for compact track count metadata (no raw dumps)
    tracks_path = rdir / "tracks.parquet"
    n_confirmed_tracks = 0
    n_false_tracks = 0
    if tracks_path.exists():
        ttable = pq.read_table(tracks_path)
        if ttable.num_rows > 0:
            t_tid = ttable["track_id"].to_numpy(zero_copy_only=False)
            t_conf = ttable["confirmed"].to_numpy(zero_copy_only=False)
            t_false = ttable["is_false_track"].to_numpy(zero_copy_only=False)
            n_confirmed_tracks = int(np.unique(t_tid[t_conf]).size)
            n_false_tracks = int(np.unique(t_tid[t_false]).size)

    # 4. Per-Red entity fate, first-detecting sensor, and unmask-to-intercept margin
    loss_counts = {k: 0 for k in _LOSS_CAUSES}
    sensor_counts = {k: 0 for k in _SENSOR_NAMES}
    detect_times: list[float] = []
    all_margins: list[float] = []
    intercept_margins: list[float] = []
    per_entity_summary: list[dict[str, Any]] = []

    for rid in red_ids:
        rmeta = red_meta_by_id[rid]
        # Determine fate
        t_terminal: float | None = None
        if rid in red_destroyed:
            t_term, cause = red_destroyed[rid]
            t_terminal = t_term
            if cause == "SHORAD_BURST":
                fate = "SHORAD"
            elif cause in {"DIRECT_IMPACT", "PROX_FRAG"}:
                fate = "INTERCEPTOR"
            elif cause == "CFIT":
                fate = "CFIT"
            elif cause == "ENERGY_EXHAUSTED":
                fate = "ENERGY"
            elif cause == "WARHEAD_DETONATION":
                fate = "PENETRATED"
            else:
                fate = "CFIT"
        elif rid in red_cfit_t:
            t_terminal = red_cfit_t[rid]
            fate = "CFIT"
        else:
            # Inspect final frame for this Red entity
            rm = f_eid == rid
            if np.any(rm):
                idx_last = int(np.flatnonzero(rm)[int(np.argmax(f_t[rm]))])
                is_alive_end = bool(f_alive[idx_last])
                energy_end = float(f_energy[idx_last])
                if not is_alive_end:
                    fate = "ENERGY" if energy_end <= 1e-5 else "CFIT"
                    t_terminal = float(f_t[idx_last])
                elif (
                    red_warhead_by_id.get(rid, 0.0) > 0.0
                    and blue_site_xy.shape[0] > 0
                    and float(
                        np.min(
                            np.linalg.norm(
                                blue_site_xy - np.array([f_x[idx_last], f_y[idx_last]]),
                                axis=1,
                            )
                        )
                    )
                    <= 60.0
                ):
                    fate = "PENETRATED"
                    t_terminal = float(f_t[idx_last])
                else:
                    fate = "SURVIVED"
            else:
                fate = "SURVIVED"

        loss_counts[fate] += 1

        # Determine first detecting sensor
        cand_sensors: list[tuple[float, str]] = []
        if rid in first_radar_t:
            cand_sensors.append((first_radar_t[rid], "RADAR"))
        if rid in first_esm_t:
            cand_sensors.append((first_esm_t[rid], "PASSIVE_ESM"))
        if rid in first_eoir_t:
            cand_sensors.append((first_eoir_t[rid], "EO_IR"))

        if cand_sensors:
            cand_sensors.sort(key=lambda item: item[0])
            first_det_t, first_sensor = cand_sensors[0]
            detect_times.append(float(first_det_t))
        else:
            first_det_t = None
            first_sensor = "NONE"

        sensor_counts[first_sensor] += 1

        # Unmask-to-intercept / terminal margin
        unmask_candidates: list[float] = []
        if first_det_t is not None:
            unmask_candidates.append(float(first_det_t))
        if rid in first_track_t:
            unmask_candidates.append(float(first_track_t[rid]))
        t_unmask = min(unmask_candidates) if unmask_candidates else None

        margin_s: float | None = None
        if t_unmask is not None and t_terminal is not None:
            margin_s = max(0.0, float(t_terminal) - t_unmask)
            all_margins.append(margin_s)
            if fate in {"SHORAD", "INTERCEPTOR"}:
                intercept_margins.append(margin_s)

        per_entity_summary.append(
            {
                "entity_id": rid,
                "name": str(rmeta.get("name", f"red_{rid}")),
                "role": str(rmeta.get("role", "STRIKE")),
                "platform_type": str(rmeta.get("platform_type", "AIR_FIXED_WING")),
                "sensor": first_sensor,
                "first_detect_t": round(float(first_det_t), 3) if first_det_t is not None else None,
                "first_track_t": (
                    round(float(first_track_t[rid]), 3) if rid in first_track_t else None
                ),
                "fate": fate,
                "margin_s": round(margin_s, 3) if margin_s is not None else None,
            }
        )

    n_red = len(red_ids)
    denom = max(n_red, 1)
    loss_fractions = {k: float(v / denom) for k, v in loss_counts.items()}
    sensor_fractions = {k: float(v / denom) for k, v in sensor_counts.items()}

    # 5. Blue expenditure & MOEs
    interceptors_launched = int(ep_metrics.get("interceptors_launched", ev_interceptors))
    shorad_bursts = int(ep_metrics.get("shorad_bursts", ev_shorad))
    blue_munitions_cost = float(ep_metrics.get("blue_munitions_cost", 0.0))
    cer = float(ep_metrics.get("cer", 0.0))
    dal_destroyed = float(ep_metrics.get("dal_value_destroyed", 0.0))
    p_penetrate = float(ep_metrics.get("p_penetrate", 0.0))
    cfit_rate = float(ep_metrics.get("cfit_rate", loss_fractions["CFIT"]))

    # 6. Actionable diagnostic hints for scripted & AI strategy agents
    hints: list[str] = []
    if loss_fractions["SHORAD"] >= 0.25:
        hints.append("HIGH_SHORAD_LOSS")
    if loss_fractions["INTERCEPTOR"] >= 0.25:
        hints.append("HIGH_INTERCEPTOR_LOSS")
    if loss_fractions["CFIT"] >= 0.15:
        hints.append("HIGH_CFIT_LOSS")
    if drift_max >= 5.0:
        hints.append("HIGH_GNSS_DRIFT")
    if sensor_fractions["PASSIVE_ESM"] >= 0.25:
        hints.append("EARLY_ESM_DETECTION")
    if sensor_fractions["RADAR"] >= 0.50:
        hints.append("EARLY_RADAR_DETECTION")
    if loss_counts["PENETRATED"] == 0:
        hints.append("ZERO_PENETRATION")

    aar: dict[str, Any] = {
        "scenario_name": str(meta.get("scenario_name", "unknown")),
        "master_seed": int(meta.get("master_seed", ep_metrics.get("master_seed", 0))),
        "ticks": int(meta.get("ticks", ep_metrics.get("ticks", 0))),
        "t_end": float(ep_metrics.get("t_end", float(meta.get("ticks", 0)) * dt)),
        "dal_value_destroyed": dal_destroyed,
        "p_penetrate": p_penetrate,
        "cfit_rate": cfit_rate,
        "loss_breakdown": {
            "total_red": n_red,
            "counts": loss_counts,
            "fractions": loss_fractions,
            "penetrated_or_survived": loss_counts["PENETRATED"] + loss_counts["SURVIVED"],
        },
        "first_detecting_sensor": {
            "counts": sensor_counts,
            "fractions": sensor_fractions,
            "first_detection_times_s": {
                "mean": float(np.mean(detect_times)) if detect_times else 0.0,
                "min": float(np.min(detect_times)) if detect_times else 0.0,
                "max": float(np.max(detect_times)) if detect_times else 0.0,
                "count": len(detect_times),
            },
            "per_entity": per_entity_summary,
        },
        "unmask_to_intercept_margin_s": {
            "mean": float(np.mean(all_margins)) if all_margins else 0.0,
            "min": float(np.min(all_margins)) if all_margins else 0.0,
            "max": float(np.max(all_margins)) if all_margins else 0.0,
            "count": len(all_margins),
            "intercept_only": {
                "mean": float(np.mean(intercept_margins)) if intercept_margins else 0.0,
                "min": float(np.min(intercept_margins)) if intercept_margins else 0.0,
                "max": float(np.max(intercept_margins)) if intercept_margins else 0.0,
                "count": len(intercept_margins),
            },
        },
        "comms_uptime_frac": comms_uptime_frac,
        "gnss_drift_m": {
            "mean": drift_mean,
            "max": drift_max,
            "end_mean": drift_end_mean,
            "end_max": drift_end_max,
            "jammed_ticks_frac": jam_frac,
        },
        "blue_expenditure": {
            "interceptors_launched": interceptors_launched,
            "shorad_bursts": shorad_bursts,
            "blue_munitions_cost": blue_munitions_cost,
            "cer": cer,
        },
        "tracker_summary": {
            "confirmed_tracks": n_confirmed_tracks,
            "false_tracks": n_false_tracks,
        },
        "diagnostics_hints": hints,
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }

    target_path = Path(out_path) if out_path is not None else (rdir / "aar.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(aar, indent=2), encoding="utf-8")
    return aar


__all__ = ["compile_aar"]
