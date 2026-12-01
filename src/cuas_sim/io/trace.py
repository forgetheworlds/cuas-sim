"""Single-entity telemetry trace and controller inspector for recorded runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

_MODE_NAMES = (
    "CRUISE",
    "NOE",
    "DIVING",
    "EVADE",
    "ORBIT",
    "HOLD",
    "TERMINAL",
)
_RWR_NAMES = ("NONE", "SEARCH", "LOCK")
_REPEATED_SENSOR_EVENTS = frozenset(
    {"DETECT", "ESM_BEARING", "RWR_LOCK", "GNSS_DRIFT_ACTIVE", "JAM_LINK_CUT"}
)


def _load_meta_and_events(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    events: list[dict[str, Any]] = []
    ev_path = run_dir / "events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        events.sort(key=lambda e: (float(e.get("t", 0.0)), int(e.get("tick", 0))))
    return meta, events


def resolve_controller(
    meta: dict[str, Any],
    ent: dict[str, Any],
) -> tuple[str, str | None, dict[str, Any]]:
    """Return (policy_name, target_site, policy_params) controlling ``ent``."""
    team = str(ent.get("team", ""))
    name = str(ent.get("name", ""))
    if team == "RED":
        groups = meta.get("scenario", {}).get("red", {}).get("groups", [])
        sorted_groups = sorted(
            groups,
            key=lambda g: len(str(g.get("name", ""))),
            reverse=True,
        )
        for grp in sorted_groups:
            gname = str(grp.get("name", ""))
            if name == gname or name.startswith(f"{gname}_"):
                policy = str(grp.get("policy", "red.waypoint_strike"))
                pparams = dict(grp.get("policy_params") or {})
                target = pparams.get("target_site")
                return policy, (str(target) if target else None), pparams
        return str(ent.get("role", "RED")), None, {}

    if ent.get("platform_type") == "AIR_INTERCEPTOR":
        return "blue.interceptor_midcourse -> terminal_seeker", None, {}
    return "blue_fire_control", None, {}


def filter_entity_events(events: list[dict[str, Any]], slot: int) -> list[dict[str, Any]]:
    """Return events involving entity ``slot`` (excluding FALSE_PLOT & TRACK_CONFIRMED)."""
    out: list[dict[str, Any]] = []
    for ev in events:
        etype = ev.get("type")
        if etype in ("FALSE_PLOT", "TRACK_CONFIRMED"):
            continue
        if ev.get("slot") == slot or ev.get("other") == slot:
            out.append(ev)
    return out


def _bilinear_ground_z(
    heightmap: np.ndarray | None,
    terrain_meta: dict[str, Any],
    x: float,
    y: float,
) -> float:
    if heightmap is None:
        return 0.0
    nx = int(terrain_meta["nx"])
    ny = int(terrain_meta["ny"])
    xmin = float(terrain_meta["xmin"])
    ymin = float(terrain_meta["ymin"])
    dx = float(terrain_meta["dx"])
    dy = float(terrain_meta["dy"])

    u = float(np.clip((x - xmin) / dx, 0.0, float(nx - 1)))
    v = float(np.clip((y - ymin) / dy, 0.0, float(ny - 1)))
    i = min(int(u), nx - 2)
    j = min(int(v), ny - 2)
    tx = u - i
    ty = v - j
    z00 = float(heightmap[i, j])
    z10 = float(heightmap[i + 1, j])
    z01 = float(heightmap[i, j + 1])
    z11 = float(heightmap[i + 1, j + 1])
    return (1.0 - tx) * ((1.0 - ty) * z00 + ty * z01) + tx * ((1.0 - ty) * z10 + ty * z11)


def _final_status(
    events: list[dict[str, Any]],
    slot: int,
    *,
    seen_in_frames: bool = True,
) -> str:
    for ev in filter_entity_events(events, slot):
        if ev.get("slot") == slot and ev.get("type") in ("ENTITY_DESTROYED", "CFIT"):
            cause = ev.get("cause") or ev.get("type")
            return f"{cause} @ {float(ev.get('t', 0.0)):.2f}s"
    if not seen_in_frames:
        return "UNLAUNCHED / STAGED"
    return "SURVIVED / ACTIVE"


_POSTURES = {0: "HOLD", 1: "FLANK", 2: "ATTACK"}


def _fmt_swarm_order(ev: dict[str, Any]) -> str:
    tx, ty = ev.get("target_xy", [0.0, 0.0])
    flank = float(ev.get("flank_offset_m", 0.0))
    post = _POSTURES.get(int(ev.get("posture", 2)), "ATTACK")
    tgt = f"({float(tx):.0f},{float(ty):.0f})"
    return f"ISR_CMD -> tgt={tgt} flank=±{abs(flank):.0f}m posture={post}"


def format_run_roster(run_dir: Path) -> str:
    """Format a compact summary table of all entities and their controllers."""
    meta, events = _load_meta_and_events(run_dir)
    seen_ids: set[int] | None = None
    frames_path = run_dir / "frames.parquet"
    if frames_path.exists():
        id_col = pq.read_table(frames_path, columns=["entity_id"])["entity_id"]
        seen_ids = {int(v) for v in id_col.to_pylist()}

    lines = [
        f"Run: {run_dir} ({meta.get('scenario_name', '?')}, seed={meta.get('master_seed', '?')})",
        (
            f"{'SLOT':>4}  {'NAME':<24}  {'TEAM':<4}  "
            f"{'PLATFORM':<16}  {'CONTROLLER':<38}  {'OUTCOME'}"
        ),
        "-" * 114,
    ]
    for ent in meta.get("entities", []):
        slot = int(ent["slot"])
        policy, target, _ = resolve_controller(meta, ent)
        ctrl = f"{policy} -> {target}" if target else policy
        seen = (slot in seen_ids) if seen_ids is not None else True
        outcome = _final_status(events, slot, seen_in_frames=seen)
        lines.append(
            f"{slot:>4}  {str(ent['name']):<24}  {str(ent['team']):<4}  "
            f"{str(ent['platform_type']):<16}  {ctrl:<38}  {outcome}"
        )
    lines.append("")
    lines.append("Inspect one entity with: sim trace <run_dir> --slot <SLOT>  (or --name <NAME>)")
    return "\n".join(lines)


def format_entity_trace(
    run_dir: Path,
    *,
    slot: int | None = None,
    name: str | None = None,
    step_s: float = 5.0,
) -> str:
    """Format a detailed single-drone behavioral & kill-chain trace."""
    meta, events = _load_meta_and_events(run_dir)
    entities: list[dict[str, Any]] = meta.get("entities", [])
    ent_by_slot = {int(e["slot"]): e for e in entities}

    target_ent: dict[str, Any] | None = None
    if slot is not None:
        target_ent = ent_by_slot.get(int(slot))
    elif name is not None:
        for e in entities:
            if e.get("name") == name:
                target_ent = e
                break
    if target_ent is None:
        available = ", ".join(f"{e['slot']}:{e['name']}" for e in entities[:12])
        raise ValueError(f"Entity not found (slot={slot}, name={name}). Examples: {available}")

    eslot = int(target_ent["slot"])
    policy, target_site, pparams = resolve_controller(meta, target_ent)

    tmeta = meta["terrain"]
    hmap_path = run_dir / "heightmap.bin"
    heightmap: np.ndarray | None = None
    if hmap_path.exists():
        heightmap = np.fromfile(hmap_path, dtype="<f4").reshape(int(tmeta["nx"]), int(tmeta["ny"]))

    table = pq.read_table(
        run_dir / "frames.parquet",
        filters=[("entity_id", "=", eslot)],
    )
    rows = table.to_pydict()
    n_rows = len(rows.get("t", []))

    lines = [
        f"Entity Trace: {target_ent['name']} (slot={eslot})",
        (
            f"  Team/Platform/Role : {target_ent['team']} / "
            f"{target_ent['platform_type']} / {target_ent['role']}"
        ),
        f"  Controller Policy  : {policy}"
        + (f"  (target={target_site})" if target_site else ""),
    ]
    if pparams:
        lines.append(f"  Policy Params      : {json.dumps(pparams, sort_keys=True)}")
    outcome = _final_status(events, eslot, seen_in_frames=n_rows > 0)
    lines.append(f"  Outcome            : {outcome}")
    lines.append("")

    if n_rows == 0:
        lines.append(
            "Telemetry Frames: none recorded (e.g., interceptor never launched from magazine)."
        )
    else:
        lines.append(
            f"{'t(s)':>6}  {'x(m)':>7}  {'y(m)':>7}  {'ASL':>6}  {'AGL':>6}  "
            f"{'Spd':>5}  {'Hdg':>4}  {'Mode':<8}  {'RWR':<6}  "
            f"{'Com':<3}  {'Jam':<3}  {'HP%':>4}  {'Eng%':>4}"
        )
        lines.append("-" * 92)
        last_print_t = -1e9
        prev_sig: tuple[Any, ...] | None = None
        sample_dt = max(0.02, float(step_s))

        for i in range(n_rows):
            t_val = float(rows["t"][i])
            mode_i = int(rows["active_mode"][i])
            rwr_i = int(rows["rwr_state"][i])
            comms_b = bool(rows["comms_linked"][i])
            jam_b = bool(rows["gnss_jammed"][i])
            alive_b = bool(rows["alive"][i])
            sig = (mode_i, rwr_i, comms_b, jam_b, alive_b)

            is_first_or_last = i == 0 or i == n_rows - 1
            changed = prev_sig is not None and sig != prev_sig
            due = (t_val - last_print_t) >= sample_dt - 1e-6
            prev_sig = sig
            if not (is_first_or_last or changed or due):
                continue

            last_print_t = t_val
            px = float(rows["x"][i])
            py = float(rows["y"][i])
            pz = float(rows["z"][i])
            vx = float(rows["vx"][i])
            vy = float(rows["vy"][i])
            vz = float(rows["vz"][i])
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
            yaw_deg = math.degrees(math.atan2(vy, vx)) if (vx != 0.0 or vy != 0.0) else 0.0
            hdg_deg = round((90.0 - yaw_deg) % 360.0)
            agl = pz - _bilinear_ground_z(heightmap, tmeta, px, py)
            mode_str = _MODE_NAMES[mode_i] if 0 <= mode_i < len(_MODE_NAMES) else str(mode_i)
            rwr_str = _RWR_NAMES[rwr_i] if 0 <= rwr_i < len(_RWR_NAMES) else str(rwr_i)
            hp_pct = round(float(rows["hp"][i]) * 100.0)
            eng_pct = round(float(rows["energy"][i]) * 100.0)
            marker = "*" if changed else " "
            lines.append(
                f"{t_val:>6.2f}{marker} {px:>6.0f}  {py:>7.0f}  {pz:>6.0f}  {agl:>6.0f}  "
                f"{spd:>5.1f}  {hdg_deg:>3d}°  {mode_str:<8}  {rwr_str:<6}  "
                f"{'OK' if comms_b else 'CUT':<3}  {'YES' if jam_b else 'no':<3}  "
                f"{hp_pct:>3d}%  {eng_pct:>3d}%"
            )

    lines.append("")
    lines.append("Kill-Chain Events (* repeated sensor hits collapsed after first occurrence):")
    ent_events = filter_entity_events(events, eslot)
    if not ent_events:
        lines.append("  (none)")
    else:
        counts: dict[tuple[str, Any, Any, Any], int] = {}
        first_evs: list[tuple[tuple[str, Any, Any, Any] | None, dict[str, Any]]] = []
        for ev in ent_events:
            etype = str(ev.get("type", ""))
            if etype in _REPEATED_SENSOR_EVENTS:
                key = (etype, ev.get("sensor"), ev.get("slot"), ev.get("other"))
                counts[key] = counts.get(key, 0) + 1
                if counts[key] == 1:
                    first_evs.append((key, ev))
            else:
                first_evs.append((None, ev))

        for key, ev in first_evs:
            etype = str(ev.get("type", ""))
            other_id = ev.get("other") if ev.get("slot") == eslot else ev.get("slot")
            label = etype
            arrow = " <-> "
            if etype == "DETECT" and ev.get("sensor") == "ISR_EOIR":
                if ev.get("slot") == eslot:
                    label = "ISR_FIX"
                    arrow = " -> "
                else:
                    label = "SPOTTED_BY_ISR"
                    arrow = " <- "
            elif etype == "ENTITY_DESTROYED":
                if ev.get("slot") == eslot:
                    label = "DESTROYED"
                    arrow = " by "
                else:
                    label = "KILLED"
                    arrow = " -> "
            if etype == "COMMAND_NEGATION" and ev.get("order_type") == "SWARM_ORDER":
                lines.append(f"  {float(ev.get('t', 0.0)):>6.2f}s  {_fmt_swarm_order(ev)}")
                continue
            partner = ""
            if isinstance(other_id, int) and other_id in ent_by_slot:
                partner = f"{arrow}{ent_by_slot[other_id]['name']} (slot {other_id})"
            extra = ""
            if "cause" in ev:
                extra = f" cause={ev['cause']}"
            elif "sigma_m" in ev and "range_m" in ev:
                extra = (
                    f" sigma=±{float(ev['sigma_m']):.1f}m"
                    f" range={float(ev['range_m']):.0f}m"
                )
            elif "d_cpa" in ev:
                extra = f" d_cpa={float(ev['d_cpa']):.2f}m"
            elif "range_m" in ev:
                extra = f" range={float(ev['range_m']):.0f}m"
            repeat = f" (x{counts[key]})" if key is not None and counts[key] > 1 else ""
            lines.append(f"  {float(ev.get('t', 0.0)):>6.2f}s  {label:<18}{partner}{extra}{repeat}")

    return "\n".join(lines)
