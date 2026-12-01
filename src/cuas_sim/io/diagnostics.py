"""2D Matplotlib terrain, viewshed, trajectory, and elevation diagnostics (SPEC §1.2, §7.2)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray

from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE
from cuas_sim.terrain.provider import GridTerrain

_COMPARATIVE_SUBTITLE = (
    "Comparative evidence under notional §8.4 sensor, kinematic & doctrinal assumptions "
    "(not unqualified proof)"
)


def _decode_viewshed_grid(
    site_entry: dict[str, Any],
) -> tuple[NDArray[np.float32], dict[str, float]]:
    nx = int(site_entry["nx"])
    ny = int(site_entry["ny"])
    if "min_visible_alt_b64" in site_entry:
        raw = base64.b64decode(site_entry["min_visible_alt_b64"])
        arr = np.frombuffer(raw, dtype=np.float32).reshape((nx, ny)).copy()
    else:
        arr = np.asarray(site_entry["min_visible_alt"], dtype=np.float32).reshape((nx, ny))
    meta = {
        "xmin": float(site_entry["xmin"]),
        "xmax": float(site_entry["xmax"]),
        "ymin": float(site_entry["ymin"]),
        "ymax": float(site_entry["ymax"]),
    }
    return arr, meta


def _parse_entities(meta: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    entity_map: dict[int, dict[str, Any]] = {}
    blue_sites: list[dict[str, Any]] = []

    raw_entities = meta.get("entities", [])
    items = (
        list(raw_entities.values()) if isinstance(raw_entities, dict) else list(raw_entities)
    )

    for ent in items:
        if not isinstance(ent, dict):
            continue
        eid = ent.get("entity_id", ent.get("slot"))
        if eid is not None:
            entity_map[int(eid)] = ent
        ptype = str(ent.get("platform_type", "")).upper()
        team = str(ent.get("team", "")).upper()
        if ("STATIC" in ptype or ent.get("role", "").endswith("_SITE")) and (
            team in {"0", "BLUE", "TEAM.BLUE"}
        ):
            blue_sites.append(ent)

    if not blue_sites:
        sites = meta.get("scenario", {}).get("blue", {}).get("sites", [])
        for s in sites:
            if isinstance(s, dict):
                blue_sites.append(s)

    return entity_map, blue_sites


def _load_events(events_path: Path) -> list[dict[str, Any]]:
    if not events_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events


def _is_blue(ent_meta: dict[str, Any]) -> bool:
    team = ent_meta.get("team", 1)
    if isinstance(team, int):
        return team == 0
    return str(team).upper() in {"0", "BLUE", "TEAM.BLUE"}


def _is_static(ent_meta: dict[str, Any]) -> bool:
    ptype = str(ent_meta.get("platform_type", "")).upper()
    return "STATIC" in ptype or ptype == "3"


def plot_episode_diagnostics(run_dir: Path | str) -> list[Path]:
    """Generate 2D top-down engagement and elevation-profile PNG diagnostics under run_dir/plots/.

    Reads `meta.json`, `heightmap.bin`, `frames.parquet`, and `events.jsonl`.
    Returns the list of written PNG paths.
    """
    rdir = Path(run_dir)
    plots_dir = rdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    meta_path = rdir / "meta.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    terrain_meta = meta.get("terrain", meta)
    terrain: GridTerrain | None = None
    z_grid: NDArray[np.float32] | None = None
    xs: NDArray[np.float64] | None = None
    ys: NDArray[np.float64] | None = None

    hbin_path = rdir / "heightmap.bin"
    if hbin_path.exists() and all(
        k in terrain_meta for k in ("nx", "ny", "xmin", "xmax", "ymin", "ymax")
    ):
        nx = int(terrain_meta["nx"])
        ny = int(terrain_meta["ny"])
        xmin = float(terrain_meta["xmin"])
        xmax = float(terrain_meta["xmax"])
        ymin = float(terrain_meta["ymin"])
        ymax = float(terrain_meta["ymax"])
        z_grid = np.fromfile(hbin_path, dtype=np.float32).reshape((nx, ny))
        terrain = GridTerrain(z_grid, (xmin, xmax, ymin, ymax))
        xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
        ys = np.linspace(ymin, ymax, ny, dtype=np.float64)

    frames_path = rdir / "frames.parquet"
    frames_cols: dict[str, NDArray[Any]] = {}
    if frames_path.exists():
        table = pq.read_table(frames_path)
        for col_name in table.column_names:
            frames_cols[col_name] = table[col_name].to_numpy(zero_copy_only=False)

    events = _load_events(rdir / "events.jsonl")
    entity_map, blue_sites = _parse_entities(meta)

    t_arr = frames_cols.get("t", np.zeros(0, dtype=np.float64))
    eid_arr = frames_cols.get("entity_id", np.zeros(0, dtype=np.int32))
    x_arr = frames_cols.get("x", np.zeros(0, dtype=np.float64))
    y_arr = frames_cols.get("y", np.zeros(0, dtype=np.float64))
    z_arr = frames_cols.get("z", np.zeros(0, dtype=np.float64))
    alive_arr = frames_cols.get("alive", np.ones(len(t_arr), dtype=np.bool_))

    unique_eids = np.unique(eid_arr) if len(eid_arr) > 0 else np.zeros(0, dtype=np.int32)

    # ------------------------------------------------------------------
    # 1. Top-down Engagement Plot
    # ------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10.5, 8.8), dpi=150)

    if z_grid is not None and xs is not None and ys is not None:
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        cf = ax1.contourf(xx, yy, z_grid, levels=24, cmap="terrain", alpha=0.88)
        ax1.contour(xx, yy, z_grid, levels=12, colors="black", alpha=0.22, linewidths=0.5)
        cbar = fig1.colorbar(cf, ax=ax1, fraction=0.042, pad=0.03)
        cbar.set_label("Terrain Elevation ASL [m]", fontsize=9)

    # Optional viewshed shadow overlay (>50 m AGL blind zones across all static sensor sites)
    has_viewshed_overlay = False
    vs_data = meta.get("viewsheds", {})
    vs_sites = vs_data.get("sites", []) if isinstance(vs_data, dict) else []
    if vs_sites and terrain is not None:
        combined_min_vis: NDArray[np.float32] | None = None
        vs_meta_ref: dict[str, float] | None = None
        for entry in vs_sites:
            try:
                arr, vmeta = _decode_viewshed_grid(entry)
            except (KeyError, ValueError):
                continue
            if combined_min_vis is None:
                combined_min_vis = arr
                vs_meta_ref = vmeta
            elif arr.shape == combined_min_vis.shape:
                combined_min_vis = np.minimum(combined_min_vis, arr)

        if combined_min_vis is not None and vs_meta_ref is not None:
            vnx, vny = combined_min_vis.shape
            vxs = np.linspace(vs_meta_ref["xmin"], vs_meta_ref["xmax"], vnx, dtype=np.float64)
            vys = np.linspace(vs_meta_ref["ymin"], vs_meta_ref["ymax"], vny, dtype=np.float64)
            vxx, vyy = np.meshgrid(vxs, vys, indexing="ij")
            v_ground = terrain.elevation_array(vxx, vyy)
            shadow_mask = (combined_min_vis - v_ground) > 50.0
            if np.any(shadow_mask):
                ax1.contourf(
                    vxx,
                    vyy,
                    shadow_mask.astype(np.float32),
                    levels=[0.5, 1.5],
                    colors=["#111827"],
                    alpha=0.28,
                )
                has_viewshed_overlay = True

    # Trajectories
    plotted_red_traj = False
    plotted_blue_traj = False
    for eid in unique_eids:
        eid_int = int(eid)
        ent_meta = entity_map.get(eid_int, {})
        if _is_static(ent_meta):
            continue
        mask = (eid_arr == eid) & np.asarray(alive_arr, dtype=np.bool_)
        if not np.any(mask):
            continue
        order = np.argsort(t_arr[mask])
        tx = x_arr[mask][order]
        ty = y_arr[mask][order]
        if _is_blue(ent_meta):
            color = "#1d4ed8"
            linestyle = "--"
            plotted_blue_traj = True
        else:
            color = "#dc2626"
            linestyle = "-"
            plotted_red_traj = True
        ax1.plot(tx, ty, color=color, linestyle=linestyle, linewidth=1.8, alpha=0.92, zorder=4)
        ax1.scatter(tx[0], ty[0], color=color, s=20, marker="o", zorder=5)

    # Blue site markers
    plotted_blue_site = False
    for site in blue_sites:
        if "pos_xy_m" in site:
            sx, sy = float(site["pos_xy_m"][0]), float(site["pos_xy_m"][1])
        elif "x" in site and "y" in site:
            sx, sy = float(site["x"]), float(site["y"])
        elif "pos" in site:
            sx, sy = float(site["pos"][0]), float(site["pos"][1])
        else:
            continue
        label = str(site.get("name", site.get("role", "Blue Site")))
        ax1.scatter(sx, sy, color="#1e3a8a", edgecolor="white", s=95, marker="^", zorder=6)
        ax1.annotate(
            label,
            (sx, sy),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.78, "lw": 0.4},
            zorder=7,
        )
        plotted_blue_site = True

    # Impact & CFIT event markers
    cfit_pts: list[tuple[float, float]] = []
    impact_pts: list[tuple[float, float]] = []
    for ev in events:
        etype = str(ev.get("type", ""))
        if etype not in {"CFIT", "DIRECT_IMPACT", "PROX_DETONATE", "ENTITY_DESTROYED"}:
            continue
        ex: float | None = None
        ey: float | None = None
        if "x" in ev and "y" in ev:
            ex, ey = float(ev["x"]), float(ev["y"])
        elif isinstance(ev.get("pos"), (list, tuple)) and len(ev["pos"]) >= 2:
            ex, ey = float(ev["pos"][0]), float(ev["pos"][1])
        elif ev.get("slot") is not None and len(eid_arr) > 0:
            slot_val = int(ev["slot"])
            smask = eid_arr == slot_val
            if np.any(smask):
                idx = int(np.argmin(np.abs(t_arr[smask] - float(ev.get("t", 0.0)))))
                ex = float(x_arr[smask][idx])
                ey = float(y_arr[smask][idx])
        if ex is None or ey is None:
            continue
        if etype == "CFIT":
            cfit_pts.append((ex, ey))
        else:
            impact_pts.append((ex, ey))

    if cfit_pts:
        cx_pts, cy_pts = zip(*cfit_pts, strict=True)
        ax1.scatter(
            cx_pts,
            cy_pts,
            color="#ea580c",
            edgecolor="black",
            s=110,
            marker="X",
            zorder=8,
        )
    if impact_pts:
        ix_pts, iy_pts = zip(*impact_pts, strict=True)
        ax1.scatter(
            ix_pts,
            iy_pts,
            color="#facc15",
            edgecolor="black",
            s=140,
            marker="*",
            zorder=8,
        )

    legend_handles: list[Any] = []
    if plotted_blue_site:
        legend_handles.append(
            Line2D(
                [0], [0], marker="^", color="w", label="Blue Site",
                markerfacecolor="#1e3a8a", markeredgecolor="white", markersize=9,
            )
        )
    if plotted_red_traj:
        legend_handles.append(Line2D([0], [0], color="#dc2626", lw=2, label="Red Trajectory"))
    if plotted_blue_traj:
        legend_handles.append(
            Line2D([0], [0], color="#1d4ed8", lw=2, ls="--", label="Blue Interceptor")
        )
    if has_viewshed_overlay:
        legend_handles.append(
            Patch(facecolor="#111827", alpha=0.35, label="Viewshed Shadow (>50 m AGL)")
        )
    if cfit_pts:
        legend_handles.append(
            Line2D(
                [0], [0], marker="X", color="w", label="CFIT Loss",
                markerfacecolor="#ea580c", markeredgecolor="black", markersize=9,
            )
        )
    if impact_pts:
        legend_handles.append(
            Line2D(
                [0], [0], marker="*", color="w", label="Impact / Detonation",
                markerfacecolor="#facc15", markeredgecolor="black", markersize=11,
            )
        )
    if legend_handles:
        ax1.legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.9)

    scenario_name = str(meta.get("scenario", {}).get("name", meta.get("scenario_name", rdir.name)))
    ax1.set_title(
        f"Top-Down Engagement Overview — {scenario_name}\n{_COMPARATIVE_SUBTITLE}",
        fontsize=10.5,
        pad=10,
    )
    ax1.set_xlabel("East X [m]")
    ax1.set_ylabel("North Y [m]")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle=":", alpha=0.35)
    fig1.text(
        0.5,
        0.01,
        f"Validity Envelope (§8.4): {MODEL_VALIDITY_ENVELOPE[0]} | {MODEL_VALIDITY_ENVELOPE[4]}",
        ha="center",
        fontsize=7,
        color="#475569",
    )
    fig1.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    topdown_path = plots_dir / "topdown_engagement.png"
    fig1.savefig(topdown_path, dpi=150)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # 2. Elevation Profile Plot (Entity ASL vs Time + Underlying Terrain)
    # ------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10.5, 5.8), dpi=150)

    red_plotted = False
    blue_plotted = False
    ground_plotted = False
    for eid in unique_eids:
        eid_int = int(eid)
        ent_meta = entity_map.get(eid_int, {})
        if _is_static(ent_meta):
            continue
        mask = (eid_arr == eid) & np.asarray(alive_arr, dtype=np.bool_)
        if not np.any(mask):
            continue
        order = np.argsort(t_arr[mask])
        tt = t_arr[mask][order]
        tx = x_arr[mask][order]
        ty = y_arr[mask][order]
        tz = z_arr[mask][order]

        is_blue_ent = _is_blue(ent_meta)
        color = "#1d4ed8" if is_blue_ent else "#dc2626"
        label = str(ent_meta.get("name", f"entity_{eid_int}"))
        ax2.plot(tt, tz, color=color, linewidth=1.8, alpha=0.9, label=label)
        if is_blue_ent:
            blue_plotted = True
        else:
            red_plotted = True

        if terrain is not None:
            zg_track = terrain.elevation_array(tx, ty)
            ax2.plot(
                tt,
                zg_track,
                color=color,
                linestyle=":",
                linewidth=1.1,
                alpha=0.55,
            )
            if not ground_plotted and not is_blue_ent:
                ax2.fill_between(
                    tt,
                    float(np.min(zg_track)) - 20.0,
                    zg_track,
                    color="#78716c",
                    alpha=0.14,
                    label="Terrain Under Track",
                )
                ground_plotted = True

    # Overlay CFIT / impact times on elevation profile
    for ev in events:
        etype = str(ev.get("type", ""))
        if etype not in {"CFIT", "DIRECT_IMPACT", "PROX_DETONATE"}:
            continue
        et = float(ev.get("t", 0.0))
        ez: float | None = None
        if "z" in ev:
            ez = float(ev["z"])
        elif isinstance(ev.get("pos"), (list, tuple)) and len(ev["pos"]) >= 3:
            ez = float(ev["pos"][2])
        elif ev.get("slot") is not None and len(eid_arr) > 0:
            smask = eid_arr == int(ev["slot"])
            if np.any(smask):
                idx = int(np.argmin(np.abs(t_arr[smask] - et)))
                ez = float(z_arr[smask][idx])
        if ez is not None:
            marker = "X" if etype == "CFIT" else "*"
            mcolor = "#ea580c" if etype == "CFIT" else "#facc15"
            ax2.scatter(et, ez, marker=marker, color=mcolor, edgecolor="black", s=110, zorder=8)

    if red_plotted or blue_plotted:
        ax2.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)

    ax2.set_title(
        f"Altitude Profile ASL vs. Underlying Terrain — {scenario_name}\n{_COMPARATIVE_SUBTITLE}",
        fontsize=10.5,
        pad=10,
    )
    ax2.set_xlabel("Simulation Time [s]")
    ax2.set_ylabel("Altitude ASL [m]")
    ax2.grid(True, linestyle=":", alpha=0.4)
    fig2.tight_layout()
    profile_path = plots_dir / "elevation_profile.png"
    fig2.savefig(profile_path, dpi=150)
    plt.close(fig2)

    return [topdown_path, profile_path]
