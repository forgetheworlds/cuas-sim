"""50 Hz in-memory telemetry buffer -> Parquet/JSON/ACMI writer (SPEC §7.2)."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pydantic
import scipy
from numpy.typing import NDArray

from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE
from cuas_sim.core.coords import rpy_to_quat_xyzw
from cuas_sim.core.state import PlatformType, Team
from cuas_sim.io.metrics import SCIENTIFIC_FRAMING, compute_episode_metrics

_GLB_ASSET_BY_ROLE: dict[str, str] = {
    "RADAR_SITE": "radar_truck.glb",
    "ESM_SITE": "esm_mast.glb",
    "EOIR_SITE": "eoir_mast.glb",
    "JAMMER_SITE": "jammer_truck.glb",
    "LAUNCHER_SITE": "interceptor_launcher.glb",
    "SHORAD_SITE": "shorad_turret.glb",
    "COMMAND_BUNKER": "command_bunker.glb",
    "INTERCEPTOR": "interceptor.glb",
}

_GLB_ASSET_BY_PLATFORM: dict[str, str] = {
    "AIR_FIXED_WING": "fixed_wing_uav.glb",
    "AIR_QUADCOPTER": "quadcopter_uav.glb",
    "AIR_INTERCEPTOR": "interceptor.glb",
    "GROUND_WHEELED": "ugv_wheeled.glb",
    "GROUND_TRACKED": "ugv_tracked.glb",
    "STATIC_SITE": "base_site.glb",
}

_SIDC_BY_ENTITY: dict[tuple[str, str], str] = {
    ("BLUE", "AIR_INTERCEPTOR"): "10030100001102000000",
    ("BLUE", "RADAR_SITE"): "10031500001112000000",
    ("BLUE", "LAUNCHER_SITE"): "10031500001301000000",
    ("BLUE", "SHORAD_SITE"): "10031500001301010000",
    ("BLUE", "COMMAND_BUNKER"): "10031500001101000000",
    ("BLUE", "JAMMER_SITE"): "10031500001110000000",
    ("BLUE", "ESM_SITE"): "10031500001111000000",
    ("BLUE", "EOIR_SITE"): "10031500001113000000",
    ("RED", "AIR_FIXED_WING"): "10060100001103000000",
    ("RED", "AIR_QUADCOPTER"): "10060100001103010000",
    ("RED", "GROUND_WHEELED"): "10061500001201000000",
    ("RED", "GROUND_TRACKED"): "10061500001202000000",
}

_FRAMES_SCHEMA = pa.schema(
    [
        ("t", pa.float64()),
        ("entity_id", pa.int32()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
        ("qx", pa.float64()),
        ("qy", pa.float64()),
        ("qz", pa.float64()),
        ("qw", pa.float64()),
        ("vx", pa.float64()),
        ("vy", pa.float64()),
        ("vz", pa.float64()),
        ("alive", pa.bool_()),
        ("hp", pa.float32()),
        ("energy", pa.float32()),
        ("rwr_state", pa.int8()),
        ("comms_linked", pa.bool_()),
        ("gnss_jammed", pa.bool_()),
        ("active_mode", pa.int8()),
    ]
)

_TRACKS_SCHEMA = pa.schema(
    [
        ("t", pa.float64()),
        ("track_id", pa.int32()),
        ("est_x", pa.float64()),
        ("est_y", pa.float64()),
        ("est_z", pa.float64()),
        ("cov_r", pa.float64()),
        ("confirmed", pa.bool_()),
        ("is_false_track", pa.bool_()),
        ("assigned_effector", pa.int32()),
    ]
)


@dataclass
class TelemetryBuffer:
    """Preallocated 50 Hz NumPy column ring/frame buffer (zero dict/object allocs in loop)."""

    max_ticks: int
    n_slots: int
    static_mask: NDArray[np.bool_]
    t: NDArray[np.float64]
    pos: NDArray[np.float64]
    vel: NDArray[np.float64]
    rpy: NDArray[np.float64]
    alive: NDArray[np.bool_]
    active: NDArray[np.bool_]
    hp: NDArray[np.float32]
    energy: NDArray[np.float32]
    rwr_state: NDArray[np.int8]
    comms_linked: NDArray[np.bool_]
    gnss_jammed: NDArray[np.bool_]
    active_mode: NDArray[np.int8]
    ticks_recorded: int = 0
    track_chunks: list[dict[str, NDArray[Any]]] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        max_ticks: int,
        n_slots: int,
        static_mask: NDArray[np.bool_],
    ) -> TelemetryBuffer:
        nt = max(1, int(max_ticks))
        ns = max(1, int(n_slots))
        return cls(
            max_ticks=nt,
            n_slots=ns,
            static_mask=np.asarray(static_mask[:ns], dtype=np.bool_).copy(),
            t=np.zeros(nt, dtype=np.float64),
            pos=np.zeros((nt, ns, 3), dtype=np.float64),
            vel=np.zeros((nt, ns, 3), dtype=np.float64),
            rpy=np.zeros((nt, ns, 3), dtype=np.float64),
            alive=np.zeros((nt, ns), dtype=np.bool_),
            active=np.zeros((nt, ns), dtype=np.bool_),
            hp=np.zeros((nt, ns), dtype=np.float32),
            energy=np.zeros((nt, ns), dtype=np.float32),
            rwr_state=np.zeros((nt, ns), dtype=np.int8),
            comms_linked=np.zeros((nt, ns), dtype=np.bool_),
            gnss_jammed=np.zeros((nt, ns), dtype=np.bool_),
            active_mode=np.zeros((nt, ns), dtype=np.int8),
        )

    def reset(self) -> None:
        self.ticks_recorded = 0
        self.track_chunks.clear()

    def record_tick(self, ctx: Any) -> None:
        idx = int(ctx.tick)
        if idx >= self.max_ticks:
            return
        ns = self.n_slots
        state = ctx.state
        self.t[idx] = float(ctx.t)
        self.pos[idx] = state.pos[:ns]
        self.vel[idx] = state.vel[:ns]
        self.rpy[idx] = state.rpy[:ns]
        self.alive[idx] = state.alive[:ns]
        self.active[idx] = state.active[:ns]
        self.hp[idx] = state.hp[:ns]
        self.energy[idx] = state.energy[:ns]
        self.rwr_state[idx] = state.rwr_state[:ns]
        self.comms_linked[idx] = state.comms_linked[:ns]
        self.gnss_jammed[idx] = state.gnss_jammed[:ns]
        self.active_mode[idx] = ctx.intent.maneuver_mode[:ns]
        self.ticks_recorded = max(self.ticks_recorded, idx + 1)

        pic = ctx.picture_pending
        if pic is not None and pic.track_id.shape[0] > 0:
            nt = int(pic.track_id.shape[0])
            cov_r = np.sqrt(np.maximum(0.0, np.trace(pic.cov_pos, axis1=1, axis2=2)))
            self.track_chunks.append(
                {
                    "t": np.full(nt, float(ctx.t), dtype=np.float64),
                    "track_id": pic.track_id.astype(np.int32, copy=True),
                    "est_x": pic.pos[:, 0].astype(np.float64, copy=True),
                    "est_y": pic.pos[:, 1].astype(np.float64, copy=True),
                    "est_z": pic.pos[:, 2].astype(np.float64, copy=True),
                    "cov_r": cov_r.astype(np.float64, copy=False),
                    "confirmed": pic.confirmed.astype(np.bool_, copy=True),
                    "is_false_track": (
                        pic.is_false_track.astype(np.bool_, copy=True)
                        if pic.is_false_track is not None
                        else np.zeros(nt, dtype=np.bool_)
                    ),
                    "assigned_effector": (
                        pic.assigned_effector.astype(np.int32, copy=True)
                        if pic.assigned_effector is not None
                        else np.full(nt, -1, dtype=np.int32)
                    ),
                }
            )


class TelemetryStage:
    """Engine stage 8: ultra-fast no-op when disabled, preallocated NumPy copy when enabled."""

    name: str = "telemetry"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.buffer: TelemetryBuffer | None = None

    def reset(self, ctx: Any) -> None:
        if not self.enabled:
            self.buffer = None
            ctx.telemetry_buffer = None
            return
        n_slots = max(1, len(ctx.compiled.entities))
        static_mask = np.zeros(n_slots, dtype=np.bool_)
        for ent in ctx.compiled.entities:
            if ent.slot < n_slots and ent.platform_type == PlatformType.STATIC_SITE:
                static_mask[ent.slot] = True
        max_ticks = int(
            np.ceil(float(ctx.compiled.scenario.sim.t_max) / float(ctx.compiled.scenario.sim.dt))
        ) + 2
        if (
            self.buffer is None
            or self.buffer.max_ticks < max_ticks
            or self.buffer.n_slots != n_slots
        ):
            self.buffer = TelemetryBuffer.create(max_ticks, n_slots, static_mask)
        else:
            self.buffer.static_mask[:] = static_mask
            self.buffer.reset()
        ctx.telemetry_buffer = self.buffer

    def step(self, ctx: Any) -> None:
        if not self.enabled or self.buffer is None:
            return
        self.buffer.record_tick(ctx)


def _git_sha(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _build_frames_table(buf: TelemetryBuffer) -> pa.Table:
    k = int(buf.ticks_recorded)
    if k == 0:
        return _FRAMES_SCHEMA.empty_table()

    # Include rows where entity is active OR is a static site (alive reflects destroyed state)
    include = buf.active[:k] | buf.static_mask[None, :]
    tick_idx, slot_idx = np.nonzero(include)
    if tick_idx.size == 0:
        return _FRAMES_SCHEMA.empty_table()

    quats = rpy_to_quat_xyzw(buf.rpy[tick_idx, slot_idx])
    p_sel = buf.pos[tick_idx, slot_idx]
    v_sel = buf.vel[tick_idx, slot_idx]
    alive_sel = buf.alive[tick_idx, slot_idx] & (
        buf.active[tick_idx, slot_idx] | buf.static_mask[slot_idx]
    )

    return pa.table(
        {
            "t": pa.array(buf.t[tick_idx], type=pa.float64()),
            "entity_id": pa.array(slot_idx.astype(np.int32), type=pa.int32()),
            "x": pa.array(p_sel[:, 0], type=pa.float64()),
            "y": pa.array(p_sel[:, 1], type=pa.float64()),
            "z": pa.array(p_sel[:, 2], type=pa.float64()),
            "qx": pa.array(quats[:, 0], type=pa.float64()),
            "qy": pa.array(quats[:, 1], type=pa.float64()),
            "qz": pa.array(quats[:, 2], type=pa.float64()),
            "qw": pa.array(quats[:, 3], type=pa.float64()),
            "vx": pa.array(v_sel[:, 0], type=pa.float64()),
            "vy": pa.array(v_sel[:, 1], type=pa.float64()),
            "vz": pa.array(v_sel[:, 2], type=pa.float64()),
            "alive": pa.array(alive_sel, type=pa.bool_()),
            "hp": pa.array(buf.hp[tick_idx, slot_idx], type=pa.float32()),
            "energy": pa.array(buf.energy[tick_idx, slot_idx], type=pa.float32()),
            "rwr_state": pa.array(buf.rwr_state[tick_idx, slot_idx], type=pa.int8()),
            "comms_linked": pa.array(buf.comms_linked[tick_idx, slot_idx], type=pa.bool_()),
            "gnss_jammed": pa.array(buf.gnss_jammed[tick_idx, slot_idx], type=pa.bool_()),
            "active_mode": pa.array(buf.active_mode[tick_idx, slot_idx], type=pa.int8()),
        },
        schema=_FRAMES_SCHEMA,
    )


def _build_tracks_table(buf: TelemetryBuffer) -> pa.Table:
    if not buf.track_chunks:
        return _TRACKS_SCHEMA.empty_table()
    merged: dict[str, NDArray[Any]] = {}
    for col in _TRACKS_SCHEMA.names:
        merged[col] = np.concatenate([chunk[col] for chunk in buf.track_chunks])
    return pa.table(
        {
            "t": pa.array(merged["t"], type=pa.float64()),
            "track_id": pa.array(merged["track_id"], type=pa.int32()),
            "est_x": pa.array(merged["est_x"], type=pa.float64()),
            "est_y": pa.array(merged["est_y"], type=pa.float64()),
            "est_z": pa.array(merged["est_z"], type=pa.float64()),
            "cov_r": pa.array(merged["cov_r"], type=pa.float64()),
            "confirmed": pa.array(merged["confirmed"], type=pa.bool_()),
            "is_false_track": pa.array(merged["is_false_track"], type=pa.bool_()),
            "assigned_effector": pa.array(merged["assigned_effector"], type=pa.int32()),
        },
        schema=_TRACKS_SCHEMA,
    )


def _write_acmi(
    acmi_path: Path,
    buf: TelemetryBuffer,
    compiled: Any,
) -> None:
    """Write lightweight Tacview ACMI 2.2 replay (local ENU meters scaled around 0,0)."""
    lines: list[str] = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        f"0,Title={compiled.scenario.name}",
    ]
    ent_by_slot = {ent.slot: ent for ent in compiled.entities}
    deg_per_m_lat = 1.0 / 111_320.0
    deg_per_m_lon = 1.0 / 111_320.0

    k_ticks = int(buf.ticks_recorded)
    stride = 5  # 10 Hz ACMI sampling keeps file compact
    for k in range(0, k_ticks, stride):
        lines.append(f"#{buf.t[k]:.2f}")
        for s in range(buf.n_slots):
            if not (buf.active[k, s] or buf.static_mask[s]) or not buf.alive[k, s]:
                continue
            ent = ent_by_slot.get(s)
            if ent is None:
                continue
            oid = s + 1
            lon = float(buf.pos[k, s, 0]) * deg_per_m_lon
            lat = float(buf.pos[k, s, 1]) * deg_per_m_lat
            alt = float(buf.pos[k, s, 2])
            roll = np.degrees(float(buf.rpy[k, s, 0]))
            pitch = np.degrees(float(buf.rpy[k, s, 1]))
            yaw_nato = (90.0 - np.degrees(float(buf.rpy[k, s, 2]))) % 360.0
            color = "Blue" if ent.team == Team.BLUE else "Red"
            lines.append(
                f"{oid:x},T={lon:.6f}|{lat:.6f}|{alt:.2f}|{roll:.2f}|{pitch:.2f}|{yaw_nato:.2f},"
                f"Name={ent.name},Color={color}"
            )
    acmi_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run_bundle(
    run_dir: Path | str,
    compiled: Any,
    result: Any,
    *,
    write_acmi: bool = False,
) -> Path:
    """Write complete SPEC §7.2 telemetry & provenance bundle to ``run_dir``."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)

    scenario = compiled.scenario
    terrain_arr, terrain_meta = compiled.terrain.heightmap_f32()
    terrain_meta_full = dict(terrain_meta)
    terrain_meta_full["terrain_hash"] = compiled.terrain.terrain_hash()

    # heightmap.bin (float32 little-endian)
    np.ascontiguousarray(terrain_arr, dtype="<f4").tofile(rdir / "heightmap.bin")

    # Entity manifest with .glb keys & NATO SIDC codes
    entities_manifest: list[dict[str, Any]] = []
    for ent in compiled.entities:
        team_str = "BLUE" if ent.team == Team.BLUE else "RED"
        ptype_str = ent.platform_type.name
        role_str = ent.role.name
        glb = _GLB_ASSET_BY_ROLE.get(
            role_str,
            _GLB_ASSET_BY_PLATFORM.get(ptype_str, "generic.glb"),
        )
        sidc = _SIDC_BY_ENTITY.get(
            (team_str, role_str),
            _SIDC_BY_ENTITY.get((team_str, ptype_str), "10000000000000000000"),
        )
        entry: dict[str, Any] = {
            "entity_id": int(ent.slot),
            "slot": int(ent.slot),
            "name": ent.name,
            "team": team_str,
            "platform_type": ptype_str,
            "role": role_str,
            "unit_cost": float(ent.unit_cost),
            "dal_weight": float(ent.dal_weight),
            "owner_slot": int(ent.owner_slot),
            "glb_asset": glb,
            "nato_sidc": sidc,
        }
        if ent.platform_type == PlatformType.STATIC_SITE:
            entry["pos_xy_m"] = [float(ent.pos[0]), float(ent.pos[1])]
        entities_manifest.append(entry)

    meta_payload = {
        "scenario_name": scenario.name,
        "scenario_hash": compiled.scenario_hash,
        "master_seed": int(result.master_seed),
        "dt": float(scenario.sim.dt),
        "t_max": float(scenario.sim.t_max),
        "ticks": int(result.ticks),
        "scenario": scenario.model_dump(mode="json"),
        "unit_costs": scenario.costs.model_dump(mode="json"),
        "terrain": terrain_meta_full,
        "viewsheds": compiled.viewsheds.to_serializable() if compiled.viewsheds else {"sites": []},
        "entities": entities_manifest,
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }
    (rdir / "meta.json").write_text(
        json.dumps(meta_payload, indent=2),
        encoding="utf-8",
    )

    buf: TelemetryBuffer | None = getattr(result, "telemetry", None)
    if buf is not None:
        frames_table = _build_frames_table(buf)
        tracks_table = _build_tracks_table(buf)
        if write_acmi:
            _write_acmi(rdir / "replay.acmi", buf, compiled)
    else:
        frames_table = _FRAMES_SCHEMA.empty_table()
        tracks_table = _TRACKS_SCHEMA.empty_table()

    pq.write_table(frames_table, rdir / "frames.parquet")
    pq.write_table(tracks_table, rdir / "tracks.parquet")

    with (rdir / "events.jsonl").open("w", encoding="utf-8") as fh:
        for ev in result.events:
            fh.write(json.dumps(ev, sort_keys=True) + "\n")

    ep_metrics = compute_episode_metrics(scenario, result)
    metrics_payload = {
        "episode": ep_metrics,
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }
    (rdir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    provenance_payload = {
        "git_sha": _git_sha(Path.cwd()),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pydantic": pydantic.__version__,
            "pyarrow": pa.__version__,
        },
        "config_sha256": compiled.scenario_hash,
        "master_seed": int(result.master_seed),
        "moes": ep_metrics,
        "episodes": [ep_metrics],
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }
    (rdir / "provenance.json").write_text(
        json.dumps(provenance_payload, indent=2),
        encoding="utf-8",
    )

    return rdir


__all__ = [
    "TelemetryBuffer",
    "TelemetryStage",
    "write_run_bundle",
]
