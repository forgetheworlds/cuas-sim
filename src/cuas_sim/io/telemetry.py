"""50 Hz in-memory column buffer -> Parquet/JSON bundle (SPEC §7.2).  No-op when record_telemetry=False."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cuas_sim.core.coords import rpy_to_quat


class TelemetryBuffer:
    def __init__(self, enabled: bool = False, max_steps: int = 5000, max_entities: int = 64):
        self.enabled = enabled
        self.max_steps = max_steps
        self.n = 0
        if not enabled:
            return
        self.t = np.zeros(max_steps)
        self.eid = np.zeros((max_steps, max_entities), np.int32)
        self.xyz = np.zeros((max_steps, max_entities, 3))
        self.quat = np.zeros((max_steps, max_entities, 4))
        self.vel = np.zeros((max_steps, max_entities, 3))
        self.alive = np.zeros((max_steps, max_entities), bool)
        self.hp = np.zeros((max_steps, max_entities), np.float32)
        self.energy = np.zeros((max_steps, max_entities), np.float32)
        self.rwr = np.zeros((max_steps, max_entities), np.int8)
        self.comms = np.zeros((max_steps, max_entities), bool)
        self.gnss = np.zeros((max_steps, max_entities), bool)
        self.mode = np.zeros((max_steps, max_entities), np.int8)
        self.allocated_mask = np.zeros(max_entities, bool)
        self.events: list[dict] = []
        self.track_rows: list[dict] = []

    def record(self, state, events_tick=None, tracks=None) -> None:
        if not self.enabled:
            return
        i = self.n
        if i >= self.max_steps:
            return
        self.t[i] = state.t
        self.allocated_mask |= state.allocated
        self.xyz[i] = state.pos
        self.quat[i] = rpy_to_quat(state.rpy)
        self.vel[i] = state.vel
        self.alive[i] = state.alive
        self.hp[i] = state.hp
        self.energy[i] = state.energy
        self.rwr[i] = state.rwr_state
        self.comms[i] = state.comms_linked
        self.gnss[i] = state.gnss_jammed
        self.mode[i] = state.mode
        if events_tick:
            self.events.extend(events_tick)
        if tracks is not None:
            for slot, x, P in tracks:
                self.track_rows.append(
                    {
                        "t": float(state.t),
                        "track_id": int(slot),
                        "est_x": float(x[0]),
                        "est_y": float(x[1]),
                        "est_z": float(x[2]),
                        "cov_r": float(np.trace(P[:3, :3])),
                    }
                )
        self.n += 1

    def logical_hash(self) -> str:
        """Hash of logical frame values (not Parquet bytes). Used by determinism contract."""
        import hashlib

        if not self.enabled or self.n == 0:
            return hashlib.sha256(b"empty").hexdigest()
        h = hashlib.sha256()
        h.update(self.t[: self.n].tobytes())
        h.update(self.xyz[: self.n].tobytes())
        h.update(self.alive[: self.n].tobytes())
        h.update(self.mode[: self.n].tobytes())
        # Sorted events
        for e in sorted(
            self.events, key=lambda d: (d.get("t", 0), d.get("type", ""), d.get("entity_id", -1))
        ):
            h.update(json.dumps(e, sort_keys=True, default=float).encode())
        return h.hexdigest()

    def flush(self, out_dir: Path, meta: dict, heightmap: np.ndarray | None = None) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not self.enabled:
            (out_dir / "meta.json").write_text(json.dumps({**meta, "record_telemetry": False}, indent=2))
            return out_dir
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Flatten frames: one row per (t, entity)
        rows_t, rows_id = [], []
        cols = {
            k: []
            for k in [
                "x",
                "y",
                "z",
                "qx",
                "qy",
                "qz",
                "qw",
                "vx",
                "vy",
                "vz",
                "alive",
                "hp",
                "energy",
                "rwr_state",
                "comms_linked",
                "gnss_jammed",
                "active_mode",
            ]
        }
        eids = np.flatnonzero(self.allocated_mask)
        for i in range(self.n):
            for e in eids:
                rows_t.append(self.t[i])
                rows_id.append(int(e))
                cols["x"].append(self.xyz[i, e, 0])
                cols["y"].append(self.xyz[i, e, 1])
                cols["z"].append(self.xyz[i, e, 2])
                cols["qx"].append(self.quat[i, e, 0])
                cols["qy"].append(self.quat[i, e, 1])
                cols["qz"].append(self.quat[i, e, 2])
                cols["qw"].append(self.quat[i, e, 3])
                cols["vx"].append(self.vel[i, e, 0])
                cols["vy"].append(self.vel[i, e, 1])
                cols["vz"].append(self.vel[i, e, 2])
                cols["alive"].append(bool(self.alive[i, e]))
                cols["hp"].append(float(self.hp[i, e]))
                cols["energy"].append(float(self.energy[i, e]))
                cols["rwr_state"].append(int(self.rwr[i, e]))
                cols["comms_linked"].append(bool(self.comms[i, e]))
                cols["gnss_jammed"].append(bool(self.gnss[i, e]))
                cols["active_mode"].append(int(self.mode[i, e]))
        table = pa.table({"t": rows_t, "entity_id": rows_id, **cols})
        pq.write_table(table, out_dir / "frames.parquet")
        if self.track_rows:
            pq.write_table(pa.Table.from_pylist(self.track_rows), out_dir / "tracks.parquet")
        with (out_dir / "events.jsonl").open("w") as f:
            for e in self.events:
                f.write(json.dumps(e, default=float) + "\n")
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        if heightmap is not None:
            heightmap.astype(np.float32).tofile(out_dir / "heightmap.bin")
        return out_dir
