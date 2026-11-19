"""Write the M3 viewer sidecar ``viewer.json`` next to a recorded replay bundle.

The M2 replay ``meta.json`` carries the scenario + metrics but not the terrain geometry, the static viewshed grids
or the entity manifest that SPEC §7.2 lists for the Three.js overlays.  This script rebuilds the *identical*
ScenarioConfig (same Blue order, resolved Red plan and master seed), instantiates the engine at t=0 (spawn only, no
stepping), verifies the terrain matches ``heightmap.bin`` and the t=0 positions match ``frames.parquet``, and writes:

  terrain   : nx, ny, res_m, x0, y0 (heightmap.bin is float32 C-order [nx, ny], x-major)
  viewsheds : per sensor site, min_visible_alt[nx, ny] (float32, base64) on the same grid
  entities  : slot, team, platform_type, role, name, NATO SIDC (MIL-STD-2525C, milsymbol), .glb asset key, cost
  tracks_meta / esm_bearings : derived from events.jsonl (TRACK_CONFIRMED, INTERCEPTOR_LAUNCH, ESM_BEARING)

Usage:  .venv/bin/python scripts/export_viewer_bundle.py runs/m2_gauntlet/replays/gen01 [...more dirs]
Frames/tracks stay in Parquet and are decoded in-browser with hyparquet (no binary sidecar needed).
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cuas_sim.core.engine import ScenarioConfig, SimEngine
from cuas_sim.core.enums import PlatformType, Role, Team
from cuas_sim.io.metrics import VALIDITY_ENVELOPE
from cuas_sim.red_team.runner import load_suite

SIDC = {
    ("RED", "FIXED_WING"): "SHAPMFQ--------",  # hostile air, military fixed-wing UAV
    ("RED", "QUAD"): "SHAPMHQ--------",  # hostile air, military rotary-wing UAV
    ("BLUE", "INTERCEPTOR"): "SFAPWM---------",  # friendly air weapon, missile in flight
    "RADAR_SITE": "SFGPESR--------",  # equipment: sensor, radar
    "LAUNCHER_SITE": "SFGPUCDM-------",
    "SHORAD_SITE": "SFGPUCDS-------",
    "DEFENDED_ASSET": "SFGPI----------",
    "ESM_SITE": "SFGPUUMS-------",  # unit: MI signals intelligence (passive ESM)
    "EO_IR_SITE": "SFGPES---------",  # equipment: sensor (EO/IR)
    "JAMMER_SITE": "SFGPUUMSEJ-----",  # unit: EW jamming
}
ASSET = {
    "FIXED_WING": "uav_fixed_wing", "QUAD": "uav_quad", "INTERCEPTOR": "interceptor",
    "RADAR_SITE": "radar", "LAUNCHER_SITE": "launcher", "SHORAD_SITE": "shorad", "DEFENDED_ASSET": "bunker",
    "ESM_SITE": "esm", "EO_IR_SITE": "eo_ir", "JAMMER_SITE": "jammer",
}


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()


def rebuild(meta: dict) -> ScenarioConfig:
    if "scenario_config" in meta:  # M5+: the full ScenarioConfig is embedded (non-gauntlet scenarios)
        cfg = ScenarioConfig.model_validate(meta["scenario_config"])
        cfg.record_telemetry = False
        return cfg
    suite = load_suite(int(meta["tier"]), meta["suite"])
    order = next(o for o in suite["blue_orders"] if o.get("name") == meta["blue_order"])
    blue = {k: v for k, v in order.items() if k not in ("name", "epistemic")}
    return ScenarioConfig.model_validate({
        "name": meta["scenario"], "duration_s": float(suite.get("duration_s", 120)), "dt": 0.02,
        "master_seed": int(meta["seed"]), "terrain": suite.get("terrain") or {}, "blue": blue,
        "red": meta["red_plan"], "wind_mean_mps": [2.0, 0.0], "wind_gust_sigma": 1.0,
        "epistemic": dict(order.get("epistemic") or {}), "record_telemetry": False,
    })


def export(run_dir: Path) -> Path:
    meta = json.loads((run_dir / "meta.json").read_text())
    cfg = rebuild(meta)
    eng = SimEngine(cfg)
    terr = eng.terrain
    hm = np.fromfile(run_dir / "heightmap.bin", np.float32)
    assert hm.size == terr.nx * terr.ny, (hm.size, terr.nx, terr.ny)
    hm_err = float(np.max(np.abs(hm.reshape(terr.nx, terr.ny) - terr.z.astype(np.float32))))
    assert hm_err < 1e-3, f"heightmap mismatch {hm_err}"

    st = eng.state
    fr = pq.read_table(run_dir / "frames.parquet", columns=["t", "entity_id", "x", "y", "z"]).to_pydict()
    t0 = min(fr["t"])
    pos0 = {e: (x, y, z) for t, e, x, y, z in zip(fr["t"], fr["entity_id"], fr["x"], fr["y"], fr["z"]) if t == t0}

    names = {}
    # slots are allocated in spawn order: each Blue site (launchers followed by their magazine), then Red
    site_iter = iter(cfg.blue.sites)
    red_iter = iter(cfg.red.platforms)
    entities = []
    for i in sorted(pos0):
        team = Team(int(st.team[i])).name
        pt = PlatformType(int(st.platform_type[i])).name
        role = Role(int(st.role[i])).name
        if pt == "STATIC":
            name = next(site_iter).name
        elif team == "RED":
            name = next(red_iter).name
        else:
            name = f"ix{i}"
        names[i] = name
        key = pt if pt != "STATIC" else role
        sidc = SIDC.get((team, pt)) or SIDC.get(role, "SUGP-----------")
        d0 = float(np.linalg.norm(np.array(pos0[i]) - st.pos[i]))
        assert d0 < 5.0, f"slot {i} t0 position mismatch {d0:.2f} m"
        entities.append({"slot": int(i), "name": name, "team": team, "platform_type": pt, "role": role,
                         "sidc": sidc, "asset": ASSET.get(key, "generic"), "unit_cost": float(st.unit_cost[i]),
                         "bounding_radius_m": float(st.bounding_radius_m[i])})

    viewsheds = []
    for sid, vs in eng.viewsheds.items():
        g = np.asarray(vs.grid, np.float32)
        viewsheds.append({"slot": int(sid), "name": names.get(sid, str(sid)), "role": Role(int(st.role[sid])).name,
                          "mast_height_m": float(vs.mast_height_m) if hasattr(vs, "mast_height_m") else None,
                          "min_visible_alt_b64": b64(g)})

    events = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines() if x.strip()]
    confirmed = {e["track_id"]: e["t"] for e in events if e["type"] == "TRACK_CONFIRMED"}
    assigned = {}
    for e in events:
        if e["type"] == "INTERCEPTOR_LAUNCH":
            assigned.setdefault(e["track_id"], e["entity_id"])
    esm = [e for e in events if e["type"] == "ESM_BEARING"]
    jam_sites = [e["slot"] for e in entities if e["role"] == "JAMMER_SITE"]

    out = {
        "schema": "cuas-sim/viewer-sidecar/1",
        "source": str(run_dir),
        "scenario": meta["scenario"], "seed": meta["seed"], "blue_order": meta["blue_order"],
        "metrics": meta.get("metrics", {}),
        "terrain": {"nx": int(terr.nx), "ny": int(terr.ny), "res_m": float(terr.res), "x0": float(terr.x0),
                    "y0": float(terr.y0), "zmin": float(terr.z.min()), "zmax": float(terr.z.max()),
                    "layout": "float32 C-order [nx, ny]; index = ix*ny + iy; x = x0 + ix*res, y = y0 + iy*res",
                    "heightmap_max_abs_err_m": hm_err},
        "viewsheds": viewsheds,
        "entities": entities,
        "jammer_bearing_rad": {str(j): float(eng.comms.jam_bearing.get(j, np.pi)) if isinstance(eng.comms.jam_bearing, dict)
                               else float(eng.comms.jam_bearing[j]) for j in jam_sites},
        "jammer_beam_half_rad": float(getattr(eng.comms, "jam_beam_half_rad", 0.0)),
        "jammer_range_m": 8000.0,
        "tracks_meta": {"confirmed_t": {str(k): v for k, v in confirmed.items()},
                        "assigned_effector": {str(k): v for k, v in assigned.items()},
                        "note": "tracks.parquet carries t, track_id, est_xyz, cov_r=trace(P_pos) only; "
                                "confirmation/assignment are joined from events.jsonl"},
        "esm_bearings": esm,
        "validity_envelope": VALIDITY_ENVELOPE,
    }
    if eng.layout is not None:  # M5 installation: static layout for the viewer (+ damage timeline from events)
        out["installation"] = eng.layout.to_viewer()
    p = run_dir / "viewer.json"
    p.write_text(json.dumps(out, default=float))
    print(f"{p}: {len(entities)} entities, {len(viewsheds)} viewsheds, {len(esm)} ESM bearings, hm_err={hm_err:.2e}")
    return p


if __name__ == "__main__":
    for d in sys.argv[1:]:
        export(Path(d))
