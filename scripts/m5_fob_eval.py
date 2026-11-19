"""M5 FOB evaluation: CRN-paired DOE (simple base vs FOB Valley variants) + M2 champion vs Gen-1 on a FOB
variant.

Experiment A (``doe``): the fob_m5 raid against five base arms on identical seeds (Common Random Numbers: the
master seed fixes every named subsystem stream, and the per-seed Red targeting error below is drawn from a
separate
SeedSequence, identical across arms):
  simple            same Blue sites / raid, no installation layer (pre-M5 "point-site" base)
  fob               FOB Valley (56 structures, walls, earthworks, occlusion, fires, services)
  fob_no_occlusion  FOB Valley with structure / wall LOS occlusion switched off (ablation)
  fob_passive       FOB + passive-defence posture (camouflage, decoys, dispersal, hardening, revetments)
  fob_passive_sited fob_passive + masking-aware sensor siting (scripts/m5_siting.py overrides)

Experiment B (``gauntlet``): M2 champion vs Gen-1 Red plans on a FOB scenario *variant* built from the Tier-3
Dev
Blue orders (wcs / salvo / rails / epistemic / DAL weights) with the sites placed at the FOB positions of
fob_m5;
bases {simple, fob, fob_passive}.  The sealed gauntlet suites, checksums and held-out seeds are not used or
modified.

Rows are appended to JSONL (resumable: completed (arm, seed[, plan, order]) keys are skipped).

Usage: .venv/bin/python scripts/m5_fob_eval.py doe --seeds 160 --workers 8
       .venv/bin/python scripts/m5_fob_eval.py gauntlet --seeds 50 --workers 8
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from cuas_sim.core.engine import load_scenario, run_episode
from cuas_sim.io.metrics import print_validity_envelope, red_score
from cuas_sim.red_team.runner import bind_params, build_scenario, load_candidate, verify_manifest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/m5_fob_eval"
FOB = ROOT / "scenarios/fob_m5.yaml"
SITED = yaml.safe_load((ROOT / "scenarios/m5/siting_overrides.yaml").read_text())
PASSIVE = {"base": "fob_valley", "posture": "passive_defense"}
ARMS = {
    "simple": {"installation": None},
    "fob": {"installation": "fob_valley"},
    "fob_no_occlusion": {"installation": {"base": "fob_valley", "occlusion": False}},
    "fob_passive": {"installation": PASSIVE},
    "fob_passive_sited": {"installation": PASSIVE, "sites": SITED["sites"]},
}
# Raid factor.  "mixed" = fob_m5 as written; "decap" = the same 10 airframes re-tasked onto C2 / power / comms
# (TOC x2, generator B x2, generator A, comms tower, SATCOM x2) so the mission-kill MOEs are exercised.
DECAP = {
    "s_toc": [5450, 2600],
    "s_has": [5450, 2600],
    "s_pol": [5720, 2700],
    "q_asp": [5720, 2700],
    "q_gen": [5340, 2560],
    "q_comms": [5505, 2650],
    "s_radar": [5410, 2655],
    "q_launcher": [5410, 2655],
}
AIM_SIGMA_M = 30.0  # per-axis pre-mission targeting error on Red strike aim points (imagery / geolocation)
DOE_SEED_BASE = 51_000
GAUNTLET_SEED_BASE = 52_000


def _row(res, cfg, extra: dict) -> dict:
    m = res.metrics
    inst = m.get("installation") or {}
    mk = inst.get("mission_kill") or {}
    row = {
        **extra,
        "dal_value_destroyed": m["dal_value_destroyed"],
        "dal_sites_destroyed": m["dal_sites_destroyed"],
        "leaker_rate": m["leaker_rate"],
        "leaker_rate_sites": m["leaker_rate_sites"],
        "strike_leak_frac": m["strike_leak_frac"],
        "strike_leak_frac_sites": m["strike_leak_frac_sites"],
        "cer": m["cer"],
        "cer_sites": m["cer_sites"],
        "red_cost": m.get("red_cost"),
        "blue_munitions_cost": m["blue_munitions_cost"],
        "blue_asset_lost_cost": m["blue_asset_lost_cost"],
        "cfit_rate": m.get("cfit_rate", 0.0),
        "red_score": red_score(m),
        "red_score_sites": float(
            m["dal_sites_destroyed"] + 0.25 * m["strike_leak_frac_sites"] - 0.10 * m.get("cfit_rate", 0.0)
        ),
        "red_alive_end": m.get("red_alive_end"),
        "loss_breakdown": m.get("loss_breakdown"),
        "events": {
            k: m["events"].get(k, 0)
            for k in (
                "RED_TERMINAL_LOCK",
                "RED_DECOY_REJECTED",
                "STRUCTURE_HIT",
                "STRUCTURE_DESTROYED",
                "FIRE_START",
                "SECONDARY_DETONATION",
                "MAGAZINE_COOKOFF",
                "SHORAD_BURST",
                "INTERCEPTOR_LAUNCH",
                "DETECT",
                "TRACK_CONFIRMED",
            )
        },
    }
    if inst:
        row.update(
            {
                "mk_power": bool(mk.get("power")),
                "mk_c2_degraded": bool(mk.get("c2_degraded")),
                "mk_c2_lost": bool(mk.get("c2_lost")),
                "mk_comms_lost": bool(mk.get("comms_lost")),
                "structures_destroyed": inst["structures_destroyed"],
                "fires_started": inst["fires_started"],
                "secondary_detonations": inst["secondary_detonations"],
                "decoy_hits": inst.get("decoy_hits", 0),
                "structure_cost_lost": inst["structure_cost_lost"],
                "recovery_h": inst["recovery_h"],
                "service_time_s": inst["service_time_s"],
                "per_structure": inst["per_structure"],
            }
        )
    return row


def _aim_jitter(plan_platforms: list, seed: int) -> None:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 5150])))
    for p in plan_platforms:  # identical draw order for every arm (CRN)
        e = rng.normal(0.0, AIM_SIGMA_M, 2)
        pp = p.get("policy_params") or {}
        if p.get("role") == "strike" and pp.get("target_xy") is not None:
            pp["target_xy"] = [float(pp["target_xy"][0] + e[0]), float(pp["target_xy"][1] + e[1])]


def _doe_episode(payload) -> dict:
    arm, seed = payload[:2]
    raid = payload[2] if len(payload) > 2 else "mixed"
    cfg = load_scenario(FOB)
    a = ARMS[arm]
    cfg.installation = copy.deepcopy(a["installation"])
    cfg.master_seed = int(seed)
    cfg.record_telemetry = False
    for s in cfg.blue.sites:
        o = (a.get("sites") or {}).get(s.name)
        if o:
            s.x, s.y, s.mast_height_m = float(o["x"]), float(o["y"]), float(o["mast_height_m"])
    plats = [p for p in cfg.red.platforms]
    raw = [{"role": p.role, "policy_params": dict(p.policy_params or {})} for p in plats]
    if raid == "decap":
        for p, r in zip(plats, raw):
            if p.name in DECAP:
                r["policy_params"]["target_xy"] = list(map(float, DECAP[p.name]))
    _aim_jitter(raw, seed)
    for p, r in zip(plats, raw):
        p.policy_params = r["policy_params"]
    t0 = time.perf_counter()
    res = run_episode(cfg)
    return _row(
        res,
        cfg,
        {
            "arm": arm,
            "seed": int(seed),
            "raid": raid,
            "wall_s": time.perf_counter() - t0,
            "sim_s": res.metrics.get("sim_time_s", None),
        },
    )


# ----------------------------------------------------------------------------- gauntlet variant
def fob_suite(base: str) -> dict:
    """Tier-3 Dev Blue orders re-sited onto the FOB positions (sealed suites untouched; read-only load)."""
    verify_manifest()
    dev = yaml.safe_load((ROOT / "scenarios/gauntlet/tier3_dev.yaml").read_text())
    fob = load_scenario(FOB)
    fob_sites = {s.role if s.role != "shorad" else s.name: s for s in fob.blue.sites}
    suite = {k: v for k, v in dev.items() if k not in ("blue_orders",)}
    suite.update(
        {
            "suite": f"fob_{base}",
            "read_only": False,
            "duration_s": 200,
            "terrain": fob.terrain,
            "installation": {"simple": None, "fob": "fob_valley", "fob_passive": PASSIVE}[base],
        }
    )
    orders = []
    for o in dev["blue_orders"]:
        o2 = copy.deepcopy(o)
        sites = []
        for s in o["sites"]:
            key = s["role"] if s["role"] != "shorad" else "shorad_valley"
            f = fob_sites.get(key)
            s2 = dict(s)
            if f is not None:
                s2.update({"x": f.x, "y": f.y})
                if f.mast_height_m:
                    s2["mast_height_m"] = f.mast_height_m
            sites.append(s2)
        if not any(s["name"] == "shorad_base" for s in sites):  # FOB keeps its organic base SHORAD
            f = fob_sites["shorad_base"]
            sites.append(
                {
                    "name": "shorad_base",
                    "x": f.x,
                    "y": f.y,
                    "role": "shorad",
                    "unit_cost": f.unit_cost,
                    "vulnerability": "soft",
                    "mast_height_m": f.mast_height_m,
                }
            )
        o2["sites"] = sites
        orders.append(o2)
    suite["blue_orders"] = orders
    return suite


def red_plans() -> dict[str, dict]:
    champ = yaml.safe_load((OUT / "inputs/champion_plan.yaml").read_text())["red"]
    cand = load_candidate(ROOT / "scenarios/candidates/gen01_naive_highdive.yaml")
    tuned = json.loads((OUT / "inputs/gen01_tune.json").read_text())["best_params"]
    return {"champion": champ, "gen01": bind_params(cand["red"], tuned)}


def _g_episode(payload) -> dict:
    base, plan_name, oi, seed = payload
    suite = fob_suite(base)
    plan = red_plans()[plan_name]
    order = suite["blue_orders"][oi]
    cfg = build_scenario(suite, order, plan, seed)
    t0 = time.perf_counter()
    res = run_episode(cfg)
    return _row(
        res,
        cfg,
        {
            "base": base,
            "plan": plan_name,
            "order": order.get("name", str(oi)),
            "seed": int(seed),
            "wall_s": time.perf_counter() - t0,
            "red_platforms": len(plan["platforms"]),
            "red_cost_plan": sum(float(p["unit_cost"]) for p in plan["platforms"]),
        },
    )


def _run(payloads, fn, out_path: Path, key, workers: int) -> None:
    done = set()
    if out_path.exists():
        for ln in out_path.read_text().splitlines():
            if ln.strip():
                done.add(key(json.loads(ln)))
    todo = [p for p in payloads if key(p) not in done]
    print(f"{out_path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool, out_path.open("a") as f:
        for i, row in enumerate(pool.map(fn, todo, chunksize=1)):
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["doe", "gauntlet"])
    ap.add_argument("--seeds", type=int, default=160)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--raid", choices=["mixed", "decap"], default="mixed")
    a = ap.parse_args()
    print_validity_envelope()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "doe":
        seeds = [DOE_SEED_BASE + i for i in range(a.seeds)]
        payloads = [(arm, s, a.raid) for s in seeds for arm in ARMS]
        _run(
            payloads,
            _doe_episode,
            OUT / ("doe_rows.jsonl" if a.raid == "mixed" else f"doe_rows_{a.raid}.jsonl"),
            lambda r: (r[0], r[1]) if isinstance(r, tuple) else (r["arm"], r["seed"]),
            a.workers,
        )
    else:
        n_orders = len(fob_suite("fob")["blue_orders"])
        payloads = [
            (b, pl, oi, GAUNTLET_SEED_BASE + s + 1000 * oi)
            for s in range(a.seeds)
            for oi in range(n_orders)
            for b in ("simple", "fob", "fob_passive")
            for pl in ("gen01", "champion")
        ]
        orders = [o.get("name") for o in fob_suite("fob")["blue_orders"]]
        _run(
            payloads,
            _g_episode,
            OUT / "gauntlet_rows.jsonl",
            lambda r: (
                (r[0], r[1], orders[r[2]], r[3])
                if isinstance(r, tuple)
                else (r["base"], r["plan"], r["order"], r["seed"])
            ),
            a.workers,
        )


if __name__ == "__main__":
    main()
