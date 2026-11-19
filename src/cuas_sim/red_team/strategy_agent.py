"""Deterministic heuristic strategy agent for the M2 gate (SPEC §6.4).

It reads only the *Dev*-suite ``aar.json`` of the current champion plus the scalar Held-Out promotion
results, and writes new candidates exclusively under ``scenarios/candidates/`` (structure + tunable
ranges).  Continuous values are left to the CRN tuner.  It is a rule-based stand-in for an LLM agent:

1. Diagnose the champion's dominant failure modes from the AAR (loss breakdown by role, per-site damage,
   CFIT, unused budget).
2. Map each diagnosis to a structural mutation from a fixed catalogue (add a radiating decoy, re-route the
   approach azimuth / add a dogleg around SHORAD, raise the low-level band, switch profile, add an FPV quad
   on the least-damaged DAL site, stagger waves).
3. Propose the highest-priority mutation not yet tried on this champion; if the Held-Out score does not
   improve, the champion is kept and the next mutation is tried (hill-climbing over structure).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
CAND_DIR = REPO / "scenarios/candidates"
BUDGET = 50000.0

FW_STRIKE = {
    "platform": "AIR_FIXED_WING",
    "role": "strike",
    "base_rcs_m2": 0.05,
    "warhead_mass_kg": 8.0,
    "bounding_radius_m": 0.9,
    "unit_cost": 18000,
    "heading_rad": 0.0,
}
QUAD_STRIKE = {
    "platform": "AIR_QUADCOPTER",
    "role": "strike",
    "base_rcs_m2": 0.03,
    "micro_doppler_rcs": 0.025,
    "warhead_mass_kg": 2.0,
    "bounding_radius_m": 0.4,
    "unit_cost": 6000,
    "heading_rad": 0.0,
}
FW_DECOY = {
    "platform": "AIR_FIXED_WING",
    "role": "decoy",
    "base_rcs_m2": 0.35,
    "warhead_mass_kg": 0.0,
    "bounding_radius_m": 0.8,
    "unit_cost": 3000,
    "heading_rad": 0.0,
    "emit_rf": True,
}


def _strike(name, kind, y, target, profile="high", tag=""):
    base = copy.deepcopy(FW_STRIKE if kind == "fw" else QUAD_STRIKE)
    t = tag or name
    high = profile == "high"
    pp = {
        "profile": profile,
        "alt": f"${t}_alt" if not high else "$cruise_alt",
        "approach_az_deg": f"${t}_az",
        "dogleg_y": f"${t}_dogleg",
        "delay_s": f"${t}_delay",
        "dive_commit_rad": "$dive_commit" if high else 0.3,
    }
    base.update(
        {
            "name": name,
            "x": 1900.0,
            "y": y,
            "z": "$cruise_alt" if high else (720.0 if kind == "fw" else 700.0),
            "speed_mps": "$fw_speed" if kind == "fw" else "$quad_speed",
            "alt_mode": "ASL" if high else "AGL",
            "desired_alt_m": "$cruise_alt" if high else f"${t}_alt",
            "policy": "cand_strike",
            "target": target,
            "policy_params": pp,
        }
    )
    return base


def _ranges_for(p: dict, ranges: dict) -> None:
    pp = p["policy_params"]
    t = pp["approach_az_deg"][1:-3]
    ranges.setdefault(f"{t}_az", [150.0, 210.0])
    ranges.setdefault(f"{t}_dogleg", [-300.0, 300.0])
    ranges.setdefault(f"{t}_delay", [0.0, 8.0])
    if pp["profile"] == "high":
        ranges.setdefault("cruise_alt", [1100.0, 1350.0])
        ranges.setdefault("dive_commit", [0.3, 0.9])
    else:
        ranges.setdefault(f"{t}_alt", [40.0, 90.0])
    if p["platform"] == "AIR_FIXED_WING":
        ranges.setdefault("fw_speed", [34.0, 50.0])
    else:
        ranges.setdefault("quad_speed", [20.0, 30.0])


def _prune_ranges(cand: dict) -> None:
    text = yaml.safe_dump(cand["red"])
    cand["param_ranges"] = {k: v for k, v in cand["param_ranges"].items() if f"${k}" in text}


def _cost(cand: dict) -> float:
    return float(sum(float(p["unit_cost"]) for p in cand["red"]["platforms"]))


def initial_candidate() -> dict:
    """Gen-1: naive simultaneous two-ship High-Dive on the radar (what a first-cut planner would try)."""
    cand = {
        "name": "gen01_naive_highdive",
        "param_ranges": {},
        "red": {
            "budget": BUDGET,
            "emcon": "silent",
            "platforms": [
                _strike("s1", "fw", 2450.0, "radar", tag="s1"),
                _strike("s2", "fw", 2600.0, "radar", tag="s2"),
            ],
        },
    }
    for p in cand["red"]["platforms"]:
        _ranges_for(p, cand["param_ranges"])
    return cand


# ----------------------------------------------------------------------------- diagnosis + mutations
def diagnose(aar: dict, cand: dict) -> list[tuple[str, float]]:
    """Return (mutation_name, priority) sorted by priority (higher first)."""
    lf = aar.get("loss_frac", {})
    by_role = aar.get("loss_by_role", {})
    strike = by_role.get("strike", {})
    n_strike = max(sum(strike.values()), 1)
    ix_strike = strike.get("INTERCEPTOR", 0) / n_strike
    sh_strike = strike.get("SHORAD", 0) / n_strike
    cfit = lf.get("CFIT", 0.0)
    dmg = aar.get("mean_damage_by_site_role", {})
    slack = BUDGET - _cost(cand)
    targets = [p.get("target") for p in cand["red"]["platforms"] if p["role"] == "strike"]
    n_decoy = sum(1 for p in cand["red"]["platforms"] if p["role"] == "decoy")
    out: list[tuple[str, float]] = []
    if "launcher" not in targets:
        out.append(("retarget_second_strike_launcher", 0.9 if dmg.get("radar", 0) > 0.5 else 0.3))
    if ix_strike > 0.05 and n_decoy < 2 and slack >= 3000:
        out.append(("add_radiating_decoy", 0.5 + ix_strike))
    if sh_strike > 0.08:
        out.append(("reroute_around_shorad", 0.4 + sh_strike))
    if cfit > 0.04:
        out.append(("raise_low_band", 0.3 + cfit))
    if slack >= 6000:
        weakest = min(("radar", "launcher"), key=lambda r: dmg.get(r, 0.0))
        out.append((f"add_fpv_quad_{weakest}", 0.45 + 0.2 * (1.0 - min(dmg.get(weakest, 0.0), 1.0))))
    if len(targets) >= 2:
        out.append(("stagger_waves", 0.2))
        out.append(("switch_one_strike_low", 0.15 + sh_strike))
    applied = set(cand.get("lineage", []))
    out = [kv for kv in out if kv[0] not in (applied & IDEMPOTENT)]  # re-applying would be a no-op
    out.sort(key=lambda kv: -kv[1])
    return out


IDEMPOTENT = {"retarget_second_strike_launcher", "reroute_around_shorad", "raise_low_band", "stagger_waves"}


def mutate(cand: dict, mutation: str) -> dict:
    c = copy.deepcopy(cand)
    c["lineage"] = list(c.get("lineage", [])) + [mutation]
    plats = c["red"]["platforms"]
    strikes = [p for p in plats if p["role"] == "strike"]
    if mutation == "retarget_second_strike_launcher":
        strikes[-1]["target"] = "launcher"
    elif mutation == "add_radiating_decoy":
        k = sum(1 for p in plats if p["role"] == "decoy") + 1
        d = copy.deepcopy(FW_DECOY)
        d.update(
            {
                "name": f"decoy{k}",
                "x": 1900.0,
                "y": 2900.0 + 200.0 * (k - 1),
                "z": 1150.0,
                "speed_mps": f"$decoy{k}_speed",
                "alt_mode": "ASL",
                "desired_alt_m": 1150.0,
                "policy": "cand_decoy",
                "target": "radar",
                "policy_params": {
                    "alt": 1150.0,
                    "lateral_m": f"$decoy{k}_lateral",
                    "delay_s": 0.0,
                    "standoff_m": f"$decoy{k}_standoff",
                },
            }
        )
        plats.insert(0, d)
        c["param_ranges"].update(
            {
                f"decoy{k}_speed": [26.0, 40.0],
                f"decoy{k}_lateral": [-500.0, 500.0],
                f"decoy{k}_standoff": [0.0, 900.0],
            }
        )
        # strikes trail the decoy so it is engaged first
        for p in strikes:
            t = p["policy_params"]["delay_s"][1:]
            c["param_ranges"][t] = [4.0, 20.0]
    elif mutation == "reroute_around_shorad":
        for p in strikes:
            t = p["policy_params"]["approach_az_deg"][1:]
            c["param_ranges"][t] = [90.0, 270.0]  # allow approach from north or south of the valley
            d = p["policy_params"]["dogleg_y"][1:]
            c["param_ranges"][d] = [-900.0, 900.0]
    elif mutation == "raise_low_band":
        for k, v in list(c["param_ranges"].items()):
            if k.endswith("_alt"):
                c["param_ranges"][k] = [max(v[0], 70.0), max(v[1], 130.0)]
    elif mutation.startswith("add_fpv_quad_"):
        target = mutation.rsplit("_", 1)[1]
        k = sum(1 for p in plats if p["platform"] == "AIR_QUADCOPTER") + 1
        q = _strike(f"q{k}", "quad", 2200.0 + 150.0 * k, target, profile="low", tag=f"q{k}")
        plats.append(q)
        _ranges_for(q, c["param_ranges"])
    elif mutation == "stagger_waves":
        for i, p in enumerate(strikes):
            t = p["policy_params"]["delay_s"][1:]
            lo, hi = c["param_ranges"].get(t, [0.0, 8.0])
            c["param_ranges"][t] = [lo + 6.0 * i, hi + 10.0 * i]
    elif mutation == "switch_one_strike_low":
        s = next((p for p in strikes if p["policy_params"]["profile"] == "high"), None)
        if s is not None:
            tag = s["name"]
            new = _strike(
                s["name"],
                "fw" if s["platform"] == "AIR_FIXED_WING" else "quad",
                s["y"],
                s["target"],
                profile="low",
                tag=tag,
            )
            plats[plats.index(s)] = new
            _ranges_for(new, c["param_ranges"])
    else:
        raise ValueError(mutation)
    while _cost(c) > BUDGET:  # keep within budget: drop the newest quad, then decoys
        drop = next((p for p in reversed(plats) if p["platform"] == "AIR_QUADCOPTER"), None) or next(
            (p for p in plats if p["role"] == "decoy"), None
        )
        if drop is None:
            break
        plats.remove(drop)
    _prune_ranges(c)
    return c


def propose_next_candidate(
    generation: int, champion: dict, champion_aar: dict, tried: set[str]
) -> tuple[dict, str]:
    for name, _prio in diagnose(champion_aar, champion):
        if name not in tried:
            c = mutate(champion, name)
            c["name"] = f"gen{generation:02d}_{name}"
            c["notes"] = {
                "parent": champion["name"],
                "mutation": name,
                "diagnosis": diagnose(champion_aar, champion),
                "aar_digest": {
                    k: champion_aar.get(k)
                    for k in (
                        "score_mean",
                        "dal_mean",
                        "loss_frac",
                        "loss_by_role",
                        "mean_damage_by_site_role",
                    )
                },
            }
            return c, name
    c = copy.deepcopy(champion)  # catalogue exhausted: re-tune champion with widened ranges
    for k, (lo, hi) in c["param_ranges"].items():
        w = 0.15 * (hi - lo)
        c["param_ranges"][k] = [lo - w if not k.endswith(("_alt", "_speed", "_delay")) else lo, hi + w]
    c["name"] = f"gen{generation:02d}_retune"
    return c, "retune"


def write_candidate(cand: dict) -> Path:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    path = CAND_DIR / f"{cand['name']}.yaml"
    path.write_text(yaml.safe_dump(cand, sort_keys=False))
    return path


# ----------------------------------------------------------------------------- autonomous loop
def run_autonomous_loop(
    n_generations: int = 6,
    out_root: Path | None = None,
    tier: int = 3,
    n_tune_trials: int = 10,
    n_dev_seeds: int = 3,
    n_dev_eval_seeds: int = 6,
    n_heldout_seeds: int = 12,
    workers: int = 8,
    method: str = "optuna",
) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    from cuas_sim.io.metrics import mean_ci
    from cuas_sim.red_team.runner import _git_sha, promote, record_replay, run_generation

    def rel(p: Path) -> str:
        try:
            return str(Path(p).resolve().relative_to(REPO))
        except ValueError:
            return str(p)

    out_root = Path(out_root or (REPO / "runs/m2_gauntlet"))
    out_root.mkdir(parents=True, exist_ok=True)
    lb = out_root / "leaderboard.jsonl"
    if lb.exists():
        lb.unlink()
    start_sha = _git_sha()
    history: list[dict] = []
    champion = champion_aar = champion_plan = None
    champion_score = None
    champion_scores = None
    champion_gen = 0
    tried: set[str] = set()
    gen1_plan = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for g in range(1, n_generations + 1):
            if g == 1:
                cand, mutation = initial_candidate(), "initial"
            else:
                cand, mutation = propose_next_candidate(g, champion, champion_aar, tried)
                tried.add(mutation)
            path = write_candidate(cand)
            res = run_generation(
                path,
                out_root / f"gen{g:02d}",
                generation=g,
                tier=tier,
                n_tune_trials=n_tune_trials,
                n_dev_seeds=n_dev_seeds,
                n_dev_eval_seeds=n_dev_eval_seeds,
                n_heldout_seeds=n_heldout_seeds,
                method=method,
                pool=pool,
                champion_score=champion_score,
            )
            row = res["row"]
            row["mutation"] = mutation
            # Harness-side promotion (agent never sees these): CRN paired difference vs the champion on the
            # identical sealed Held-Out (order, seed) grid; promote iff the paired mean improvement is > 0.
            sealed = out_root / f"gen{g:02d}" / "sealed_heldout" / "heldout_aars.jsonl"
            scores = np.array(
                [json.loads(x)["metrics"]["red_score"] for x in sealed.read_text().splitlines() if x]
            )
            if champion_scores is None:
                promoted, diff = True, None
            else:
                d = scores - champion_scores
                m, lo, hi = mean_ci(d)
                diff = {"mean": m, "ci95": [lo, hi]}
                promoted = bool(m > 0.0)
            res["promoted"] = row["promoted"] = promoted
            row["paired_diff_vs_champion"] = diff
            if g == 1:
                gen1_plan = res["plan"]
            if res["promoted"]:
                champion, champion_plan = cand, res["plan"]
                # the agent reads the Dev AAR from disk — the only AAR it is ever given
                champion_aar = json.loads((out_root / f"gen{g:02d}" / "aar.json").read_text())
                champion_score, champion_gen = res["heldout_score"], g
                champion_scores = scores
                tried = set()  # new champion: reopen the catalogue
            row["champion_generation"] = champion_gen
            row["champion_score"] = champion_score
            promote(lb, row)
            history.append(
                {
                    "generation": g,
                    "candidate": row["candidate"],
                    "mutation": mutation,
                    "heldout_score": row["score_mean"],
                    "heldout_ci95": row["score_ci95"],
                    "dal": row["dal_mean"],
                    "worst_blue": row["worst_case_blue_score"],
                    "dev_score": row["dev_score_mean"],
                    "promoted": res["promoted"],
                    "champion_score": champion_score,
                    "cost": row["red_cost"],
                    "paired_diff_vs_champion": diff,
                }
            )
            print(
                f"  gen{g:02d} {row['candidate']:<40s} heldout={row['score_mean']:.3f} "
                f"[{row['score_ci95'][0]:.3f},{row['score_ci95'][1]:.3f}] dal={row['dal_mean']:.3f} "
                f"worst={row['worst_case_blue_score']:.3f} dev={row['dev_score_mean']:.3f} "
                "Δ="
                f"{'—' if diff is None else '{:+.3f} [{:+.3f},{:+.3f}]'.format(diff['mean'], *diff['ci95'])} "
                f"{'PROMOTED' if res['promoted'] else 'rejected'}",
                flush=True,
            )
    # Replays for the M3 viewer (same sealed Held-Out Boss order + seed for both)
    r1 = record_replay(tier, gen1_plan, out_root / "replays/gen01")
    rc = record_replay(tier, champion_plan, out_root / f"replays/champion_gen{champion_gen:02d}")
    (out_root / "champion_plan.yaml").write_text(
        yaml.safe_dump({"generation": champion_gen, "red": champion_plan}, sort_keys=False)
    )
    rows = [json.loads(x) for x in lb.read_text().splitlines()]
    for r in rows:
        if r["generation"] == 1:
            r["replay_pointer"] = rel(r1)
        if r["generation"] == champion_gen:
            r["replay_pointer"] = rel(rc)
    lb.write_text("\n".join(json.dumps(r, default=float) for r in rows) + "\n")
    summary = {
        "n_generations": n_generations,
        "tier": tier,
        "start_git_sha": start_sha,
        "history": history,
        "champion_generation": champion_gen,
        "champion_score": champion_score,
        "gen1_score": history[0]["heldout_score"],
        "leaderboard": rel(lb),
        "gen1_replay": rel(r1),
        "champion_replay": rel(rc),
        "budgets": {
            "n_tune_trials": n_tune_trials,
            "n_dev_seeds": n_dev_seeds,
            "n_dev_eval_seeds": n_dev_eval_seeds,
            "n_heldout_seeds": n_heldout_seeds,
        },
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
