"""Deterministic heuristic strategy agent: reads aar.json, edits only candidates/ (SPEC §6.4 gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
CAND_DIR = REPO / "scenarios/candidates"
POLICY_DIR = REPO / "src/cuas_sim/policies/red_candidates"


def propose_next_candidate(
    generation: int,
    prev_aar: dict[str, Any],
    prev_candidate_path: Path,
    prev_params: dict[str, float] | None = None,
) -> Path:
    """Write scenarios/candidates/gen{NN}_*.yaml based on AAR loss breakdown.

    Heuristics (deterministic, no LLM):
    - High INTERCEPTOR → add/keep decoy bait, increase wave_offset, two-ship saturation
    - High SHORAD → prefer NOE / lower AGL / offset y
    - High CFIT → reduce dive_pitch, raise cruise/terminal alt bias via param ranges
    - Low DAL / no WARHEAD_EXPENDED → tighten terminal (higher speed, steeper dive)
    - Low leaker → start further east / higher speed ranges
    """
    prev = yaml.safe_load(Path(prev_candidate_path).read_text())
    loss = dict(prev_aar.get("loss_breakdown") or {})
    n = max(int(prev_aar.get("n") or 1), 1)
    ix = loss.get("INTERCEPTOR", 0) / n
    sh = loss.get("SHORAD", 0) / n
    cf = loss.get("CFIT", 0) / n
    wh = loss.get("WARHEAD_EXPENDED", 0) / n
    dal = float(prev_aar.get("dal_mean") or 0.0)
    leak = float(prev_aar.get("leaker_mean") or 0.0)

    style = "wave"
    ranges = dict(prev.get("param_ranges") or {})
    red = json.loads(json.dumps(prev.get("red") or prev))

    # Structural edits
    platforms = list(red.get("platforms") or [])
    has_decoy = any(p.get("role") == "decoy" for p in platforms)

    if sh > 0.4 and generation >= 2:
        style = "noe"
        # Convert strikes to NOE candidate
        for p in platforms:
            if p.get("role") != "strike":
                continue
            p["policy"] = "candidate_noe_strike"
            p["alt_mode"] = "AGL"
            p["platform"] = "AIR_FIXED_WING"
            pp = dict(p.get("policy_params") or {})
            pp["agl_m"] = pp.get("agl_m", 55.0)
            pp["y_offset"] = -120.0 if generation % 2 else 120.0
            p["policy_params"] = pp
            p["desired_alt_m"] = float(pp["agl_m"])
        ranges = {
            "agl_m": [40.0, 75.0],
            "speed": [30.0, 44.0],
            "y_offset": [-200.0, 200.0],
        }
    else:
        for p in platforms:
            if p.get("role") != "strike":
                continue
            p["policy"] = "candidate_wave_strike"
            pp = dict(p.get("policy_params") or {})
            if cf > 0.3:
                ranges["dive_pitch_rad"] = [0.25, 0.50]
                ranges["cruise_alt"] = [1000.0, 1300.0]
            if wh < 0.5 or dal < 0.05:
                ranges["speed"] = [38.0, 50.0]
                ranges["dive_pitch_rad"] = [0.40, 0.70]
                # Push start east for earlier terminal
                p["x"] = min(float(p.get("x", 2400)) + 150.0, 3400.0)
                pp["start_xy"] = [p["x"], p.get("y", 2500)]
            if ix > 0.3:
                ranges["wave_offset_s"] = [2.0, 10.0]
            p["policy_params"] = pp

        if ix > 0.25 and not has_decoy and generation >= 2:
            platforms.insert(
                0,
                {
                    "name": "bait",
                    "platform": "AIR_FIXED_WING",
                    "x": 2300,
                    "y": 3000,
                    "z": 1100,
                    "heading_rad": 0.0,
                    "speed_mps": 30,
                    "role": "decoy",
                    "base_rcs_m2": 0.35,
                    "warhead_mass_kg": 0.5,
                    "bounding_radius_m": 0.8,
                    "unit_cost": 3000,
                    "desired_alt_m": 1100,
                    "policy": "bait",
                    "emit_rf": True,
                    "policy_params": {
                        "target_xy": [5200, 2500],
                        "y_offset": 400,
                        "start_xy": [2300, 3000],
                    },
                },
            )

        # Ensure two-ship saturation by gen 3 if single strike
        strikes = [p for p in platforms if p.get("role") == "strike"]
        if len(strikes) == 1 and generation >= 3:
            clone = json.loads(json.dumps(strikes[0]))
            clone["name"] = strikes[0]["name"] + "_b"
            clone["y"] = float(strikes[0].get("y", 2500)) + 180.0
            pp = dict(clone.get("policy_params") or {})
            pp["start_xy"] = [clone["x"], clone["y"]]
            pp["wave_offset_s"] = 5.0
            clone["policy_params"] = pp
            platforms.append(clone)

    # Seed param midpoints from previous best when available
    if prev_params:
        for p in platforms:
            if p.get("role") != "strike":
                continue
            pp = dict(p.get("policy_params") or {})
            for k, v in prev_params.items():
                if k == "speed":
                    p["speed_mps"] = float(v)
                else:
                    pp[k] = float(v)
            p["policy_params"] = pp

    # Keep within budget
    budget = float(red.get("budget", 50000))
    spent = sum(float(p.get("unit_cost", 0)) for p in platforms)
    while spent > budget and platforms:
        # Drop cheapest decoy first
        decoys = [i for i, p in enumerate(platforms) if p.get("role") == "decoy"]
        if decoys:
            platforms.pop(decoys[0])
        else:
            platforms.pop()
        spent = sum(float(p.get("unit_cost", 0)) for p in platforms)

    red["platforms"] = platforms
    red["budget"] = budget
    red.setdefault("emcon", "silent")

    # Default ranges if empty
    if not ranges:
        ranges = {
            "dive_pitch_rad": [0.30, 0.65],
            "cruise_alt": [950.0, 1250.0],
            "speed": [34.0, 48.0],
            "wave_offset_s": [0.0, 8.0],
        }

    out = {
        "name": f"gen{generation:02d}_{style}",
        "param_ranges": ranges,
        "red": red,
        "notes": {
            "from_generation": generation - 1,
            "loss_rates": {"INTERCEPTOR": ix, "SHORAD": sh, "CFIT": cf, "WARHEAD": wh},
            "prev_dal": dal,
            "prev_leaker": leak,
            "style": style,
        },
    }
    path = CAND_DIR / f"gen{generation:02d}_{style}.yaml"
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    return path


def run_autonomous_loop(
    n_generations: int = 5,
    out_root: Path | None = None,
    tier: int = 3,
    n_tune_trials: int = 5,
    n_dev_seeds: int = 2,
    n_heldout_seeds: int = 2,
) -> dict:
    """≥5-generation loop; only writes candidates/ (+ run artifacts under out_root)."""
    from cuas_sim.red_team.runner import run_generation

    out_root = Path(out_root or (REPO / "runs/m2_gauntlet"))
    out_root.mkdir(parents=True, exist_ok=True)
    leaderboard = out_root / "leaderboard.jsonl"
    if leaderboard.exists():
        leaderboard.unlink()

    cand = CAND_DIR / "gen01_wave.yaml"
    history = []
    prev_aar = {}
    prev_params = {}
    best_score = -1e18
    champion_gen = 1

    for g in range(1, n_generations + 1):
        if g > 1:
            cand = propose_next_candidate(g, prev_aar, cand, prev_params)
        gen_dir = out_root / f"gen{g:02d}"
        record = g in (1, n_generations)  # Gen-1 and final for M3 telemetry
        result = run_generation(
            cand,
            gen_dir,
            generation=g,
            tier=tier,
            n_tune_trials=n_tune_trials,
            n_dev_seeds=n_dev_seeds,
            n_heldout_seeds=n_heldout_seeds,
            record_telemetry=record,
            method="optuna",
        )
        score = float(result["heldout"]["score"]["mean"])
        prev_aar = json.loads((gen_dir / "aar.json").read_text())
        prev_params = result["tune"]["best_params"]
        history.append(
            {
                "generation": g,
                "candidate": cand.name,
                "score": score,
                "leaker": result["heldout"]["leaker"]["p"],
                "dal": result["heldout"]["dal"]["mean"],
                "loss": prev_aar.get("loss_breakdown"),
            }
        )
        if score >= best_score:
            best_score = score
            champion_gen = g
            # Snapshot champion plan
            (out_root / "champion_plan.yaml").write_text(
                yaml.safe_dump({"red": result["best_plan"], "params": prev_params}, sort_keys=False)
            )

    # Re-record champion if not already final gen
    summary = {
        "n_generations": n_generations,
        "history": history,
        "champion_generation": champion_gen,
        "champion_score": best_score,
        "leaderboard": str(leaderboard),
        "gen1_replay": str(out_root / "gen01" / "replay"),
        "champion_replay": str(out_root / f"gen{champion_gen:02d}" / "replay"),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
