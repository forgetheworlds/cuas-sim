"""Milestone M2 gauntlet seal, pre-run contract gate, and AAR compiler contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from cuas_sim.red_team.aar import compile_aar
from cuas_sim.red_team.gauntlet import (
    GAUNTLET_DIR,
    TIER_NAMES,
    load_gauntlet_suite,
    verify_gauntlet_seal,
)
from cuas_sim.red_team.runner import run_pre_contract_gate

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.contract
def test_gauntlet_seal_and_heldout_disjoint() -> None:
    """Gauntlet SHA-256 seal verifies, all 3 tiers load, and Tier 3 dev/heldout are disjoint."""
    seal_ok, errors = verify_gauntlet_seal()
    assert seal_ok, f"Gauntlet seal errors: {errors}"
    assert errors == []

    suites = {
        (tier, split): load_gauntlet_suite(tier, split)
        for tier in TIER_NAMES
        for split in ("dev", "heldout")
    }
    for (tier, split), suite in suites.items():
        assert suite.tier == tier
        assert suite.split == split
        assert len(suite.blue_orders) >= 1
        assert len(suite.seeds) >= 1

    dev = suites[("tier3", "dev")]
    held = suites[("tier3", "heldout")]
    assert set(dev.seeds).isdisjoint(held.seeds)
    assert dev.base_scenario.terrain.terrain_seed != held.base_scenario.terrain.terrain_seed

    dev_orders = yaml.safe_load(
        (GAUNTLET_DIR / "tier3_dev_orders.yaml").read_text(encoding="utf-8")
    )
    held_orders = yaml.safe_load(
        (GAUNTLET_DIR / "heldout_orders.yaml").read_text(encoding="utf-8")
    )
    dev_labels = {v["label"] for v in dev_orders["blue_order_variants"]}
    held_labels = {v["label"] for v in held_orders["blue_order_variants"]}
    assert dev_labels and held_labels
    assert dev_labels.isdisjoint(held_labels)

    dev_sites = {(s.name, s.pos_xy_m) for o in dev.blue_orders for s in o.sites}
    held_sites = {(s.name, s.pos_xy_m) for o in held.blue_orders for s in o.sites}
    assert dev_sites.isdisjoint(held_sites)


@pytest.mark.contract
def test_pre_run_contract_gate_speed_and_rejections(tmp_path: Path) -> None:
    """Pre-run contract gate passes champion in < 2 s and rejects sandbox/budget/schema faults."""
    champ_yaml = _REPO_ROOT / "scenarios" / "candidates" / "strategist_gen6.yaml"
    res_ok = run_pre_contract_gate(champ_yaml, budget_cap=250000.0)
    assert res_ok.passed, f"Unexpected gate failure: {res_ok.errors}"
    assert res_ok.elapsed_s < 2.0
    assert all(res_ok.checks.values())

    # (a) Candidate policy importing cuas_sim.core.state
    bad_policy = tmp_path / "bad_policy.py"
    bad_policy.write_text("import cuas_sim.core.state\n", encoding="utf-8")
    res_ast = run_pre_contract_gate(
        champ_yaml,
        candidate_policy_paths=[bad_policy],
        budget_cap=250000.0,
    )
    assert not res_ast.passed
    assert not res_ast.checks["ast_sandbox"]
    assert any("cuas_sim.core.state" in err for err in res_ast.errors)

    # (b) Over-budget candidate YAML (> 250,000.0)
    over_budget_yaml = tmp_path / "over_budget.yaml"
    over_budget_yaml.write_text(
        yaml.safe_dump(
            {
                "red": {
                    "budget_limit": 250000.0,
                    "intel_sigma_m": 300.0,
                    "groups": [
                        {
                            "name": "too_many",
                            "count": 20,
                            "platform": "AIR_FIXED_WING",
                            "role": "STRIKE",
                            "policy": "red.waypoint_strike",
                            "start_xy_m": [-1000.0, 0.0],
                            "speed_mps": 45.0,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    res_budget = run_pre_contract_gate(over_budget_yaml, budget_cap=250000.0)
    assert not res_budget.passed
    assert not res_budget.checks["schema_budget_physics"]

    # (c) Out-of-envelope speed (> 200 m/s) and invalid schema
    bad_speed_yaml = tmp_path / "bad_speed.yaml"
    bad_speed_yaml.write_text(
        yaml.safe_dump(
            {
                "red": {
                    "budget_limit": 250000.0,
                    "groups": [
                        {
                            "name": "supersonic",
                            "count": 1,
                            "platform": "AIR_FIXED_WING",
                            "role": "STRIKE",
                            "policy": "red.waypoint_strike",
                            "start_xy_m": [-1000.0, 0.0],
                            "speed_mps": 250.0,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    res_speed = run_pre_contract_gate(bad_speed_yaml, budget_cap=250000.0)
    assert not res_speed.passed
    assert not res_speed.checks["schema_budget_physics"]


@pytest.mark.contract
def test_aar_compiler_compact_schema(tmp_path: Path) -> None:
    """compile_aar produces compact kill-chain JSON without dumping 50 Hz trajectories."""
    run_dir = tmp_path / "mini_bundle"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "scenario_name": "mini_aar_test",
                "master_seed": 7,
                "ticks": 20,
                "dt": 0.02,
                "entities": [
                    {
                        "entity_id": 0,
                        "team": "BLUE",
                        "name": "radar_east",
                        "role": "RADAR_SITE",
                        "platform_type": "STATIC_SITE",
                        "pos_xy_m": [700.0, 0.0],
                    },
                    {
                        "entity_id": 1,
                        "team": "RED",
                        "name": "strike_0",
                        "role": "STRIKE",
                        "platform_type": "AIR_FIXED_WING",
                        "warhead_mass_kg": 12.0,
                    },
                ],
                "scenario": {"blue": {"sites": []}, "red": {"groups": []}},
                "viewsheds": {"sites": []},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "episode": {
                    "dal_value_destroyed": 0.25,
                    "p_penetrate": 0.0,
                    "cfit_rate": 0.0,
                    "interceptors_launched": 1,
                    "shorad_bursts": 0,
                    "blue_munitions_cost": 25000.0,
                    "cer": 1.667,
                    "t_end": 0.4,
                }
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"t": 0.10, "type": "DETECT", "slot": 0, "other": 1}),
                json.dumps(
                    {"t": 0.36, "type": "ENTITY_DESTROYED", "slot": 1, "cause": "PROX_FRAG"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    n_ticks = 20
    pq.write_table(
        pa.table(
            {
                "t": pa.array([i * 0.02 for i in range(n_ticks)], type=pa.float64()),
                "entity_id": pa.array([1] * n_ticks, type=pa.int32()),
                "x": pa.array([-500.0 + i * 1.0 for i in range(n_ticks)], type=pa.float64()),
                "y": pa.array([0.0] * n_ticks, type=pa.float64()),
                "z": pa.array([150.0] * n_ticks, type=pa.float64()),
                "alive": pa.array([True] * (n_ticks - 1) + [False], type=pa.bool_()),
                "energy": pa.array([1.0] * n_ticks, type=pa.float32()),
                "comms_linked": pa.array([True] * 10 + [False] * 10, type=pa.bool_()),
                "gnss_jammed": pa.array([False] * 10 + [True] * 10, type=pa.bool_()),
            }
        ),
        run_dir / "frames.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "track_id": pa.array([1, 2], type=pa.int32()),
                "confirmed": pa.array([True, False], type=pa.bool_()),
                "is_false_track": pa.array([False, True], type=pa.bool_()),
            }
        ),
        run_dir / "tracks.parquet",
    )

    aar = compile_aar(run_dir)
    aar_path = run_dir / "aar.json"
    assert aar_path.exists()

    expected_keys = {
        "scenario_name",
        "master_seed",
        "ticks",
        "t_end",
        "dal_value_destroyed",
        "p_penetrate",
        "cfit_rate",
        "loss_breakdown",
        "first_detecting_sensor",
        "unmask_to_intercept_margin_s",
        "comms_uptime_frac",
        "gnss_drift_m",
        "blue_expenditure",
        "tracker_summary",
        "diagnostics_hints",
        "scientific_framing",
        "model_validity_envelope",
    }
    assert expected_keys.issubset(aar.keys())
    assert aar["loss_breakdown"]["counts"]["INTERCEPTOR"] == 1
    assert aar["first_detecting_sensor"]["counts"]["RADAR"] == 1
    assert aar["gnss_drift_m"]["max"] > 0.0
    assert aar["tracker_summary"] == {"confirmed_tracks": 1, "false_tracks": 1}
    assert len(aar["first_detecting_sensor"]["per_entity"]) == 1
    assert aar_path.stat().st_size < 16384
