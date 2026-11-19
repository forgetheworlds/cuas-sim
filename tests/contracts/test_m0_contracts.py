"""Milestone M0 architectural, determinism, reset, parity, numeric, and CFIT contract tests."""

from __future__ import annotations

from pathlib import Path

import importlinter.api as il_api
import numpy as np
import pyarrow.parquet as pq
import pyarrow.types as pat
import pytest

from cuas_sim.command import blue_fire_control, observation
from cuas_sim.command.observation import build_effector_view, eval_effector_gates
from cuas_sim.command.picture import TacticalPicture
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    C2LatencyConfig,
    LauncherConfig,
    RadarConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SimConfig,
    SiteConfig,
    TerrainConfig,
    WcsMode,
)
from cuas_sim.core.engine import Engine
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.io import metrics
from cuas_sim.io.metrics import logical_hash
from cuas_sim.io.telemetry import write_run_bundle
from cuas_sim.systems import guidance

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fast_engagement_scenario(t_max: float = 10.0) -> Scenario:
    return Scenario(
        name="m0_contract_fast",
        sim=SimConfig(dt=0.02, t_max=t_max, policy_hz=10, record_telemetry=True),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-2000.0, 2000.0, -2000.0, 2000.0),
            grid_res_m=100.0,
            ridge_x_m=-200.0,
            ridge_height_m=120.0,
            valley_width_m=800.0,
            flank_slope=0.15,
            roughness_m=5.0,
            terrain_seed=11,
        ),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_FREE,
            tracker_m=2,
            tracker_n=3,
            c2_latency=C2LatencyConfig(mu_log=-1.6, sigma_log=0.1, min_s=0.05, max_s=0.3),
            sites=[
                SiteConfig(
                    name="radar_1",
                    pos_xy_m=(300.0, 0.0),
                    role="RADAR_SITE",
                    dal_weight=0.4,
                    radar=RadarConfig(
                        enabled=True,
                        scan_hz=5.0,
                        k_radar=3.0e14,
                        lambda_fa=0.2,
                        r_max_m=5000.0,
                    ),
                ),
                SiteConfig(
                    name="launcher_1",
                    pos_xy_m=(350.0, 50.0),
                    role="LAUNCHER_SITE",
                    dal_weight=0.3,
                    launcher=LauncherConfig(
                        enabled=True,
                        rails=2,
                        ammo=4,
                        cooldown_s=1.0,
                        r_min_m=100.0,
                        r_max_m=4000.0,
                    ),
                ),
                SiteConfig(
                    name="bunker_1",
                    pos_xy_m=(600.0, 0.0),
                    role="COMMAND_BUNKER",
                    dal_weight=0.3,
                    vuln_class="HARDENED_COMMAND_BUNKER",
                ),
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=20.0,
            groups=[
                RedGroup(
                    name="strike_1",
                    count=2,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-600.0, 0.0),
                    start_alt_m=250.0,
                    alt_mode="AGL",
                    speed_mps=50.0,
                    waypoints_xy_m=[(-200.0, 0.0), (600.0, 0.0)],
                    base_rcs_m2=0.1,
                    policy_params={"target_site": "bunker_1"},
                )
            ],
        ),
    )


@pytest.fixture(scope="module")
def fast_compiled():
    return compile_scenario(_make_fast_engagement_scenario())


@pytest.mark.contract
def test_import_linter_truth_isolation_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """import-linter truth isolation contract must remain KEPT."""
    monkeypatch.chdir(REPO_ROOT)
    passed = il_api.use_cases.lint_imports(
        config_filename=str(REPO_ROOT / "pyproject.toml"),
        no_logo=True,
    )
    assert passed


@pytest.mark.contract
def test_logical_parquet_determinism_and_no_nan_inf(
    tmp_path: Path,
    fast_compiled: object,
) -> None:
    """Identical master_seed yields identical logical_hash; different seed differs; zero NaN/Inf."""
    compiled = fast_compiled

    dir_s1_a = tmp_path / "s1_a"
    dir_s1_b = tmp_path / "s1_b"
    dir_s2 = tmp_path / "s2"

    res1_a = Engine(compiled, record_telemetry=True).run_episode(master_seed=1)
    write_run_bundle(dir_s1_a, compiled, res1_a)

    res1_b = Engine(compiled, record_telemetry=True).run_episode(master_seed=1)
    write_run_bundle(dir_s1_b, compiled, res1_b)

    res2 = Engine(compiled, record_telemetry=True).run_episode(master_seed=2)
    write_run_bundle(dir_s2, compiled, res2)

    hash_1a = logical_hash(dir_s1_a)
    hash_1b = logical_hash(dir_s1_b)
    hash_2 = logical_hash(dir_s2)

    assert hash_1a == hash_1b
    assert hash_1a != hash_2

    # Verify zero NaN/Inf in 50 Hz frames.parquet and tracks.parquet floating columns
    frames_tbl = pq.read_table(dir_s1_a / "frames.parquet")
    tracks_tbl = pq.read_table(dir_s1_a / "tracks.parquet")
    assert frames_tbl.num_rows > 0
    assert tracks_tbl.num_rows > 0

    for tbl in (frames_tbl, tracks_tbl):
        for col_name in tbl.column_names:
            col = tbl[col_name]
            if pat.is_floating(col.type):
                arr = col.to_numpy(zero_copy_only=False)
                assert np.all(np.isfinite(arr)), f"Non-finite values in column {col_name}"


@pytest.mark.contract
def test_multi_episode_reset_isolation(tmp_path: Path, fast_compiled: object) -> None:
    """Running episode B after episode A on one Engine matches a fresh Engine on episode B."""
    compiled = fast_compiled

    reused_engine = Engine(compiled, record_telemetry=True)
    _ = reused_engine.run_episode(master_seed=11)
    res_b_reused = reused_engine.run_episode(master_seed=7)
    dir_reused = tmp_path / "reused_b"
    write_run_bundle(dir_reused, compiled, res_b_reused)

    fresh_engine = Engine(compiled, record_telemetry=True)
    res_b_fresh = fresh_engine.run_episode(master_seed=7)
    dir_fresh = tmp_path / "fresh_b"
    write_run_bundle(dir_fresh, compiled, res_b_fresh)

    assert logical_hash(dir_reused) == logical_hash(dir_fresh)
    assert res_b_reused.metrics == res_b_fresh.metrics
    assert res_b_reused.events == res_b_fresh.events


@pytest.mark.contract
def test_unified_can_engage_identity_and_behavioral_parity() -> None:
    """observation, blue_fire_control, guidance, and metrics share exact can_engage identity."""
    assert (
        observation.can_engage
        is blue_fire_control.can_engage
        is guidance.can_engage
        is metrics.can_engage
    )

    eff = build_effector_view(
        slot=1,
        kind="LAUNCHER",
        pos=np.array([0.0, 0.0, 10.0]),
        ammo=2,
        cooldown_s=0.0,
        r_min_m=100.0,
        r_max_m=3000.0,
        alt_min_m=10.0,
        alt_max_m=2000.0,
    )
    order = BlueDefenseOrder(
        sites=[SiteConfig(name="l1", pos_xy_m=(0.0, 0.0), role="LAUNCHER_SITE")],
        wcs_interceptor=WcsMode.WEAPONS_FREE,
    )
    pic = TacticalPicture(
        t_published=5.0,
        track_id=np.array([42], dtype=np.int32),
        pos=np.array([[1000.0, 0.0, 250.0]], dtype=np.float64),
        vel=np.array([[-40.0, 0.0, 0.0]], dtype=np.float64),
        cov_pos=np.eye(3, dtype=np.float64)[None, :, :],
        t_update=np.array([5.0], dtype=np.float64),
        t_authorized=np.array([1.0], dtype=np.float64),
        confirmed=np.array([True], dtype=np.bool_),
    )
    track_dict = {
        "track_id": 42,
        "pos": pic.pos[0],
        "confirmed": True,
        "t_authorized": 1.0,
        "authorized": True,
        "t": 5.0,
    }

    # Nominal engageable track: direct can_engage, observation gate, and fire control all agree
    direct_ok = guidance.can_engage(eff, track_dict, order, viewshed_visible=True)
    obs_ok = eval_effector_gates([eff], pic, order, t=5.0)[(1, 42)]
    fc_orders = blue_fire_control.decide_fire_control(pic, [eff], order, t=5.0)
    assert direct_ok.ok and obs_ok.ok
    assert len(fc_orders) == 1 and fc_orders[0].track_id == 42

    # WEAPONS_HOLD: all three reject identically
    order_hold = order.model_copy(update={"wcs_interceptor": WcsMode.WEAPONS_HOLD})
    assert not guidance.can_engage(eff, track_dict, order_hold).ok
    assert not eval_effector_gates([eff], pic, order_hold, t=5.0)[(1, 42)].ok
    assert blue_fire_control.decide_fire_control(pic, [eff], order_hold, t=5.0) == []

    # Out of range: all three reject identically
    eff_short = build_effector_view(
        slot=1,
        kind="LAUNCHER",
        pos=np.array([0.0, 0.0, 10.0]),
        ammo=2,
        cooldown_s=0.0,
        r_min_m=100.0,
        r_max_m=500.0,
        alt_min_m=10.0,
        alt_max_m=2000.0,
    )
    assert guidance.can_engage(eff_short, track_dict, order).reason == "out_of_range"
    assert eval_effector_gates([eff_short], pic, order, t=5.0)[(1, 42)].reason == "out_of_range"
    assert blue_fire_control.decide_fire_control(pic, [eff_short], order, t=5.0) == []

    # WEAPONS_TIGHT decoy/confidence parity across guidance, observation, and fire control
    order_tight = order.model_copy(
        update={"wcs_interceptor": WcsMode.WEAPONS_TIGHT, "decoy_rcs_threshold_m2": 0.2}
    )
    pic_high_rcs = TacticalPicture(
        t_published=5.0,
        track_id=pic.track_id,
        pos=pic.pos,
        vel=pic.vel,
        cov_pos=pic.cov_pos,
        t_update=pic.t_update,
        t_authorized=pic.t_authorized,
        confirmed=pic.confirmed,
        est_rcs_m2=np.array([0.6], dtype=np.float64),
    )
    td_high_rcs = {**track_dict, "est_rcs_m2": 0.6}
    assert guidance.can_engage(eff, td_high_rcs, order_tight).reason == "decoy_rejected"
    obs_high = eval_effector_gates([eff], pic_high_rcs, order_tight, t=5.0)[(1, 42)]
    assert obs_high.reason == "decoy_rejected"
    assert blue_fire_control.decide_fire_control(pic_high_rcs, [eff], order_tight, t=5.0) == []

    pic_low_conf = TacticalPicture(
        t_published=5.0,
        track_id=pic.track_id,
        pos=pic.pos,
        vel=pic.vel,
        cov_pos=pic.cov_pos,
        t_update=pic.t_update,
        t_authorized=pic.t_authorized,
        confirmed=pic.confirmed,
        confidence=np.array([0.3], dtype=np.float64),
    )
    td_low_conf = {**track_dict, "confidence": 0.3}
    assert guidance.can_engage(eff, td_low_conf, order_tight).reason == "low_confidence"
    obs_low = eval_effector_gates([eff], pic_low_conf, order_tight, t=5.0)[(1, 42)]
    assert obs_low.reason == "low_confidence"
    assert blue_fire_control.decide_fire_control(pic_low_conf, [eff], order_tight, t=5.0) == []


@pytest.mark.contract
def test_forced_cfit_loss_triggers_event_and_destroys_red() -> None:
    """Flying in ASL mode below a mountain ridge emits EventType.CFIT and destroys Red entity."""
    scenario = Scenario(
        name="m0_forced_cfit",
        sim=SimConfig(dt=0.02, t_max=10.0, policy_hz=10, record_telemetry=False),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
            grid_res_m=100.0,
            ridge_x_m=0.0,
            ridge_height_m=450.0,
            valley_width_m=150.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        ),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            sites=[
                SiteConfig(
                    name="bunker_far",
                    pos_xy_m=(1200.0, 0.0),
                    role="COMMAND_BUNKER",
                    dal_weight=1.0,
                )
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="low_asl_flyer",
                    count=1,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-250.0, 0.0),
                    start_alt_m=150.0,
                    alt_mode="ASL",
                    speed_mps=50.0,
                    waypoints_xy_m=[(400.0, 0.0)],
                    warhead_mass_kg=0.0,
                    policy_params={"target_site": "bunker_far", "dive_range_m": 0.0},
                )
            ],
        ),
    )

    compiled = compile_scenario(scenario)
    engine = Engine(compiled, record_telemetry=False)
    res = engine.run_episode(master_seed=5)

    cfit_events = [ev for ev in res.events if ev["type"] == EventType.CFIT]
    destroyed_cfit = [
        ev
        for ev in res.events
        if ev["type"] == EventType.ENTITY_DESTROYED and ev.get("cause") == "CFIT"
    ]
    assert len(cfit_events) == 1
    assert len(destroyed_cfit) == 1
    red_slot = int(cfit_events[0]["slot"])
    assert not engine.state.alive[red_slot]
    assert res.metrics["red_cfit"] == 1


@pytest.mark.contract
def test_weapons_tight_decoy_discrimination_end_to_end() -> None:
    """WEAPONS_TIGHT + decoy_rcs_threshold_m2 rejects high-RCS decoys and engages real targets."""

    def _run_role(role: str, base_rcs: float) -> int:
        scenario = Scenario(
            name=f"tight_{role.lower()}",
            sim=SimConfig(dt=0.02, t_max=5.0, policy_hz=10, record_telemetry=False),
            terrain=TerrainConfig(
                kind="parametric",
                bounds_xy_m=(-2000.0, 2000.0, -2000.0, 2000.0),
                grid_res_m=200.0,
                ridge_height_m=0.0,
                flank_slope=0.0,
                roughness_m=0.0,
                terrain_seed=1,
            ),
            blue=BlueDefenseOrder(
                wcs_interceptor=WcsMode.WEAPONS_TIGHT,
                decoy_rcs_threshold_m2=0.2,
                tracker_m=2,
                tracker_n=3,
                c2_latency=C2LatencyConfig(mu_log=-2.3, sigma_log=0.05, min_s=0.05, max_s=0.15),
                sites=[
                    SiteConfig(
                        name="radar_1",
                        pos_xy_m=(300.0, 0.0),
                        role="RADAR_SITE",
                        dal_weight=0.4,
                        radar=RadarConfig(
                            enabled=True,
                            scan_hz=5.0,
                            k_radar=3.0e14,
                            lambda_fa=0.0,
                            r_max_m=5000.0,
                        ),
                    ),
                    SiteConfig(
                        name="launcher_1",
                        pos_xy_m=(350.0, 50.0),
                        role="LAUNCHER_SITE",
                        dal_weight=0.3,
                        launcher=LauncherConfig(
                            enabled=True,
                            rails=2,
                            ammo=4,
                            cooldown_s=1.0,
                            r_min_m=100.0,
                            r_max_m=4000.0,
                        ),
                    ),
                    SiteConfig(
                        name="bunker_1",
                        pos_xy_m=(600.0, 0.0),
                        role="COMMAND_BUNKER",
                        dal_weight=0.3,
                        vuln_class="HARDENED_COMMAND_BUNKER",
                    ),
                ],
            ),
            red=RedStrikePlan(
                intel_sigma_m=0.0,
                groups=[
                    RedGroup(
                        name="red_1",
                        count=1,
                        platform="AIR_FIXED_WING",
                        role=role,
                        policy="red.waypoint_strike",
                        start_xy_m=(-700.0, 0.0),
                        start_alt_m=250.0,
                        alt_mode="AGL",
                        speed_mps=50.0,
                        waypoints_xy_m=[(600.0, 0.0)],
                        base_rcs_m2=base_rcs,
                        warhead_mass_kg=0.0 if role == "DECOY" else 10.0,
                        policy_params={"target_site": "bunker_1"},
                    )
                ],
            ),
        )
        eng = Engine(compile_scenario(scenario), record_telemetry=False)
        res = eng.run_episode(master_seed=3)
        return int(res.metrics["interceptors_launched"])

    assert _run_role("DECOY", 0.6) == 0
    assert _run_role("STRIKE", 0.05) >= 1
