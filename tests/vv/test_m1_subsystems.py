"""Analytic & subsystem V&V tests for Milestone M1 capabilities (SPEC §3.3, §4, §5, §8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy import stats

from cuas_sim.command.observation import IntelTarget
from cuas_sim.command.picture import EsmBearing, IntentBuffers, TacticalPicture
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    C2LatencyConfig,
    EoirConfig,
    EsmConfig,
    JammerConfig,
    LauncherConfig,
    RadarConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    ShoradConfig,
    SimConfig,
    SiteConfig,
    TerrainConfig,
    UnitCostTable,
    WcsMode,
    WindConfig,
)
from cuas_sim.core.coords import G0
from cuas_sim.core.engine import Engine, EpisodeContext, PlotBuffer
from cuas_sim.core.events import EventLog, EventType
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import AltMode, PlatformType, Role, Team, VulnClass, WorldState
from cuas_sim.doe.report import write_doe_bundle
from cuas_sim.doe.runner import run_doe_study
from cuas_sim.doe.sampler import (
    ScenarioCompileCache,
    compile_with_reuse,
)
from cuas_sim.doe.schemas import DoeConfig, EpistemicFactorRanges, EpistemicRange, TacticSpec
from cuas_sim.io.metrics import (
    SCIENTIFIC_FRAMING,
    bootstrap_ci,
    compute_episode_metrics,
    paired_diff_ci,
)
from cuas_sim.platforms.quadcopter import QuadcopterParams, QuadcopterPlatform
from cuas_sim.platforms.static_site import default_vuln_class_for_role
from cuas_sim.systems.comms_ew import CommsEwSystem, friis_rx_power_w
from cuas_sim.systems.endgame import hopkinson_cranz_pk, step_endgame
from cuas_sim.systems.passive_sensors import PassiveSensorsSystem
from cuas_sim.systems.radar import radar_snr, swerling1_pd
from cuas_sim.systems.shorad import ShoradSystem, ballistic_lead_point
from cuas_sim.systems.tracker import TrackerStage
from cuas_sim.terrain.provider import GridTerrain, build_terrain
from cuas_sim.terrain.wind import WindField

# ---------------------------------------------------------------------------
# 1. Quadcopter & Wind (SPEC §3.3, §4.1, §5.1)
# ---------------------------------------------------------------------------


@pytest.mark.vv
def test_vv_quadcopter_anisotropic_limits_power_cfit_and_micro_doppler() -> None:
    """Verify anisotropic acceleration/power scaling P ~ T^(3/2), AGL vs ASL CFIT, micro-Doppler."""
    params = QuadcopterParams()
    plat = QuadcopterPlatform(params=params)
    dt = 0.02

    def _make_single_quad(z: float = 200.0, vx: float = 0.0) -> tuple[WorldState, IntentBuffers]:
        st = WorldState.create()
        st.reset()
        st.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_QUADCOPTER,
            role=Role.STRIKE,
            pos=(0.0, 0.0, z),
            vel=(vx, 0.0, 0.0),
        )
        intent = IntentBuffers.create()
        intent.alt_mode[0] = int(AltMode.ASL)
        intent.alt_m[0] = z
        intent.heading_rad[0] = 0.0
        intent.speed_mps[0] = 0.0
        return st, intent

    idx = np.array([0], dtype=np.intp)

    # 1a. Horizontal tilt-limited acceleration and attitude lag tau_att
    st_lat, int_lat = _make_single_quad(z=200.0, vx=0.0)
    int_lat.heading_rad[0] = 0.5 * math.pi  # sudden North step command
    int_lat.speed_mps[0] = 28.0
    plat.reset()
    a_xy_max_theory = G0 * math.tan(params.tilt_max_rad)
    max_a_xy = 0.0
    first_a_xy = 0.0
    for k in range(30):
        v_prev = st_lat.vel[0].copy()
        plat.step(st_lat, int_lat, idx, dt)
        a_xy = float(np.linalg.norm((st_lat.vel[0, :2] - v_prev[:2]) / dt))
        if k == 0:
            first_a_xy = a_xy
        max_a_xy = max(max_a_xy, a_xy)
    assert first_a_xy < 0.5 * a_xy_max_theory  # lag tau_att_s=0.18 prevents instant jump
    assert max_a_xy <= a_xy_max_theory + 1e-6

    # 1b. Upward climb limit & induced power scaling P ~ T^(3/2)
    st_hov, int_hov = _make_single_quad(z=200.0)
    plat.reset()
    for _ in range(10):
        plat.step(st_hov, int_hov, idx, dt)
    e_hover_burn = 1.0 - float(st_hov.energy[0])
    avionics_burn = params.avionics_energy_rate_per_s * (10 * dt)
    hover_induced = e_hover_burn - avionics_burn
    assert hover_induced == pytest.approx(params.hover_energy_rate_per_s * (10 * dt), rel=1e-3)

    st_climb, int_climb = _make_single_quad(z=200.0)
    int_climb.alt_m[0] = 2000.0
    plat.reset()
    a_up_max_theory = (params.thrust_to_weight_max - 1.0) * G0
    plat.step(st_climb, int_climb, idx, dt)
    az_step1 = float(st_climb.vel[0, 2] / dt)
    assert 0.0 < az_step1 <= a_up_max_theory + 1e-6
    e_climb_induced1 = (1.0 - float(st_climb.energy[0])) - params.avionics_energy_rate_per_s * dt
    # At max climb thrust T = (T/W_max)*mg, induced power ratio = (T/W_max)^(3/2)
    expected_ratio = params.thrust_to_weight_max**1.5
    actual_ratio = e_climb_induced1 / (params.hover_energy_rate_per_s * dt)
    assert actual_ratio == pytest.approx(expected_ratio, rel=1e-3)

    for _ in range(80):
        plat.step(st_climb, int_climb, idx, dt)
    assert float(st_climb.vel[0, 2]) <= params.v_climb_max_mps + 1e-5

    # 1c. Downward descent rate limit (vortex-ring avoidance) & bounded downward accel
    st_desc, int_desc = _make_single_quad(z=1000.0)
    int_desc.alt_m[0] = 0.0
    plat.reset()
    max_down_accel = 0.0
    for _ in range(120):
        vz_prev = float(st_desc.vel[0, 2])
        plat.step(st_desc, int_desc, idx, dt)
        az_down = (vz_prev - float(st_desc.vel[0, 2])) / dt
        max_down_accel = max(max_down_accel, az_down)
    assert max_down_accel <= params.a_down_max_mps2 + 1e-4
    assert max_down_accel < G0
    assert -float(st_desc.vel[0, 2]) <= params.v_descent_max_mps + 1e-4

    # 1d. AGL lookahead ridge clearance vs ASL CFIT (terrain_contact)
    ridge = build_terrain(
        TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-600.0, 600.0, -600.0, 600.0),
            grid_res_m=50.0,
            ridge_x_m=0.0,
            ridge_height_m=320.0,
            valley_width_m=160.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        )
    )
    st_agl, int_agl = _make_single_quad(z=120.0, vx=25.0)
    st_agl.pos[0, 0] = -250.0
    int_agl.alt_mode[0] = int(AltMode.AGL)
    int_agl.alt_m[0] = 80.0
    int_agl.speed_mps[0] = 25.0

    st_asl, int_asl = _make_single_quad(z=120.0, vx=25.0)
    st_asl.pos[0, 0] = -250.0
    int_asl.alt_mode[0] = int(AltMode.ASL)
    int_asl.alt_m[0] = 120.0
    int_asl.speed_mps[0] = 25.0

    plat.reset()
    for _ in range(700):  # 14 s across ridge at 25 m/s -> +350 m
        plat.step(st_agl, int_agl, idx, dt, terrain=ridge)
    plat.reset()
    for _ in range(700):
        if not st_asl.terrain_contact[0]:
            plat.step(st_asl, int_asl, idx, dt, terrain=ridge)

    assert not bool(st_agl.terrain_contact[0])
    assert float(st_agl.pos[0, 2]) > ridge.elevation(float(st_agl.pos[0, 0]), 0.0)
    assert bool(st_asl.terrain_contact[0])

    # 1d-cw. Steep 45-deg ramp + 20 m/s perpendicular crosswind clears in AltMode.AGL (2D crabbing)
    xs_r = np.linspace(-300.0, 900.0, 121)
    ys_r = np.linspace(-200.0, 1200.0, 29)
    xr, _ = np.meshgrid(xs_r, ys_r, indexing="ij")
    ramp45 = GridTerrain(np.clip(xr, 0.0, 600.0), (-300.0, 900.0, -200.0, 1200.0))
    st_cw, int_cw = _make_single_quad(z=20.0, vx=20.0)
    st_cw.pos[0, 0] = -120.0
    st_cw.vel[0, 1] = 28.0
    int_cw.alt_mode[0] = int(AltMode.AGL)
    int_cw.alt_m[0] = 20.0
    int_cw.heading_rad[0] = 0.5 * math.pi
    int_cw.speed_mps[0] = 28.0
    wind_cw = np.zeros((64, 3), dtype=np.float64)
    wind_cw[0, 0] = 20.0
    plat.reset()
    for _ in range(1000):  # 20 s: crosses tick-640 CFIT window of 1D-only wind compensation
        plat.step(st_cw, int_cw, idx, dt, terrain=ramp45, wind=wind_cw)
    assert not bool(st_cw.terrain_contact[0])
    assert float(st_cw.pos[0, 2]) > ramp45.elevation(float(st_cw.pos[0, 0]), float(st_cw.pos[0, 1]))

    # 1e. Hovering quadcopter micro-Doppler floor keeps Swerling-1 Pd > 0 in clutter+notch
    snr_zero_md = radar_snr(
        range_m=400.0,
        rcs_m2=0.02,
        h_agl_m=40.0,
        radial_vel_mps=0.0,
        micro_doppler_rcs=0.0,
        k_radar=5e14,
        clutter_agl_m=150.0,
        cnr_const=1.0 * (1000.0**3),
        notch_mps=4.0,
        notch_attenuation=0.05,
    )
    snr_quad_md = radar_snr(
        range_m=400.0,
        rcs_m2=0.02,
        h_agl_m=40.0,
        radial_vel_mps=0.0,
        micro_doppler_rcs=params.default_micro_doppler_rcs,
        k_radar=5e14,
        clutter_agl_m=150.0,
        cnr_const=1.0 * (1000.0**3),
        notch_mps=4.0,
        notch_attenuation=0.05,
    )
    pd_zero_md = swerling1_pd(snr_zero_md, 1e-6)
    pd_quad_md = swerling1_pd(snr_quad_md, 1e-6)
    assert snr_quad_md > snr_zero_md
    assert pd_quad_md == pytest.approx(1e-6 ** (1.0 / (1.0 + snr_quad_md)), rel=1e-12)
    assert pd_quad_md > 0.1 > 0.01 > pd_zero_md


@pytest.mark.vv
def test_vv_wind_field_mean_ou_drift_and_readonly() -> None:
    """Verify WindField read-only views, OU variance/autocorrelation, and quadcopter wind drift."""
    cfg = WindConfig(enabled=True, mean_xy_mps=(6.0, -4.0), gust_sigma_mps=2.0, gust_tau_s=3.0)
    wf = WindField(cfg, n_slots=64)
    rng = np.random.default_rng(2025)
    wf.reset(rng)

    assert not wf.mean_wind.flags.writeable
    assert not wf.last_wind.flags.writeable
    with pytest.raises(ValueError):
        wf.mean_wind[0] = 99.0
    with pytest.raises(ValueError):
        wf.last_wind[0, 0] = 99.0

    assert np.allclose(wf.mean_wind, [6.0, -4.0, 0.0], atol=1e-12)

    mask = np.zeros(64, dtype=bool)
    mask[:16] = True
    dt = 0.05
    n_steps = 400
    samples = np.empty((n_steps, 16, 3), dtype=np.float64)
    for k in range(n_steps):
        w = wf.sample_at(mask, t=k * dt, dt=dt, rng=rng)
        samples[k] = w[:16]

    gust = samples - wf.mean_wind[None, None, :]
    emp_var = float(np.var(gust))
    assert emp_var == pytest.approx(cfg.gust_sigma_mps**2, rel=0.25)

    phi_theory = math.exp(-dt / cfg.gust_tau_s)
    g0 = gust[:-1].ravel()
    g1 = gust[1:].ravel()
    emp_acf1 = float(np.dot(g0, g1) / np.dot(g0, g0))
    assert emp_acf1 == pytest.approx(phi_theory, abs=0.03)

    # Quadcopter airmass-velocity tracking drifts by mean_wind * T when commanded v_air = 0
    plat = QuadcopterPlatform()
    plat.reset()
    st = WorldState.create()
    st.reset()
    st.allocate(
        team=Team.RED,
        platform_type=PlatformType.AIR_QUADCOPTER,
        role=Role.STRIKE,
        pos=(0.0, 0.0, 300.0),
        vel=(6.0, -4.0, 0.0),
    )
    intent = IntentBuffers.create()
    intent.alt_mode[0] = int(AltMode.ASL)
    intent.alt_m[0] = 300.0
    intent.speed_mps[0] = 0.0
    wind_const = np.zeros((64, 3), dtype=np.float64)
    wind_const[0] = np.array([6.0, -4.0, 0.0])
    idx = np.array([0], dtype=np.intp)
    for _ in range(100):  # 2.0 s at dt=0.02
        plat.step(st, intent, idx, 0.02, wind=wind_const)
    assert np.allclose(st.pos[0, :2], [12.0, -8.0], atol=0.25)


# ---------------------------------------------------------------------------
# 2. EW, Passive Sensors & Multi-Sensor Fusion (SPEC §5.2, §5.3)
# ---------------------------------------------------------------------------


@pytest.mark.vv
def test_vv_comms_friis_occlusion_relay_and_jammer() -> None:
    """Verify Friis 1/R^2 power, los_dda ridge occlusion, COMMS_RELAY restore, directional jam."""
    p1 = friis_rx_power_w(1.0, 500.0)
    p2 = friis_rx_power_w(1.0, 1000.0)
    assert p1 / p2 == pytest.approx(4.0, rel=1e-12)

    def _run_comms_case(
        *, with_relay: bool, jam_az: float | None = None
    ) -> tuple[bool, list[dict]]:
        groups = [
            RedGroup(
                name="strike_east",
                count=1,
                platform="AIR_QUADCOPTER",
                role="STRIKE",
                policy="red.waypoint_strike",
                start_xy_m=(500.0, 0.0),
                start_alt_m=80.0,
                alt_mode="AGL",
                speed_mps=5.0,
                waypoints_xy_m=[(600.0, 0.0)],
                warhead_mass_kg=0.0,
                emitting_rf=True,
            ),
            RedGroup(
                name="gcs_anchor",
                count=1,
                platform="AIR_QUADCOPTER",
                role="ISR",
                policy="red.waypoint_strike",
                start_xy_m=(-800.0, 0.0),
                start_alt_m=80.0,
                alt_mode="AGL",
                speed_mps=5.0,
                waypoints_xy_m=[(-800.0, 50.0)],
                warhead_mass_kg=0.0,
                emitting_rf=False,
            ),
        ]
        if with_relay:
            groups.append(
                RedGroup(
                    name="relay_hi",
                    count=1,
                    platform="AIR_QUADCOPTER",
                    role="RELAY",
                    policy="red.waypoint_strike",
                    start_xy_m=(0.0, 0.0),
                    start_alt_m=700.0,
                    alt_mode="ASL",
                    speed_mps=5.0,
                    waypoints_xy_m=[(0.0, 50.0)],
                    warhead_mass_kg=0.0,
                    emitting_rf=True,
                )
            )

        sites = [SiteConfig(name="bunker_1", pos_xy_m=(1200.0, 0.0), role="COMMAND_BUNKER")]
        if jam_az is not None:
            sites.append(
                SiteConfig(
                    name="jammer_1",
                    pos_xy_m=(800.0, 0.0),
                    role="JAMMER_SITE",
                    jammer=JammerConfig(
                        enabled=True,
                        r_max_m=1500.0,
                        beamwidth_deg=45.0,
                        azimuth_rad=jam_az,
                        comms_jam_power_w=120.0,
                        gnss_jam_power_w=0.0,
                        js_threshold_db=3.0,
                    ),
                )
            )
        ridge_h = 450.0 if jam_az is None else 0.0
        sc = Scenario(
            name="vv_comms",
            sim=SimConfig(dt=0.02, t_max=0.6, policy_hz=10, record_telemetry=False),
            terrain=TerrainConfig(
                kind="parametric",
                bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
                grid_res_m=150.0,
                ridge_x_m=0.0,
                ridge_height_m=ridge_h,
                valley_width_m=180.0,
                flank_slope=0.0,
                roughness_m=0.0,
                terrain_seed=1,
            ),
            blue=BlueDefenseOrder(
                wcs_interceptor=WcsMode.WEAPONS_HOLD,
                wcs_shorad=WcsMode.WEAPONS_HOLD,
                sites=sites,
            ),
            red=RedStrikePlan(intel_sigma_m=0.0, groups=groups),
        )
        compiled = compile_scenario(sc, viewshed_res_m=150.0, traversability_res_m=150.0)
        eng = Engine(
            compiled,
            record_telemetry=False,
            stages={"comms_ew": CommsEwSystem(compiled, enable_friis=True)},
        )
        res = eng.run_episode(master_seed=1)
        strike_slot = compiled.slot_by_team[int(Team.RED)][0]
        return bool(eng.state.comms_linked[strike_slot]), res.events

    # Ridge blocks direct GCS->strike LOS, high-altitude COMMS_RELAY restores multi-hop link
    linked_no_relay, _ = _run_comms_case(with_relay=False)
    linked_with_relay, _ = _run_comms_case(with_relay=True)
    assert not linked_no_relay
    assert linked_with_relay

    # Directional comms jammer: pointing West (pi) cuts strike link; pointing North (+pi/2) misses
    linked_jammed, ev_jam = _run_comms_case(with_relay=False, jam_az=math.pi)
    linked_missed, ev_miss = _run_comms_case(with_relay=False, jam_az=0.5 * math.pi)
    assert not linked_jammed
    assert any(ev["type"] == EventType.JAM_LINK_CUT for ev in ev_jam)
    assert linked_missed
    assert not any(ev["type"] == EventType.JAM_LINK_CUT for ev in ev_miss)


@pytest.mark.vv
def test_vv_gnss_sqrt_dt_drift_scaling() -> None:
    """Verify 50 Hz GNSS random-walk nav_pos drift scales as sqrt(T) across T=1 s vs 4T=4 s."""
    drift_rate = 2.5
    n_drones = 24
    sc = Scenario(
        name="vv_gnss_rw",
        sim=SimConfig(dt=0.02, t_max=4.0, policy_hz=10, record_telemetry=False),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
            grid_res_m=300.0,
            ridge_height_m=0.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        ),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            sites=[
                SiteConfig(
                    name="jammer_1",
                    pos_xy_m=(500.0, 0.0),
                    role="JAMMER_SITE",
                    jammer=JammerConfig(
                        enabled=True,
                        r_max_m=2000.0,
                        beamwidth_deg=120.0,
                        azimuth_rad=math.pi,
                        comms_jam_power_w=0.0,
                        gnss_jam_power_w=200.0,
                        js_threshold_db=3.0,
                        gnss_drift_rate_mps_sqrt=drift_rate,
                    ),
                )
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="swarm_rw",
                    count=n_drones,
                    platform="AIR_QUADCOPTER",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-400.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=5.0,
                    waypoints_xy_m=[(-300.0, 0.0)],
                    warhead_mass_kg=0.0,
                )
            ],
        ),
    )
    compiled = compile_scenario(sc, viewshed_res_m=300.0, traversability_res_m=300.0)
    red_slots = np.asarray(compiled.slot_by_team[int(Team.RED)], dtype=np.intp)

    err_1s: list[np.ndarray] = []
    err_4s: list[np.ndarray] = []
    for seed in (10, 20):
        eng = Engine(compiled, record_telemetry=False)
        eng.reset(master_seed=seed)
        for tick in range(1, 201):
            eng.step()
            if tick == 50:
                err_1s.append(
                    np.linalg.norm(eng.state.nav_pos[red_slots] - eng.state.pos[red_slots], axis=1)
                )
            elif tick == 200:
                err_4s.append(
                    np.linalg.norm(eng.state.nav_pos[red_slots] - eng.state.pos[red_slots], axis=1)
                )

    all_1s = np.concatenate(err_1s)
    all_4s = np.concatenate(err_4s)
    rms_1s = float(np.sqrt(np.mean(all_1s**2)))
    rms_4s = float(np.sqrt(np.mean(all_4s**2)))

    # 3D isotropic random walk: E[||e(T)||^2] = 3 * r^2 * T => RMS(T) = sqrt(3) * r * sqrt(T)
    theory_1s = math.sqrt(3.0) * drift_rate * math.sqrt(1.0)
    theory_4s = math.sqrt(3.0) * drift_rate * math.sqrt(4.0)
    assert rms_1s == pytest.approx(theory_1s, rel=0.35)
    assert rms_4s == pytest.approx(theory_4s, rel=0.35)
    assert (rms_4s / rms_1s) == pytest.approx(2.0, rel=0.25)


@pytest.mark.vv
def test_vv_passive_esm_triangulation_eoir_and_red_isr() -> None:
    """Verify ESM 1/R^2 + >=2-receiver triangulation, EO/IR dwell fusion, and Red ISR comms gate."""
    # 2a. Blue ESM 1/R^2 signal scaling, triangulation fusion, and Red ISR comms gating
    sc_esm = Scenario(
        name="vv_esm_isr",
        sim=SimConfig(dt=0.02, t_max=1.5, policy_hz=10),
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
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            tracker_m=2,
            tracker_n=3,
            c2_latency=C2LatencyConfig(mu_log=-2.3, sigma_log=0.01, min_s=0.05, max_s=0.1),
            sites=[
                SiteConfig(
                    name="esm_n",
                    pos_xy_m=(500.0, 500.0),
                    role="ESM_SITE",
                    esm=EsmConfig(enabled=True, r_max_m=5000.0, sigma_az_rad=0.01),
                ),
                SiteConfig(
                    name="esm_s",
                    pos_xy_m=(500.0, -500.0),
                    role="ESM_SITE",
                    esm=EsmConfig(enabled=True, r_max_m=5000.0, sigma_az_rad=0.01),
                ),
                SiteConfig(
                    name="bunker_1",
                    pos_xy_m=(800.0, 0.0),
                    role="COMMAND_BUNKER",
                    dal_weight=1.0,
                ),
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=400.0,
            groups=[
                RedGroup(
                    name="emit_strike",
                    count=1,
                    platform="AIR_QUADCOPTER",
                    role="STRIKE",
                    start_xy_m=(-500.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=15.0,
                    waypoints_xy_m=[(0.0, 0.0)],
                    emitting_rf=True,
                ),
                RedGroup(
                    name="isr_1",
                    count=1,
                    platform="AIR_QUADCOPTER",
                    role="ISR",
                    start_xy_m=(100.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=10.0,
                    waypoints_xy_m=[(200.0, 0.0)],
                    emitting_rf=False,
                ),
            ],
        ),
    )
    comp_esm = compile_scenario(sc_esm, viewshed_res_m=200.0, traversability_res_m=200.0)
    passive = PassiveSensorsSystem(comp_esm)
    tracker = TrackerStage(comp_esm)

    state = WorldState.create()
    state.reset()
    for ent in comp_esm.entities:
        if ent.platform_type == PlatformType.STATIC_SITE:
            terr_z = float(comp_esm.terrain.elevation(ent.pos[0], ent.pos[1]))
            pos = (ent.pos[0], ent.pos[1], terr_z)
        else:
            pos = ent.pos
        state.allocate(
            team=ent.team,
            platform_type=ent.platform_type,
            role=ent.role,
            name=ent.name,
            pos=pos,
            vel=ent.vel,
            emitting_rf=ent.emitting_rf,
            dal_weight=ent.dal_weight,
        )

    ctx = EpisodeContext(
        compiled=comp_esm,
        state=state,
        rng=RngStreams(7),
        intent=IntentBuffers.create(),
        plots=PlotBuffer(),
        launch_orders=[],
        events=EventLog(),
        tick=0,
        t=0.0,
        picture_visible=TacticalPicture.empty(),
        picture_pending=TacticalPicture.empty(),
        red_intel=[IntelTarget("bunker_1", np.array([1050.0, 250.0, 0.0]), 1.0)],
    )
    passive.reset(ctx)
    tracker.reset(ctx)

    # Check Red ISR blocked when comms_linked=False
    isr_slot = comp_esm.slot_by_team[int(Team.RED)][1]
    state.comms_linked[isr_slot] = False
    ctx.tick = 25
    ctx.t = 0.50
    passive.step(ctx)
    assert np.allclose(ctx.red_intel[0].pos_enu[:2], [1050.0, 250.0])

    # Enable comms_linked and run passive + tracker across 50 ticks (1.0 s) -> triangulation & ISR
    state.comms_linked[isr_slot] = True
    ctx.plots.esm_bearings.clear()
    for tick in range(10, 61, 10):
        ctx.tick = tick
        ctx.t = tick * 0.02
        ctx.plots.esm_bearings.clear()
        passive.step(ctx)
        if tick == 10:
            # Verify non-emitting ISR produced no ESM bearings, while emitting strike did
            assert len(ctx.plots.esm_bearings) == 2
            assert all(isinstance(b, EsmBearing) for b in ctx.plots.esm_bearings)
        tracker.step(ctx)
        ctx.picture_visible = ctx.picture_pending

    assert ctx.picture_visible.track_id.size == 1
    assert bool(ctx.picture_visible.confirmed[0])
    assert len(ctx.picture_visible.esm_bearings) == 2
    strike_pos = state.pos[comp_esm.slot_by_team[1][0]]
    assert np.linalg.norm(ctx.picture_visible.pos[0] - strike_pos) < 80.0
    # Red ISR updated bunker_1 intel closer to true (800, 0)
    assert np.linalg.norm(ctx.red_intel[0].pos_enu[:2] - [800.0, 0.0]) < 30.0

    # Verify ESM 1/R^2 signal_strength ratio at R vs 2R
    state.pos[comp_esm.slot_by_team[1][0]] = np.array([-500.0, 500.0, 6.0])
    ctx.plots.esm_bearings.clear()
    ctx.tick = 70
    ctx.t = 1.40
    passive.step(ctx)
    b_near = [b for b in ctx.plots.esm_bearings if b.receiver_slot == 0][0]
    state.pos[comp_esm.slot_by_team[1][0]] = np.array([-1500.0, 500.0, 6.0])
    ctx.plots.esm_bearings.clear()
    ctx.tick = 80
    ctx.t = 1.60
    passive.step(ctx)
    b_far = [b for b in ctx.plots.esm_bearings if b.receiver_slot == 0][0]
    assert (b_near.signal_strength / b_far.signal_strength) == pytest.approx(4.0, rel=1e-6)

    # 2b. Blue EO/IR dwell gate + EoirPlot fusion into TrackerStage
    sc_eoir = Scenario(
        name="vv_eoir",
        sim=SimConfig(dt=0.02, t_max=1.5, policy_hz=10),
        terrain=sc_esm.terrain,
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_HOLD,
            tracker_m=2,
            tracker_n=3,
            c2_latency=C2LatencyConfig(mu_log=-2.3, sigma_log=0.01, min_s=0.05, max_s=0.1),
            sites=[
                SiteConfig(
                    name="eoir_1",
                    pos_xy_m=(0.0, 0.0),
                    role="EOIR_SITE",
                    eoir=EoirConfig(
                        enabled=True, r_max_m=2000.0, fov_deg=360.0, dwell_s=0.4, cep_at_1km_m=2.0
                    ),
                )
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="quiet_q",
                    count=1,
                    platform="AIR_QUADCOPTER",
                    start_xy_m=(600.0, 0.0),
                    start_alt_m=150.0,
                    alt_mode="ASL",
                    speed_mps=5.0,
                    waypoints_xy_m=[(500.0, 0.0)],
                    emitting_rf=False,
                )
            ],
        ),
    )
    comp_eo = compile_scenario(sc_eoir, viewshed_res_m=200.0, traversability_res_m=200.0)
    eng_eo = Engine(comp_eo, record_telemetry=False)
    eng_eo.reset(master_seed=3)
    # After tick 0 (dwell=0.2 < 0.4 s): zero EO/IR plots or tracks
    for _ in range(5):
        eng_eo.step()
    assert eng_eo.ctx.picture_visible.track_id.size == 0
    # After tick 10 (dwell=0.4 >= 0.4 s): 1 EoirPlot initiates tentative track (confirmed=False)
    for _ in range(10):
        eng_eo.step()
    assert eng_eo.ctx.picture_visible.track_id.size == 1
    assert not bool(eng_eo.ctx.picture_visible.confirmed[0])
    # Run to t=1.2 s -> M-of-N (2-of-3) confirmed via EoirPlot fusion
    for _ in range(45):
        eng_eo.step()
    assert eng_eo.ctx.picture_visible.track_id.size == 1
    assert bool(eng_eo.ctx.picture_visible.confirmed[0])


# ---------------------------------------------------------------------------
# 3. SHORAD & Hopkinson-Cranz M1 Sites (SPEC §5.5)
# ---------------------------------------------------------------------------


@pytest.mark.vv
def test_vv_shorad_slew_wind_lead_kill_and_hopkinson_cranz_m1_sites() -> None:
    """Verify SHORAD wind-corrected lead, finite slew latency, kill metrics, and M1 HC sites."""
    # 3a. Wind-corrected ballistic lead equation: p_lead + w*t_tof == p0 + v0*t_tof
    gun = np.array([0.0, 0.0, 10.0])
    p0 = np.array([-800.0, 600.0, 200.0])
    v0 = np.array([30.0, -10.0, 0.0])
    wind = np.array([15.0, -8.0, 0.0])
    v_shell = 1050.0
    p_lead, t_tof = ballistic_lead_point(p0, v0, gun, v_shell, wind_vec=wind)
    assert float(np.linalg.norm(p_lead - gun)) == pytest.approx(v_shell * t_tof, rel=1e-9)
    assert np.allclose(p_lead + wind * t_tof, p0 + v0 * t_tof, atol=1e-9)

    # 3b. End-to-end SHORAD finite slew latency + SHORAD_BURST kill + red_killed_by_shorad
    sc = Scenario(
        name="vv_shorad_m1",
        sim=SimConfig(dt=0.02, t_max=5.5, policy_hz=10),
        wind=WindConfig(enabled=True, mean_xy_mps=(8.0, 0.0), gust_sigma_mps=0.0),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-1500.0, 1500.0, -1500.0, 1500.0),
            grid_res_m=200.0,
            ridge_height_m=0.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        ),
        blue=BlueDefenseOrder(
            wcs_interceptor=WcsMode.WEAPONS_HOLD,
            wcs_shorad=WcsMode.WEAPONS_FREE,
            tracker_m=2,
            tracker_n=3,
            c2_latency=C2LatencyConfig(mu_log=-2.5, sigma_log=0.01, min_s=0.04, max_s=0.08),
            sites=[
                SiteConfig(
                    name="radar_1",
                    pos_xy_m=(0.0, 0.0),
                    role="RADAR_SITE",
                    radar=RadarConfig(
                        enabled=True, scan_hz=5.0, k_radar=5e14, lambda_fa=0.0, r_max_m=4000.0
                    ),
                ),
                SiteConfig(
                    name="shorad_1",
                    pos_xy_m=(100.0, 0.0),
                    role="SHORAD_SITE",
                    shorad=ShoradConfig(
                        enabled=True,
                        ammo=12,
                        cooldown_s=0.4,
                        r_min_m=100.0,
                        r_max_m=2200.0,
                        slew_rate_rad_s=1.2,
                        servo_jitter_rad=0.0,
                        dispersion_rad=0.0,
                        n_submunitions=250,
                        cone_half_angle_rad=0.05,
                    ),
                ),
            ],
        ),
        red=RedStrikePlan(
            intel_sigma_m=0.0,
            groups=[
                RedGroup(
                    name="target_fw",
                    count=1,
                    platform="AIR_FIXED_WING",
                    role="STRIKE",
                    policy="red.waypoint_strike",
                    start_xy_m=(-900.0, 0.0),
                    start_alt_m=200.0,
                    alt_mode="ASL",
                    speed_mps=35.0,
                    waypoints_xy_m=[(200.0, 0.0)],
                    base_rcs_m2=0.1,
                    bounding_radius_m=0.9,
                    warhead_mass_kg=0.0,
                )
            ],
        ),
    )
    comp = compile_scenario(sc, viewshed_res_m=200.0, traversability_res_m=200.0)
    eng = Engine(comp, record_telemetry=False)
    eng.reset(master_seed=5)
    # Point SHORAD turret initially East (0.0 rad) while target approaches from West (pi rad)
    sh_slot = comp.site_slots["shorad_1"]
    eng._shorad._turret_az[sh_slot] = 0.0

    # Verify finite slew latency prevents instant burst before pi / 1.2 ≈ 2.62 s
    first_burst_t: float | None = None
    for _ in range(round(sc.sim.t_max / sc.sim.dt)):
        eng.step()
        if first_burst_t is None:
            for ev in eng.events.to_list():
                if ev["type"] == EventType.SHORAD_BURST:
                    first_burst_t = float(ev["t"])
                    break
    metrics = eng._compute_outcome_metrics()
    events = eng.events.to_list()
    assert isinstance(eng._shorad, ShoradSystem)
    assert first_burst_t is not None
    assert first_burst_t >= (math.pi / 1.2) * 0.9
    assert metrics["shorad_bursts"] >= 1
    assert metrics["red_killed_by_shorad"] == 1
    assert any(
        ev["type"] == EventType.ENTITY_DESTROYED and ev.get("cause") == "SHORAD_BURST"
        for ev in events
    )

    # 3c. Hopkinson-Cranz vulnerability across M1 site roles (ESM, EOIR, JAMMER, SHORAD)
    assert default_vuln_class_for_role("ESM_SITE") == VulnClass.SOFT_RADAR_TRUCK
    assert default_vuln_class_for_role("EOIR_SITE") == VulnClass.SOFT_RADAR_TRUCK
    assert default_vuln_class_for_role("JAMMER_SITE") == VulnClass.SOFT_RADAR_TRUCK
    assert default_vuln_class_for_role("SHORAD_SITE") == VulnClass.MEDIUM_VEHICLE

    r_blast, w_kg = 12.0, 15.0
    pk_esm = hopkinson_cranz_pk(r_blast, w_kg, "ESM_SITE")
    pk_eoir = hopkinson_cranz_pk(r_blast, w_kg, "EOIR_SITE")
    pk_jam = hopkinson_cranz_pk(r_blast, w_kg, "JAMMER_SITE")
    pk_shorad = hopkinson_cranz_pk(r_blast, w_kg, "SHORAD_SITE")
    pk_bunker = hopkinson_cranz_pk(r_blast, w_kg, "COMMAND_BUNKER")
    assert pk_esm == pytest.approx(pk_eoir, rel=1e-12)
    assert pk_esm == pytest.approx(pk_jam, rel=1e-12)
    assert 1.0 > pk_esm > pk_shorad > pk_bunker > 0.0

    # Verify step_endgame destroys M1 static site under direct 15 kg warhead impact
    for role_str, vuln in (
        ("ESM_SITE", VulnClass.SOFT_RADAR_TRUCK),
        ("EOIR_SITE", VulnClass.SOFT_RADAR_TRUCK),
        ("JAMMER_SITE", VulnClass.SOFT_RADAR_TRUCK),
        ("SHORAD_SITE", VulnClass.MEDIUM_VEHICLE),
    ):
        st = WorldState.create()
        st.reset()
        bslot = st.allocate(
            team=Team.BLUE,
            platform_type=PlatformType.STATIC_SITE,
            role=Role[role_str],
            pos=(0.0, 0.0, 0.0),
            bounding_radius_m=4.0,
            vuln_class=vuln,
        )
        rslot = st.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_FIXED_WING,
            role=Role.STRIKE,
            pos=(0.5, 0.0, 0.0),
            vel=(-50.0, 0.0, 0.0),
            bounding_radius_m=0.8,
            warhead_mass_kg=15.0,
        )
        st.prev_pos[rslot] = np.array([2.5, 0.0, 0.0])
        ctx = SimpleNamespace(
            state=st,
            compiled=SimpleNamespace(scenario=sc),
            rng=RngStreams(1),
            events=EventLog(),
            t=0.02,
            tick=1,
        )
        step_endgame(ctx)
        assert not bool(st.alive[rslot])
        assert not bool(st.alive[bslot])
        assert any(
            ev["type"] == EventType.ENTITY_DESTROYED
            and ev["slot"] == bslot
            and ev.get("cause") == "BLAST"
            for ev in ctx.events.to_list()
        )


# ---------------------------------------------------------------------------
# 4. DOE & Metrics Pipeline (SPEC §1.2, §6.2, §8.3, §8.4)
# ---------------------------------------------------------------------------


@pytest.mark.vv
def test_vv_doe_ci_metrics_cache_and_end_to_end_bundle(tmp_path: Path) -> None:
    """Verify paired_diff_ci, bootstrap_ci, SHORAD metrics, compile cache, and DOE bundle."""
    # 4a. paired_diff_ci against closed-form Student-t formula + zero-variance edge case
    a = np.array([0.80, 0.65, 0.72, 0.90, 0.60, 0.75])
    b = np.array([0.50, 0.45, 0.52, 0.60, 0.40, 0.55])
    diff = a - b
    mean_d = float(np.mean(diff))
    half_t = float(stats.t.ppf(0.975, df=len(diff) - 1)) * float(np.std(diff, ddof=1)) / math.sqrt(
        len(diff)
    )
    m_pd, lo_pd, hi_pd = paired_diff_ci(a, b, alpha=0.05)
    assert m_pd == pytest.approx(mean_d, rel=1e-12)
    assert lo_pd == pytest.approx(mean_d - half_t, rel=1e-12)
    assert hi_pd == pytest.approx(mean_d + half_t, rel=1e-12)
    assert paired_diff_ci([1.0, 2.0, 3.0], [0.5, 1.5, 2.5]) == (0.5, 0.5, 0.5)

    # 4b. bootstrap_ci determinism, bounds, and constant edge case
    vals = [0.1, 0.2, 0.35, 0.5, 0.8]
    bm1, blo1, bhi1 = bootstrap_ci(vals, alpha=0.05, n_resamples=1000, seed=11)
    bm2, blo2, bhi2 = bootstrap_ci(vals, alpha=0.05, n_resamples=1000, seed=11)
    assert (bm1, blo1, bhi1) == (bm2, blo2, bhi2)
    assert bm1 == pytest.approx(float(np.mean(vals)), rel=1e-12)
    assert blo1 < bm1 < bhi1
    assert bootstrap_ci([0.25, 0.25, 0.25]) == (0.25, 0.25, 0.25)

    # 4c. SHORAD burst cost & kill fallback accounting in compute_episode_metrics
    sc_base = Scenario(
        name="vv_metrics_shorad",
        sim=SimConfig(dt=0.02, t_max=4.0, policy_hz=10),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-1200.0, 1200.0, -1200.0, 1200.0),
            grid_res_m=200.0,
            ridge_height_m=0.0,
            flank_slope=0.0,
            roughness_m=0.0,
            terrain_seed=1,
        ),
        costs=UnitCostTable(quadcopter=4000.0, shorad_burst=800.0),
        blue=BlueDefenseOrder(
            sites=[
                SiteConfig(
                    name="shorad_1",
                    pos_xy_m=(300.0, 0.0),
                    role="SHORAD_SITE",
                    shorad=ShoradConfig(enabled=True),
                ),
                SiteConfig(
                    name="bunker_1",
                    pos_xy_m=(500.0, 0.0),
                    role="COMMAND_BUNKER",
                    dal_weight=1.0,
                ),
            ]
        ),
        red=RedStrikePlan(
            groups=[
                RedGroup(
                    name="q_strike",
                    count=2,
                    platform="AIR_QUADCOPTER",
                    role="STRIKE",
                    start_xy_m=(-500.0, 0.0),
                    waypoints_xy_m=[(500.0, 0.0)],
                )
            ]
        ),
    )
    fake_res = SimpleNamespace(
        master_seed=1,
        ticks=200,
        t_end=4.0,
        metrics={},
        events=[
            {"type": "SHORAD_BURST"},
            {"type": "SHORAD_BURST"},
            {"type": "SHORAD_BURST"},
            {"type": "ENTITY_DESTROYED", "cause": "SHORAD_BURST"},
        ],
    )
    ep_moes = compute_episode_metrics(sc_base, fake_res)
    assert ep_moes["shorad_bursts"] == 3
    assert ep_moes["red_killed_by_shorad"] == 1
    assert ep_moes["blue_munitions_cost"] == pytest.approx(3 * 800.0)
    assert ep_moes["cer"] == pytest.approx((3 * 800.0) / (2 * 4000.0))

    # 4d. ScenarioCompileCache terrain & viewshed hits vs roughness miss
    cache = ScenarioCompileCache()
    c1 = compile_with_reuse(sc_base, cache=cache, viewshed_res_m=200.0, traversability_res_m=200.0)
    assert cache.terrain_hits == 0 and cache.viewshed_hits == 0

    sc_same_geom = sc_base.model_copy(deep=True)
    sc_same_geom.red.groups[0].policy = "red.noe"
    c2 = compile_with_reuse(
        sc_same_geom, cache=cache, viewshed_res_m=200.0, traversability_res_m=200.0
    )
    assert cache.terrain_hits == 1 and cache.viewshed_hits == 1
    assert c2.terrain is c1.terrain and c2.viewsheds is c1.viewsheds

    sc_diff_rough = sc_base.model_copy(deep=True)
    sc_diff_rough.terrain.roughness_m = 25.0
    _ = compile_with_reuse(
        sc_diff_rough, cache=cache, viewshed_res_m=200.0, traversability_res_m=200.0
    )
    assert cache.terrain_hits == 1 and cache.viewshed_hits == 1  # missed due to new roughness_m

    sc_launch = sc_base.model_copy(deep=True)
    sc_launch.blue.sites.insert(
        0,
        SiteConfig(
            name="launcher_1",
            pos_xy_m=(200.0, 0.0),
            role="LAUNCHER_SITE",
            launcher=LauncherConfig(enabled=True, ammo=2),
        ),
    )
    t_hits_before = cache.terrain_hits
    v_hits_before = cache.viewshed_hits
    c_l2 = compile_with_reuse(
        sc_launch,
        cache=cache,
        viewshed_res_m=200.0,
        traversability_res_m=200.0,
        disk_cache_dir=None,
    )
    sc_l1 = sc_launch.model_copy(deep=True)
    assert sc_l1.blue.sites[0].launcher is not None
    sc_l1.blue.sites[0].launcher.ammo = 1
    c_l1 = compile_with_reuse(
        sc_l1, cache=cache, viewshed_res_m=200.0, traversability_res_m=200.0, disk_cache_dir=None
    )
    sc_l0 = sc_launch.model_copy(deep=True)
    assert sc_l0.blue.sites[0].launcher is not None
    sc_l0.blue.sites[0].launcher.enabled = False
    c_l0 = compile_with_reuse(
        sc_l0, cache=cache, viewshed_res_m=200.0, traversability_res_m=200.0, disk_cache_dir=None
    )
    assert cache.terrain_hits == t_hits_before + 3
    assert cache.viewshed_hits == v_hits_before  # launcher shifts must miss viewshed cache
    assert c_l2.shorad_slots == (3,) and c_l1.shorad_slots == (2,) and c_l0.shorad_slots == (1,)
    assert all(c.shorad_slots[0] in c.viewsheds.grids for c in (c_l2, c_l1, c_l0))

    # 4e. Fast end-to-end run_doe_study + write_doe_bundle verification
    base_yaml = tmp_path / "base_doe_scen.yaml"
    base_yaml.write_text(
        yaml.safe_dump(sc_base.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    doe_cfg = DoeConfig(
        name="vv_fast_doe",
        description="Fast V&V end-to-end DOE smoke",
        base_scenario_path=str(base_yaml),
        sampling_method="lhs",
        n_epistemic=2,
        epistemic_seed=11,
        epistemic_factors=EpistemicFactorRanges(
            terrain_roughness_m=EpistemicRange(low=0.0, high=0.0),
        ),
        n_aleatory_seeds=1,
        aleatory_seed_start=100,
        tuning_enabled=False,
        n_blue_orders=1,
        blue_order_seed=22,
        t_max_override_s=2.0,
        viewshed_res_m=250.0,
        traversability_res_m=250.0,
        tactics=[
            TacticSpec(name="High-Dive", policy="red.high_dive"),
            TacticSpec(name="NOE", policy="red.noe"),
        ],
    )
    doe_res = run_doe_study(doe_cfg, workers=1)
    bundle = write_doe_bundle(tmp_path / "out", doe_res)

    md_text = bundle["doe_report"].read_text(encoding="utf-8")
    res_json = json.loads(bundle["doe_results"].read_text(encoding="utf-8"))
    prov_json = json.loads(bundle["provenance"].read_text(encoding="utf-8"))

    assert len(doe_res.episodes) == 4  # 2 epistemic * 1 blue order * 1 seed * 2 tactics
    assert SCIENTIFIC_FRAMING in md_text
    assert "95% Confidence Intervals" in md_text
    assert "Rank Robustness" in md_text
    assert "Model Validity Envelope" in md_text
    for env_line in prov_json["model_validity_envelope"]:
        assert env_line in md_text
    assert res_json["scientific_framing"] == SCIENTIFIC_FRAMING
    assert len(res_json["rank_robustness"]) == 2
    assert "dal_value_destroyed" in res_json["tactic_summaries"]["High-Dive"]
    assert "low" in res_json["tactic_summaries"]["High-Dive"]["dal_value_destroyed"]
    assert "high" in res_json["tactic_summaries"]["High-Dive"]["dal_value_destroyed"]
    assert prov_json["scientific_framing"] == SCIENTIFIC_FRAMING
    assert len(prov_json["model_validity_envelope"]) == 5
    assert "git_sha" in prov_json and "config_sha256" in prov_json
