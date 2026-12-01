"""Analytic Radar V&V benchmarks (SPEC §5.1, §8.1.1).

Verifies:
1. Empirical Swerling-1 detection probability across 20,000 fixed-geometry trials
   against closed-form Pd = Pfa ** (1 / (1 + SNR)) within 4-sigma binomial tolerance.
2. Pulse-limited clutter-band 1/R^3 scaling (CNR * R^3 constant inside clutter band,
   0 outside) and 1/R^4 target SNR scaling outside the clutter band.
3. Rotor micro-Doppler floor keeping hovering quadcopters detectable in the zero-Doppler
   notch inside ground clutter relative to zero-micro-Doppler fixed-wing targets.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cuas_sim.command.picture import IntentBuffers, TacticalPicture
from cuas_sim.command.schemas import (
    BlueDefenseOrder,
    RadarConfig,
    RedGroup,
    RedStrikePlan,
    Scenario,
    SimConfig,
    SiteConfig,
    TerrainConfig,
)
from cuas_sim.core.engine import EpisodeContext, PlotBuffer
from cuas_sim.core.events import EventLog
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.core.state import PlatformType, Role, Team, WorldState
from cuas_sim.systems.radar import RadarSystem, clutter_cnr, radar_snr, swerling1_pd


def _build_flat_radar_scenario(
    k_radar: float = 2.0e14,
    p_fa: float = 1.0e-6,
    clutter_agl_m: float = 150.0,
) -> Scenario:
    return Scenario(
        name="vv_radar_bench",
        sim=SimConfig(dt=0.02, t_max=1.0, policy_hz=10, record_telemetry=False),
        terrain=TerrainConfig(
            kind="parametric",
            bounds_xy_m=(-4000.0, 4000.0, -4000.0, 4000.0),
            grid_res_m=100.0,
            ridge_height_m=0.0,
            flank_slope=0.0,
            roughness_m=0.0,
        ),
        blue=BlueDefenseOrder(
            sites=[
                SiteConfig(
                    name="radar_vv",
                    pos_xy_m=(0.0, 0.0),
                    role="RADAR_SITE",
                    dal_weight=1.0,
                    mast_height_m=0.0,
                    radar=RadarConfig(
                        enabled=True,
                        scan_hz=50.0,
                        k_radar=k_radar,
                        p_fa=p_fa,
                        clutter_agl_m=clutter_agl_m,
                        clutter_ref_cnr=8.0,
                        clutter_ref_range_m=2000.0,
                        notch_mps=4.0,
                        notch_attenuation=0.05,
                        lambda_fa=0.0,
                        r_max_m=10000.0,
                        sensor_mast_height_m=0.0,
                    ),
                )
            ]
        ),
        red=RedStrikePlan(
            groups=[
                RedGroup(
                    name="dummy",
                    count=1,
                    start_xy_m=(1000.0, 0.0),
                    start_alt_m=500.0,
                    alt_mode="ASL",
                    waypoints_xy_m=[(1000.0, 0.0)],
                )
            ]
        ),
    )


@pytest.mark.vv
@pytest.mark.parametrize(
    ("range_xy", "alt_z", "base_rcs"),
    [
        (900.0, 600.0, 0.05),
        (1200.0, 800.0, 0.04),
    ],
)
def test_vv_swerling1_pd_20000_trials(range_xy: float, alt_z: float, base_rcs: float) -> None:
    """20,000 fixed-geometry RadarSystem scans match Swerling-1 Pd within 4-sigma binomial."""
    k_radar = 1.5e15
    p_fa = 1.0e-6
    scenario = _build_flat_radar_scenario(k_radar=k_radar, p_fa=p_fa, clutter_agl_m=150.0)
    compiled = compile_scenario(scenario)

    state = WorldState.create()
    state.reset()
    # Slot 0: static Blue radar at origin
    r_slot = state.allocate(
        team=Team.BLUE,
        platform_type=PlatformType.STATIC_SITE,
        role=Role.RADAR_SITE,
        name="radar_vv",
        pos=(0.0, 0.0, 0.0),
    )
    assert r_slot == 0

    # Slots 1..50: 50 stationary Red targets at identical fixed geometry well above clutter band
    # and high grazing angle (> 0.4 rad so F_mp -> 1.0 to < 1e-10).
    n_targets = 50
    n_scans = 400
    n_trials = n_targets * n_scans  # 20,000 independent trials
    for _ in range(n_targets):
        state.allocate(
            team=Team.RED,
            platform_type=PlatformType.AIR_FIXED_WING,
            role=Role.STRIKE,
            pos=(range_xy, 0.0, alt_z),
            vel=(0.0, 0.0, 0.0),
            base_rcs_m2=base_rcs,
            micro_doppler_rcs=0.0,
        )

    rng = RngStreams(2026)
    ctx = EpisodeContext(
        state=state,
        rng=rng,
        compiled=compiled,
        intent=IntentBuffers.create(),
        plots=PlotBuffer(),
        picture_visible=TacticalPicture.empty(0.0),
        picture_pending=None,
        launch_orders=[],
        events=EventLog(record_verbose=False),
        tick=0,
        t=0.0,
    )
    radar = RadarSystem(compiled)
    radar.reset(ctx)

    detections = 0
    for tick in range(n_scans):
        ctx.tick = tick
        ctx.t = tick * 0.02
        ctx.plots.clear()
        radar.step(ctx)
        detections += sum(1 for p in ctx.plots.radar_plots if not p.is_false_plot)

    # Independent closed-form Swerling-1 Pd from SPEC §5.1 (outside clutter band, F_mp ~ 1)
    r_slant = math.hypot(range_xy, alt_z)
    snr_analytic = (k_radar * base_rcs) / (r_slant**4)
    pd_analytic = p_fa ** (1.0 / (1.0 + snr_analytic))

    # Sanity check direct helper parity as well
    assert swerling1_pd(snr_analytic, p_fa) == pytest.approx(pd_analytic, rel=1e-12)

    pd_empirical = detections / n_trials
    sigma_binom = math.sqrt(pd_analytic * (1.0 - pd_analytic) / n_trials)
    assert 0.05 < pd_analytic < 0.95  # non-degenerate operating regime
    assert abs(pd_empirical - pd_analytic) <= 4.0 * sigma_binom


@pytest.mark.vv
def test_vv_clutter_r3_and_target_r4_scaling() -> None:
    """Verify CNR * R^3 constant inside clutter band, 0 outside, and SNR * R^4 in clear air."""
    clutter_agl_m = 150.0
    cnr_ref = 10.0
    r_ref = 2000.0
    cnr_const = cnr_ref * (r_ref**3)
    k_radar = 1.5e14
    ranges = np.array([500.0, 1000.0, 2000.0, 4000.0], dtype=np.float64)

    # Inside clutter band: CNR * R^3 is invariant
    cnr_in = clutter_cnr(ranges, h_agl_m=np.full_like(ranges, 50.0), clutter_agl_m=clutter_agl_m,
                         cnr_ref_const=cnr_const)
    assert np.allclose(cnr_in * (ranges**3), cnr_const, rtol=1e-12)

    # Outside clutter band: CNR == 0.0
    cnr_out = clutter_cnr(ranges, h_agl_m=np.full_like(ranges, 250.0), clutter_agl_m=clutter_agl_m,
                          cnr_ref_const=cnr_const)
    assert np.all(cnr_out == 0.0)

    # Clear air (h_agl > clutter_agl_m, grazing_rad=None -> F_mp=1): SNR * R^4 == K * sigma
    rcs = 0.08
    snr_clear = radar_snr(
        range_m=ranges,
        rcs_m2=np.full_like(ranges, rcs),
        h_agl_m=np.full_like(ranges, 300.0),
        radial_vel_mps=np.full_like(ranges, 30.0),
        micro_doppler_rcs=np.zeros_like(ranges),
        k_radar=k_radar,
        clutter_agl_m=clutter_agl_m,
        cnr_const=cnr_const,
        notch_mps=4.0,
        grazing_rad=None,
    )
    assert np.allclose(snr_clear * (ranges**4), k_radar * rcs, rtol=1e-12)


@pytest.mark.vv
def test_vv_micro_doppler_hover_detectability() -> None:
    """Hovering quadcopter (micro_doppler_rcs > 0) stays detectable inside zero-Doppler notch."""
    k_radar = 1.5e15
    p_fa = 1.0e-6
    clutter_agl_m = 150.0
    cnr_const = 1.0 * (2000.0**3)
    r_m = 450.0
    h_agl = 40.0
    psi_g = math.atan2(h_agl, r_m)

    snr_fw = radar_snr(
        range_m=r_m,
        rcs_m2=0.05,
        h_agl_m=h_agl,
        radial_vel_mps=0.0,
        micro_doppler_rcs=0.0,
        k_radar=k_radar,
        clutter_agl_m=clutter_agl_m,
        cnr_const=cnr_const,
        notch_mps=4.0,
        notch_attenuation=0.05,
        grazing_rad=psi_g,
    )
    snr_quad = radar_snr(
        range_m=r_m,
        rcs_m2=0.05,
        h_agl_m=h_agl,
        radial_vel_mps=0.0,
        micro_doppler_rcs=0.04,
        k_radar=k_radar,
        clutter_agl_m=clutter_agl_m,
        cnr_const=cnr_const,
        notch_mps=4.0,
        notch_attenuation=0.05,
        grazing_rad=psi_g,
    )

    pd_fw = swerling1_pd(snr_fw, p_fa)
    pd_quad = swerling1_pd(snr_quad, p_fa)
    assert snr_quad > 10.0 * snr_fw
    assert pd_quad > 0.25
    assert pd_quad > pd_fw
