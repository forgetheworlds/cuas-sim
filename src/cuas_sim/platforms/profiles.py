"""Open-source-calibrated platform / system profiles (M5-scale; values and citations in docs/CALIBRATION.md).

Generic, publicly reported performance classes only (manufacturer brochures, CSIS / ODIN / Reuters / ISW-style open
reporting, Wikipedia with cited sources).  A profile is a *class* ("Shahed-136-class OWA"), not a statement about any
specific unit, and no real site is modelled.  Scenarios opt in per platform with ``airframe: <profile>`` and per
scenario with ``calibration: osint_2026`` (Blue sensors/effectors/EW); without them every M0-M5 model and parameter
is unchanged (bit-identical published evidence).

Units: SI (m, s, kg, m/s, m^2, rad).  ``*_kmh`` comments give the source unit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

KMH = 1.0 / 3.6


@dataclass(frozen=True)
class AirframeProfile:
    name: str
    platform: str  # AIR_FIXED_WING | AIR_QUADCOPTER
    role: str  # strike | decoy | isr
    # --- kinematics ---
    v_cruise: float  # commanded cruise airspeed
    v_max: float  # max level airspeed (full throttle)
    v_min: float  # stall / min controllable airspeed (fixed wing); 0 for multirotor
    v_dive: float  # terminal-dive speed reached in a ~60 deg power-off dive (sets dive drag)
    a_thrust: float  # max thrust / mass (m/s^2) (fixed wing); multirotor uses tw_max
    bank_max_rad: float = float(np.deg2rad(35.0))
    roll_rate: float = 0.8  # rad/s
    climb_max: float = 5.0  # m/s
    dive_gamma_max: float = float(np.deg2rad(70.0))
    tw_max: float = 0.0  # multirotor thrust-to-weight
    tilt_max_rad: float = float(np.deg2rad(55.0))
    endurance_s: float = 3600.0  # at cruise
    # --- payload / signature / cost ---
    mass_kg: float = 1.0
    warhead_kg: float = 0.0
    rcs_m2: float = 0.01
    micro_doppler_rcs: float = 0.0
    vuln_area_m2: float = 0.1  # presented vulnerable area for AHEAD sub-projectile hits
    span_m: float = 1.0
    unit_cost: float = 1000.0
    eo_dim_m: float = 1.0  # critical dimension for EO/IR detection (Johnson-criteria scaling)
    # --- navigation / EW ---
    gnss_js_tol_db: float = 28.0  # J/S at which GNSS tracking is lost (single-antenna commercial ~23-29 dB)
    ins_bias_mps2: float = 0.02  # GNSS-denied INS accelerometer bias (consumer MEMS ~ 1e-2, tactical ~ 2e-3)
    ins_vrw: float = 0.05  # velocity random walk m/s/sqrt(s)
    link: str = "none"  # none (autonomous) | rf (operator RF control link) | fiber
    link_js_tol_db: float = 6.0
    failsafe_s: float = 1.5  # Betaflight 4.5 stage-1 guard (throttle cut), then disarm + drop
    terminal: str = "eo"  # eo (EO/IR or operator video terminal) | coordinate (GNSS/INS aimpoint only)
    aim_sigma_m: float = 2.5  # 1-sigma per axis terminal aim error

    def as_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, AirframeProfile] = {}


def _reg(p: AirframeProfile) -> AirframeProfile:
    PROFILES[p.name] = p
    return p


# Shahed-136 / Geran-2 class one-way-attack (OWA) drone: ~200 kg, 2.5 m span, 50 hp MD-550 piston pusher,
# cruise ~180 km/h, max ~185 km/h, 40-90 kg warhead; 2025 reporting: high cruise then steep dive at ~320-400 km/h.
# Coordinate-guided (GNSS + INS, CRPA "Kometa" anti-jam antenna on Russian builds).
_reg(AirframeProfile(
    name="owa_shahed136", platform="AIR_FIXED_WING", role="strike",
    v_cruise=180 * KMH, v_max=185 * KMH, v_min=25.0, v_dive=90.0,
    a_thrust=2.2,  # ~37 kW shaft x eta 0.6 at 51 m/s -> T ~430 N / 200 kg
    bank_max_rad=float(np.deg2rad(35.0)), roll_rate=0.6, climb_max=4.0, dive_gamma_max=float(np.deg2rad(70.0)),
    endurance_s=11.5 * 3600, mass_kg=200.0, warhead_kg=50.0, rcs_m2=0.2, vuln_area_m2=0.5, span_m=2.5,
    unit_cost=50_000.0, eo_dim_m=2.5, gnss_js_tol_db=50.0, ins_bias_mps2=0.005, ins_vrw=0.02, link="none",
    terminal="coordinate", aim_sigma_m=6.0,
))
# Gerbera-class decoy: plywood/foam Shahed look-alike, 2.5 m span, <=18 kg, max 160 km/h, radar reflector
# (Luneburg lens) imitating a Shahed return (0.05-2.9 m^2), usually unarmed; Kometa-M12 GNSS + INS.
_reg(AirframeProfile(
    name="decoy_gerbera", platform="AIR_FIXED_WING", role="decoy",
    v_cruise=140 * KMH, v_max=160 * KMH, v_min=18.0, v_dive=60.0, a_thrust=2.5,
    bank_max_rad=float(np.deg2rad(35.0)), roll_rate=0.8, climb_max=4.0, endurance_s=4 * 3600,
    mass_kg=18.0, warhead_kg=0.0, rcs_m2=0.3, vuln_area_m2=0.25, span_m=2.5, unit_cost=10_000.0, eo_dim_m=2.5,
    gnss_js_tol_db=50.0, ins_bias_mps2=0.01, ins_vrw=0.03, link="none", terminal="coordinate",
))
# Lancet-3 class loitering munition: 12 kg, 3 kg warhead, cruise 80-110 km/h, terminal dive ~300 km/h,
# 40 min endurance, EO/TV terminal guidance.
_reg(AirframeProfile(
    name="lm_lancet3", platform="AIR_FIXED_WING", role="strike",
    v_cruise=95 * KMH, v_max=110 * KMH, v_min=17.0, v_dive=300 * KMH, a_thrust=3.0,
    bank_max_rad=float(np.deg2rad(45.0)), roll_rate=1.5, climb_max=5.0, dive_gamma_max=float(np.deg2rad(75.0)),
    endurance_s=40 * 60, mass_kg=12.0, warhead_kg=3.0, rcs_m2=0.03, vuln_area_m2=0.06, span_m=1.0,
    unit_cost=35_000.0, eo_dim_m=1.65, gnss_js_tol_db=28.0, ins_bias_mps2=0.02, link="none", terminal="eo",
    aim_sigma_m=1.5,
))
# Operator-flown 7-10" FPV strike quad (RF control/video link): 120-150 km/h, 5-10 min flight time,
# 0.8-2.6 kg (RPG-7-derived) warhead, US$200-1,000; Betaflight failsafe: 1.5 s guard (throttle cut) then drop.
_reg(AirframeProfile(
    name="fpv_rf", platform="AIR_QUADCOPTER", role="strike",
    v_cruise=110 * KMH, v_max=150 * KMH, v_min=0.0, v_dive=150 * KMH, a_thrust=0.0,
    tw_max=3.0, tilt_max_rad=float(np.deg2rad(60.0)), climb_max=12.0, endurance_s=8 * 60,
    mass_kg=2.5, warhead_kg=1.5, rcs_m2=0.012, micro_doppler_rcs=0.02, vuln_area_m2=0.04, span_m=0.3,
    unit_cost=500.0, eo_dim_m=0.35, gnss_js_tol_db=28.0, ins_bias_mps2=0.05, link="rf", link_js_tol_db=6.0,
    failsafe_s=1.5, terminal="eo", aim_sigma_m=1.0,
))
# Fiber-optic FPV: same airframe class, slower (spool + cable drag), no RF link to jam.
_reg(AirframeProfile(
    name="fpv_fiber", platform="AIR_QUADCOPTER", role="strike",
    v_cruise=90 * KMH, v_max=120 * KMH, v_min=0.0, v_dive=120 * KMH, a_thrust=0.0,
    tw_max=2.6, tilt_max_rad=float(np.deg2rad(55.0)), climb_max=10.0, endurance_s=10 * 60,
    mass_kg=3.5, warhead_kg=1.5, rcs_m2=0.015, micro_doppler_rcs=0.02, vuln_area_m2=0.05, span_m=0.35,
    unit_cost=1_500.0, eo_dim_m=0.4, gnss_js_tol_db=28.0, ins_bias_mps2=0.05, link="fiber", terminal="eo",
    aim_sigma_m=1.0,
))
# Orlan-10 class ISR fixed wing (spotter): cruise 90-150 km/h, ~18 kg.
_reg(AirframeProfile(
    name="isr_orlan10", platform="AIR_FIXED_WING", role="isr",
    v_cruise=100 * KMH, v_max=150 * KMH, v_min=16.0, v_dive=55.0, a_thrust=2.5, endurance_s=16 * 3600,
    mass_kg=18.0, warhead_kg=0.0, rcs_m2=0.1, vuln_area_m2=0.15, span_m=3.1, unit_cost=90_000.0, eo_dim_m=3.0,
    gnss_js_tol_db=28.0, ins_bias_mps2=0.01, link="none", terminal="eo",
))


def get_profile(name: str | None) -> AirframeProfile | None:
    if name is None:
        return None
    if name not in PROFILES:
        raise KeyError(f"unknown airframe profile '{name}' (known: {sorted(PROFILES)})")
    return PROFILES[name]


# ---------------------------------------------------------------------------------------------- Blue (osint_2026)
@dataclass(frozen=True)
class BlueCalibration:
    """Blue sensor / effector / EW class parameters selected by ``ScenarioConfig.calibration``."""
    name: str
    # Surveillance radar (S/X-band AESA C-UAS class)
    radar: dict = field(default_factory=dict)
    # 35 mm revolver gun (Oerlikon Revolver Gun Mk3 / Skynex class), AHEAD programmable airburst
    shorad: dict = field(default_factory=dict)
    # Rail-launched turbine C-UAS interceptor (Coyote Block 2 class)
    interceptor: dict = field(default_factory=dict)
    eoir: dict = field(default_factory=dict)
    ew: dict = field(default_factory=dict)
    shorad_fc: dict = field(default_factory=dict)
    # Track management (polar measurement covariance, coast) and interceptor datalink midcourse
    tracker: dict = field(default_factory=dict)
    ix_c2: dict = field(default_factory=dict)


def _r50_K(r50_m: float, sigma_m2: float, pfa: float = 1e-6, F: float = 1.0) -> float:
    """Radar constant K such that the Swerling-1 single-look Pd = 0.5 at ``r50_m`` for ``sigma_m2``."""
    snr50 = np.log(pfa) / np.log(0.5) - 1.0
    return float(snr50 * r50_m**4 / (sigma_m2 * F))


OSINT_2026 = BlueCalibration(
    name="osint_2026",
    # Pd(single look)=0.5 at 5 km for 0.01 m^2 (conservative vs vendor "nano UAV 10 km" maximum detection).
    radar={"K_radar": _r50_K(5000.0, 0.01), "max_range_m": 15000.0, "scan_hz": 1.0},
    shorad={"muzzle_mps": 1050.0, "max_range_m": 4000.0, "slew_rad_s": float(np.deg2rad(115.0)),
            "slew_el_rad_s": float(np.deg2rad(57.0)), "servo_jitter_rad": 0.5e-3, "sigma_disp_rad": 1.0e-3,
            "r_cone_m": 3.5, "n_sub": 152, "a_proj_m2": 0.2, "rounds_per_burst": 10, "rof_rpm": 1000.0,
            "ammo": 252, "reload_s": 300.0, "round_cost": 1_290.0, "open_fire_range_m": 2000.0, "cooldown_s": 0.4, "self_destruct_s": 8.2,
            "calibrated": True},
    interceptor={"boost_accel_mps2": 60.0, "boost_time_s": 2.0, "sustain_accel_mps2": 6.4, "sustain_time_s": 75.0,
                 "drag_coeff": 2.5e-4, "g_max": 10.0, "tau_ap": 0.2, "v_launch": 40.0, "unit_cost": 100_000.0,
                 "energy_drain_sustain": 1.0 / 75.0},
    eoir={"eoir_max_range_m": 6000.0, "eoir_range_per_dim": 1000.0 / 0.35, "eoir_cep_slope": 0.005},
    ew={"jam_eirp_dbm": 50.0},
    shorad_fc={"range_m": 4000.0},
    # 1 Hz revisit: coast 5 s (5 missed looks) before dropping; initial velocity sigma 30 m/s.
    tracker={"p0_vel": 900.0, "max_coast_s": 5.0},
    # Datalink midcourse: extrapolate the last uplinked track for up to 5 s, then retarget to the nearest
    # unassigned confirmed track ahead (re-tasking in flight); self-destruct at end of powered flight + 10 s glide.
    ix_c2={"extrapolate_s": 5.0, "retarget": True, "max_flight_s": 87.0, "retarget_cone_deg": 60.0},
)

CALIBRATIONS = {"osint_2026": OSINT_2026}


def get_calibration(name: str | None) -> BlueCalibration | None:
    if name is None:
        return None
    if name not in CALIBRATIONS:
        raise KeyError(f"unknown calibration '{name}' (known: {sorted(CALIBRATIONS)})")
    return CALIBRATIONS[name]
