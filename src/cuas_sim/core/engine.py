"""Canonical 8-stage 50 Hz lockstep loop with previous-tick perception buffering (SPEC §2.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from cuas_sim.command.defense_scaling import resolve_defense
from cuas_sim.command.blue_fire_control import FireControlState, step_fire_control
from cuas_sim.command.negation import NegationProcessor
from cuas_sim.command.schemas import ScenarioConfig
from cuas_sim.core.enums import Mode, PlatformType, Role, Team
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.state import MAX_SLOTS, WorldState
from cuas_sim.io.metrics import episode_moes
from cuas_sim.io.telemetry import TelemetryBuffer
from cuas_sim.platforms.fixed_wing import FixedWingModel
from cuas_sim.platforms.intent import Intent
from cuas_sim.platforms.interceptor import InterceptorModel
from cuas_sim.platforms.profiles import get_calibration, get_profile
from cuas_sim.platforms.vector_kinematics import ProfileTable, step_fixed_wing_vec, step_quad_vec
from cuas_sim.platforms.quadcopter import QuadcopterModel
from cuas_sim.platforms.static_site import StaticSiteModel
from cuas_sim.platforms.ugv import UgvTrackedModel, UgvWheeledModel
from cuas_sim.policies.baselines.strike import BaselineStrikePolicy
from cuas_sim.systems.comms_ew import CommsEWSystem
from cuas_sim.systems.endgame import EndgameSystem
from cuas_sim.systems.guidance import (
    SeekerParams,
    SeekerTrackFilter,
    TerminalSeeker,
    guided_accel,
    pronav_accel,
)
from cuas_sim.systems.installation import InstallationSystem
from cuas_sim.systems.passive_sensors import PassiveSensorSystem
from cuas_sim.systems.radar import RadarParams, RadarSystem
from cuas_sim.systems.red_terminal import RedTerminalSeeker
from cuas_sim.systems.shorad import ShoradParams, ShoradTurret
from cuas_sim.systems.tracker import CVEKFTracker
from cuas_sim.terrain.installation import InstallationLayout, load_installation
from cuas_sim.terrain.provider import MountainParams, ParametricMountainTerrain
from cuas_sim.terrain.viewshed import ViewshedGrid
from cuas_sim.terrain.wind import WindModel

DT = 0.02
# Default DAL weights when a BlueDefenseOrder omits ``dal_weights`` (soft sensor/shooter sites
# count, not only the hardened bunker).
DEFAULT_DAL_WEIGHTS = {"radar": 0.35, "launcher": 0.25, "defended_asset": 0.40}


@dataclass
class EpisodeResult:
    events: list[dict]
    metrics: dict
    telemetry: TelemetryBuffer
    state: WorldState
    terrain: ParametricMountainTerrain
    logical_hash: str = ""


def _make_policy(rp):
    """Instantiate a registered Red policy (baselines + writable red_candidates)."""
    import cuas_sim.policies.baselines.tactics  # noqa: F401  (registration side effects)
    import cuas_sim.policies.red_candidates  # noqa: F401
    from cuas_sim.core.registries import POLICIES

    name = getattr(rp, "policy", "baseline_strike") or "baseline_strike"
    pp = dict(getattr(rp, "policy_params", {}) or {})
    if name == "baseline_strike":
        wps = rp.waypoints or [[rp.x + 5000, rp.y, rp.desired_alt_m]]
        return BaselineStrikePolicy(wps, rp.alt_mode, rp.speed_mps)
    if name == "bait_split":
        name = "bait_split_strike"
    if name not in POLICIES:
        # Fail loudly: a mis-specified candidate must never silently fall back.
        raise KeyError(f"unknown Red policy '{name}' (registered: {sorted(POLICIES)})")
    target = pp.pop("target_xy", [5200.0, 2500.0])
    start = pp.pop("start_xy", [rp.x, rp.y])
    pp.setdefault("speed", rp.speed_mps)
    if name == "high_dive":
        pp.setdefault("cruise_alt", rp.desired_alt_m)
    elif name == "noe":
        pp.setdefault("agl_m", rp.desired_alt_m)
    elif name == "bait":
        pp.setdefault("alt", rp.desired_alt_m)
    return POLICIES[name](target, start_xy=start, **pp)


@dataclass
class SimEngine:
    cfg: ScenarioConfig
    rng: RngStreams = field(init=False)
    state: WorldState = field(init=False)
    terrain: ParametricMountainTerrain = field(init=False)
    wind: WindModel = field(init=False)
    radar: RadarSystem = field(init=False)
    tracker: CVEKFTracker = field(init=False)
    endgame: EndgameSystem = field(init=False)
    comms: CommsEWSystem = field(init=False)
    passive: PassiveSensorSystem = field(init=False)
    fc: FireControlState = field(init=False)
    telemetry: TelemetryBuffer = field(init=False)
    viewsheds: dict = field(default_factory=dict)
    fw_model: FixedWingModel = field(default_factory=FixedWingModel)
    quad_model: QuadcopterModel = field(default_factory=QuadcopterModel)
    ix_model: InterceptorModel = field(default_factory=InterceptorModel)
    static_model: StaticSiteModel = field(default_factory=StaticSiteModel)
    ugv_w_model: UgvWheeledModel = field(default_factory=UgvWheeledModel)
    ugv_t_model: UgvTrackedModel = field(default_factory=UgvTrackedModel)
    negation: NegationProcessor = field(default_factory=NegationProcessor)
    # M4 RL hook: callable(engine, intents) -> None, may overwrite Red intents after the scripted policy +
    # terminal seeker (stage 5).  None (default) = unchanged M0-M3 behaviour.
    intent_hook: object = None
    policies: dict = field(default_factory=dict)
    seeker: TerminalSeeker = field(default_factory=TerminalSeeker)
    red_terminal: RedTerminalSeeker = field(default_factory=RedTerminalSeeker)
    seeker_filt: SeekerTrackFilter = field(default_factory=SeekerTrackFilter)
    radar_ids: list = field(default_factory=list)
    launcher_ids: list = field(default_factory=list)
    shorad_turrets: list = field(default_factory=list)
    magazine: list = field(default_factory=list)
    events: list = field(default_factory=list)
    _cmd_acc: dict = field(default_factory=dict)
    _prev_pos: np.ndarray = field(default_factory=lambda: np.zeros((MAX_SLOTS, 3)))
    _track_picture: list = field(default_factory=list)
    # M5 installation (None unless the scenario declares ``installation``)
    layout: InstallationLayout | None = None
    installation: InstallationSystem | None = None
    _c2_mu0: float = 0.0
    _site_names: dict = field(default_factory=dict)
    # M5-scale
    capacity: int = MAX_SLOTS
    vector: bool = False
    calib: object = None
    profiles: ProfileTable = field(default=None)
    pending_launch: dict = field(default_factory=dict)  # slot -> launch time (staggered waves)
    _ix_mem: dict = field(default_factory=dict)  # interceptor slot -> (t, track_id, pos, vel) last datalink update
    # defense_scaling: launcher reloads (launcher slot -> reserve interceptor slots / rail capacity / reload state)
    _reserve: dict = field(default_factory=dict)
    _rails_cap: dict = field(default_factory=dict)
    _reload_s: dict = field(default_factory=dict)
    _reload_until: dict = field(default_factory=dict)

    def _capacity(self) -> int:
        cfg = self.cfg
        if cfg.capacity is not None:
            return int(cfg.capacity)
        need = len(cfg.blue.sites) + len(cfg.red.platforms)
        need += sum(
            (s.rails if s.rails is not None else cfg.blue.interceptor_rails) + (s.reserve_rounds or 0)
            for s in cfg.blue.sites
            if s.role == "launcher"
        )
        return MAX_SLOTS if need <= MAX_SLOTS else int(np.ceil(need / 64.0) * 64)

    def __post_init__(self):
        ds = self.cfg.defense_scaling
        if ds is not None and ds.mode != "fixed":  # size Blue to the raid before slots are counted
            self.cfg = resolve_defense(self.cfg, load_installation(self.cfg.installation))
        self.rng = RngStreams(self.cfg.master_seed)
        self.capacity = self._capacity()
        self.calib = get_calibration(self.cfg.calibration)
        any_prof = any(getattr(rp, "airframe", None) for rp in self.cfg.red.platforms)
        k = self.cfg.kernel
        self.vector = k == "vector" or (k == "auto" and (self.calib is not None or any_prof or self.capacity > MAX_SLOTS))
        self.profiles = ProfileTable(self.capacity)
        self.state = WorldState(capacity=self.capacity)
        terr = {**asdict(MountainParams()), **self.cfg.terrain}
        # Epistemic overrides
        epi = dict(self.cfg.epistemic or {})
        if "terrain_roughness_m" in epi:
            terr["roughness_m"] = float(epi["terrain_roughness_m"])
        if "wind_mps" in epi:
            w = float(epi["wind_mps"])
            self.cfg.wind_mean_mps = [w, 0.0]
        if self.cfg.wind_gust_sigma == 0.0 and epi.get("wind_mps"):
            self.cfg.wind_gust_sigma = max(0.5, abs(float(epi["wind_mps"])) * 0.15)
        self.terrain = ParametricMountainTerrain(MountainParams(**terr))
        self.layout = load_installation(self.cfg.installation)
        if self.layout is not None:
            self.layout.grade_terrain(self.terrain)  # earthworks: pads graded before any viewshed / spawn
            self.layout.place_on(self.terrain)
            self.installation = InstallationSystem(self.layout)
        gust = float(self.cfg.wind_gust_sigma)
        self.wind = WindModel(tuple(self.cfg.wind_mean_mps[:2]), gust, n=self.capacity)
        cal = self.calib
        rp = RadarParams(**{**asdict(RadarParams()), **(cal.radar if cal else {}), **(self.cfg.radar or {})})
        if "clutter_agl_m" in epi:
            rp.h_clutter_m = float(epi["clutter_agl_m"])
        if "notch_mps" in epi:
            rp.notch_mps = float(epi["notch_mps"])
        self.radar = RadarSystem(rp)
        self.radar.vectorized = self.vector
        self.tracker = CVEKFTracker(capacity=max(MAX_SLOTS, self.capacity), vectorized=self.vector)
        if cal is not None:
            tp = self.tracker.p
            tp.polar_meas, tp.sig_r_m, tp.sig_az_rad, tp.sig_el_rad = True, rp.range_noise_m, rp.az_noise_rad, rp.el_noise_rad
            tp.p0_vel = float(cal.tracker.get("p0_vel", tp.p0_vel))
            tp.max_coast_s = float(cal.tracker.get("max_coast_s", tp.max_coast_s))
        if "c2_latency_mu" in epi:
            self.tracker.p.c2_mu = float(epi["c2_latency_mu"])
        self.endgame = EndgameSystem()
        self.endgame.installation = self.installation
        self.comms = CommsEWSystem()
        self.passive = PassiveSensorSystem()
        self.passive.vectorized = self.vector
        self.passive.profiles = self.profiles
        self.endgame.profiles = self.profiles
        self.red_terminal.profiles = self.profiles
        if cal is not None:
            self.comms.physical = True
            for kk, vv in cal.ew.items():
                setattr(self.comms.pp, kk, vv)
            for kk, vv in cal.eoir.items():
                setattr(self.passive, kk, vv)
            self.passive.calibrated = True
            self.ix_model = InterceptorModel(**{kk: vv for kk, vv in cal.interceptor.items() if kk != "unit_cost"})
            self.SHORAD_FC_RANGE_M = float(cal.shorad_fc.get("range_m", self.SHORAD_FC_RANGE_M))
        self.fc = FireControlState()
        self.seeker = TerminalSeeker(SeekerParams(range_m=self.cfg.blue.seeker_range_m))
        self.red_terminal.installation = self.installation
        self._c2_mu0 = float(self.tracker.p.c2_mu)
        self.comms.ensure_capacity(self.capacity)
        self.reset()

    def reset(self) -> None:
        self.rng.reseed(self.cfg.master_seed)
        self.endgame.inst_rng = self.rng.installation
        self.state.reset()
        self.wind.reset()
        self.radar.reset()
        self.tracker.reset()
        self.endgame.reset()
        self.comms.reset()
        self.passive.reset()
        self.fc.reset()
        self.seeker.reset()
        self.red_terminal.reset()
        self.seeker_filt.reset()
        self.ugv_w_model.reset()
        self.ugv_t_model.reset()
        self.negation.reset(self.cfg.negation_orders)
        if self.installation is not None:
            self.installation.reset()
            self.tracker.p.c2_mu = self._c2_mu0
        self.events = []
        self.viewsheds = {}
        self.radar_ids = []
        self.launcher_ids = []
        self.shorad_turrets = []
        self.magazine = []
        self.policies = {}
        self._cmd_acc = {}
        self._track_picture = []
        self.passive.esm_ids = []
        self.passive.eoir_ids = []
        self.passive.red_eoir_ids = []
        self.comms.jammer_ids = []
        self.profiles.reset()
        self.pending_launch = {}
        self._ix_mem = {}
        self._reserve = {}
        self._rails_cap = {}
        self._reload_s = {}
        self._reload_until = {}
        self._spawn()
        self._prev_pos = self.state.pos.copy()
        n_steps = int(round(self.cfg.duration_s / self.cfg.dt)) + 2
        self.telemetry = TelemetryBuffer(self.cfg.record_telemetry, max_steps=n_steps, max_entities=self.capacity)

    def _spawn(self) -> None:
        epi = dict(self.cfg.epistemic or {})
        for site in self.cfg.blue.sites:
            i = self.state.allocate_slot()
            self._site_names[i] = site.name
            z = site.z if site.z is not None else float(self.terrain.elevation(site.x, site.y))
            self.state.pos[i] = (site.x, site.y, z)
            self.state.nav_pos[i] = self.state.pos[i]
            self.state.alive[i] = True
            self.state.hp[i] = 1.0
            self.state.energy[i] = 1.0
            self.state.team[i] = Team.BLUE
            self.state.platform_type[i] = PlatformType.STATIC
            self.state.bounding_radius_m[i] = site.bounding_radius_m
            self.state.unit_cost[i] = site.unit_cost
            self.state.mode[i] = Mode.CRUISE
            self.state.vuln_class[i] = 0 if site.vulnerability == "soft" else 1
            dw = self.cfg.blue.dal_weights
            if dw:
                self.state.dal_weight[i] = float(dw.get(site.name, 0.0))
            else:
                self.state.dal_weight[i] = DEFAULT_DAL_WEIGHTS.get(site.role, 0.0)
            vs = None
            if site.role in ("radar", "shorad", "jammer", "esm", "eo_ir"):
                vs = ViewshedGrid(self.terrain, (site.x, site.y), site.mast_height_m, occluders=self.layout)
                self.viewsheds[i] = vs
            if site.role == "radar":
                self.state.role[i] = Role.RADAR_SITE
                self.radar_ids.append(i)
            elif site.role == "launcher":
                self.state.role[i] = Role.LAUNCHER_SITE
                rails = site.rails if site.rails is not None else self.cfg.blue.interceptor_rails
                reserve = int(site.reserve_rounds or 0)
                self.state.ammo[i] = rails
                self.launcher_ids.append(i)
                if reserve:
                    self._reserve[i] = []
                    self._rails_cap[i] = int(rails)
                    self._reload_s[i] = float(site.reload_s or 0.0)
                    self._reload_until[i] = -1.0
                for k_ix in range(rails + reserve):
                    j = self.state.allocate_slot()
                    self.state.pos[j] = self.state.pos[i]
                    self.state.nav_pos[j] = self.state.pos[j]
                    self.state.alive[j] = True
                    self.state.hp[j] = 1.0
                    self.state.energy[j] = 1.0
                    self.state.team[j] = Team.BLUE
                    self.state.platform_type[j] = PlatformType.INTERCEPTOR
                    self.state.role[j] = Role.INTERCEPTOR
                    self.state.bounding_radius_m[j] = 0.4
                    self.state.warhead_mass_kg[j] = 1.5
                    self.state.unit_cost[j] = float(cal.interceptor.get("unit_cost", 25_000.0)) if (cal := self.calib) else 25_000.0
                    self.state.mode[j] = Mode.STOWED
                    self.state.base_rcs_m2[j] = 0.02
                    if k_ix < rails:
                        self.magazine.append({"slot": j, "launcher_id": i, "alive": True, "mode": Mode.STOWED})
                    else:
                        self._reserve[i].append(j)
            elif site.role == "defended_asset":
                self.state.role[i] = Role.DEFENDED_ASSET
                self.state.bounding_radius_m[i] = max(site.bounding_radius_m, 3.0)
            elif site.role == "shorad":
                self.state.role[i] = Role.SHORAD_SITE
                sp = ShoradParams(**(self.calib.shorad if self.calib else {}))
                if site.ammo is not None:
                    sp.ammo = int(site.ammo)
                if site.reload_s is not None:
                    sp.reload_s = float(site.reload_s)
                self.state.ammo[i] = sp.ammo
                tur = ShoradTurret(site_id=i, params=sp, viewshed=vs)
                self.shorad_turrets.append(tur)
            elif site.role == "esm":
                self.state.role[i] = Role.ESM_SITE
                self.passive.esm_ids.append(i)
                self.passive.viewsheds[i] = vs
            elif site.role == "eo_ir":
                self.state.role[i] = Role.EO_IR_SITE
                self.passive.eoir_ids.append(i)
                self.passive.viewsheds[i] = vs
            elif site.role == "jammer":
                self.state.role[i] = Role.JAMMER_SITE
                if not site.active:
                    continue
                self.comms.jammer_ids.append(i)
                self.comms.viewsheds[i] = vs
                self.comms.jam_bearing[i] = 0.0  # beam toward west/approach by default later

        # Point jammers toward approach (west)
        for jid in self.comms.jammer_ids:
            self.comms.jam_bearing[jid] = np.pi  # -X / west

        for rp in self.cfg.red.platforms:
            prof = get_profile(getattr(rp, "airframe", None))
            if prof is not None:
                rp = self._apply_profile(rp, prof)
            i = self.state.allocate_slot()
            self.state.pos[i] = (rp.x, rp.y, rp.z)
            hdg = rp.heading_rad
            spd = rp.speed_mps
            self.state.vel[i] = (spd * np.cos(hdg), spd * np.sin(hdg), 0.0)
            self.state.rpy[i] = (0.0, 0.0, hdg)
            self.state.speed[i] = spd
            self.state.nav_pos[i] = self.state.pos[i]
            self.state.nav_vel[i] = self.state.vel[i]
            self.state.alive[i] = True
            self.state.hp[i] = 1.0
            self.state.energy[i] = 1.0
            self.state.team[i] = Team.RED
            if rp.platform == "AIR_QUADCOPTER":
                self.state.platform_type[i] = PlatformType.QUAD
                self.state.micro_doppler_rcs[i] = float(getattr(rp, "micro_doppler_rcs", 0.0) or 0.02)
            elif rp.platform in ("GROUND_WHEELED", "GROUND_TRACKED"):
                tracked = rp.platform == "GROUND_TRACKED"
                self.state.platform_type[i] = PlatformType.UGV_T if tracked else PlatformType.UGV_W
                um = self.ugv_t_model if tracked else self.ugv_w_model
                self.state.pos[i, 2] = float(self.terrain.elevation(rp.x, rp.y)) + um.p.h_chassis
                self.state.vel[i, 2] = 0.0
                self.state.nav_pos[i] = self.state.pos[i]
                self.state.nav_vel[i] = self.state.vel[i]
            else:
                self.state.platform_type[i] = PlatformType.FIXED_WING
            self.state.role[i] = {"strike": Role.STRIKE, "isr": Role.ISR, "decoy": Role.DECOY}[rp.role]
            rcs = float(rp.base_rcs_m2)
            if "base_rcs_m2" in epi:
                rcs = float(epi["base_rcs_m2"])
            self.state.base_rcs_m2[i] = rcs
            self.state.bounding_radius_m[i] = rp.bounding_radius_m
            self.state.warhead_mass_kg[i] = rp.warhead_mass_kg
            self.state.unit_cost[i] = rp.unit_cost
            self.state.mode[i] = Mode.CRUISE
            self.state.throttle[i] = 0.6
            emit = bool(getattr(rp, "emit_rf", False))
            if self.cfg.red.emcon == "radiate":
                emit = True
            elif self.cfg.red.emcon == "silent":
                emit = emit  # only if explicitly set
            self.state.emitting_rf[i] = emit
            if prof is not None:
                self.profiles.set(i, prof)
                self.state.throttle[i] = 0.8
                c = self.comms
                c.gnss_js_tol_db[i] = prof.gnss_js_tol_db
                c.ins_bias_mps2[i] = prof.ins_bias_mps2
                c.ins_vrw[i] = prof.ins_vrw
                c.link_type[i] = {"none": 0, "rf": 1, "fiber": 2}[prof.link]
                c.link_js_tol_db[i] = prof.link_js_tol_db
                c.failsafe_s[i] = prof.failsafe_s
                g = rp.gcs_xy or [rp.x, rp.y]
                c.gcs_pos[i] = (g[0], g[1], float(self.terrain.elevation(g[0], g[1])) + 2.0)
            if float(getattr(rp, "launch_t", 0.0) or 0.0) > 0.0:
                self.pending_launch[i] = float(rp.launch_t)
                self.state.alive[i] = False
                self.state.mode[i] = Mode.INACTIVE
            pol = _make_policy(rp)
            pol.reset()
            if hasattr(pol, "plan"):  # map-based route planners (UGV A*): static map only, no truth state
                pol.plan(self.terrain)
            self.policies[i] = pol
            if rp.role == "isr":
                self.passive.red_eoir_ids.append(i)

    def _launcher_reloads(self, events) -> None:
        """Crew reload of an empty launcher from its reserve rounds (defense_scaling ratio mode only)."""
        st = self.state
        t = float(st.t)
        for lid, res in self._reserve.items():
            if not res or not st.alive[lid] or int(st.ammo[lid]) > 0:
                continue
            if self._reload_until[lid] < 0:
                self._reload_until[lid] = t + self._reload_s[lid]
                events.append({"t": t, "type": "LAUNCHER_RELOAD_START", "entity_id": int(lid)})
            if t + 1e-9 >= self._reload_until[lid]:
                n = 0
                while res and n < self._rails_cap[lid]:
                    j = res.pop(0)
                    if not st.alive[j]:
                        continue
                    self.magazine.append({"slot": j, "launcher_id": lid, "alive": True, "mode": Mode.STOWED})
                    n += 1
                st.ammo[lid] = n
                self._reload_until[lid] = -1.0
                events.append({"t": t, "type": "LAUNCHER_RELOADED", "entity_id": int(lid), "rounds": n})

    def _apply_profile(self, rp, prof):
        """Fill unset RedPlatformSpec fields from an airframe profile (explicit YAML values win)."""
        given = rp.model_fields_set
        upd = {}
        dflt = {"platform": prof.platform, "role": prof.role, "speed_mps": prof.v_cruise, "base_rcs_m2": prof.rcs_m2,
                "warhead_mass_kg": prof.warhead_kg, "bounding_radius_m": max(prof.span_m / 2.0, 0.15),
                "unit_cost": prof.unit_cost, "micro_doppler_rcs": prof.micro_doppler_rcs}
        for k, v in dflt.items():
            if k not in given:
                upd[k] = v
        return rp.model_copy(update=upd)

    def _activate_launches(self, events) -> None:
        st = self.state
        t = float(st.t)
        due = [i for i, tl in self.pending_launch.items() if t + 1e-9 >= tl]
        for i in due:
            self.pending_launch.pop(i)
            st.alive[i] = True
            st.mode[i] = Mode.CRUISE
            st.nav_pos[i] = st.pos[i]
            st.nav_vel[i] = st.vel[i]
            events.append({"t": t, "type": "RED_LAUNCH", "entity_id": int(i)})

    # SHORAD organic fire-control tracker (analytic EO/FC-radar model, SPEC §5.5 / §1.4 floor)
    SHORAD_FC_RANGE_M = 3000.0
    SHORAD_FC_GATE_M = 150.0
    SHORAD_FC_POS_SIGMA_M = 1.5
    SHORAD_FC_VEL_SIGMA_MPS = 1.0

    # ------------------------------------------------------------------ calibrated interceptor datalink midcourse
    def _ix_midcourse(self, s: int, trk, events) -> bool:
        """Calibrated interceptor C2: remember the last uplinked track, retarget after it is lost or its slot is
        reused, self-destruct at end of flight.  Returns True when the interceptor was destroyed."""
        st, c = self.state, self.calib.ix_c2
        t = float(st.t)
        if float(st.flight_time_s[s]) > float(c.get("max_flight_s", 1e9)):
            st.alive[s] = False
            st.hp[s] = 0.0
            st.mode[s] = Mode.DESTROYED
            events.append({"t": t, "type": "INTERCEPTOR_SELF_DESTRUCT", "entity_id": s})
            self._ix_mem.pop(s, None)
            return True
        bank = self.tracker.bank
        pic = {tr["slot"]: tr for tr in self._track_picture}
        mem = self._ix_mem.get(s)
        if trk is not None and trk in pic:
            tid = int(bank.track_id[trk])
            if mem is None or mem[1] == tid:
                self._ix_mem[s] = (t, tid, pic[trk]["pos"].copy(), pic[trk]["vel"].copy())
                return False
            # slot reused by a different track: treat the assigned track as lost
        elif mem is not None and t - mem[0] <= float(c.get("extrapolate_s", 5.0)):
            return False
        if not c.get("retarget", True) or st.mode[s] == Mode.SEEKER:
            return False
        # Retarget: nearest unassigned confirmed, non-false track inside the forward cone
        taken = set(self.fc.assigned)
        v = st.vel[s]
        sp = max(float(np.linalg.norm(v)), 1e-6)
        cos_c = float(np.cos(np.deg2rad(c.get("retarget_cone_deg", 60.0))))
        best, best_r = None, np.inf
        for slot, tr in pic.items():
            if slot in taken or tr.get("is_false", False):
                continue
            rel = tr["pos"] - st.pos[s]
            r = float(np.linalg.norm(rel))
            if r < 1.0 or float(rel @ v) / (r * sp) < cos_c:
                continue
            if r < best_r:
                best, best_r = slot, r
        for k in [k for k, ix in self.fc.assigned.items() if ix == s]:
            del self.fc.assigned[k]
        self._ix_mem.pop(s, None)
        if best is not None:
            self.fc.assigned[best] = s
            tr = pic[best]
            self._ix_mem[s] = (t, int(bank.track_id[best]), tr["pos"].copy(), tr["vel"].copy())
            events.append({"t": t, "type": "INTERCEPTOR_RETARGET", "entity_id": s, "track_id": int(bank.track_id[best]),
                           "range_m": best_r})
        return False

    def _ix_mem_track(self, s: int, trk):
        mem = self._ix_mem.get(s)
        if mem is None:
            return None
        dtm = float(self.state.t) - mem[0]
        return {"slot": trk, "pos": mem[2] + mem[3] * dtm, "vel": mem[3], "is_false": False}

    def _shorad_fc_picture(self, tur) -> list[dict]:
        """Refine cued EKF tracks with the turret's own fire-control sensor.

        A real AHEAD-class turret does not fire on the surveillance radar's C2-delayed track: it
        slews an organic FC tracker onto the cue.  If a true Red body lies within the cue gate,
        inside FC range and in the turret's viewshed, the track used for ballistic lead is the FC
        measurement (truth + Gaussian noise; constant-velocity lead, so target maneuver during
        shell time-of-flight still produces the analytic 0.5·a·t² miss).  False tracks and
        un-acquired cues pass through unrefined.
        """
        st = self.state
        gun = st.pos[tur.site_id]
        reds = np.flatnonzero(st.allocated & st.alive & (st.team == Team.RED))
        if self.vector:
            return self._shorad_fc_picture_vec(tur, gun, reds)
        out = []
        rng = self.rng.shorad_fc
        lim = self.SHORAD_FC_RANGE_M + self.SHORAD_FC_GATE_M + 1.0
        for tr in self._track_picture:
            # (broad phase) a track farther than FC range + gate from the gun cannot be refined
            if reds.size and not tr.get("is_false", False) and float(np.sum((tr["pos"] - gun) ** 2)) <= lim * lim:
                d = np.linalg.norm(st.pos[reds] - tr["pos"], axis=1)
                j = int(np.argmin(d))
                rid = int(reds[j])
                if (
                    d[j] <= self.SHORAD_FC_GATE_M
                    and float(np.linalg.norm(st.pos[rid] - gun)) <= self.SHORAD_FC_RANGE_M
                    and (tur.viewshed is None or bool(tur.viewshed.visible(*st.pos[rid])))
                ):
                    tr = dict(tr)
                    tr["pos"] = st.pos[rid] + rng.normal(0.0, self.SHORAD_FC_POS_SIGMA_M, 3)
                    tr["vel"] = st.vel[rid] + rng.normal(0.0, self.SHORAD_FC_VEL_SIGMA_MPS, 3)
                    tr["fc_lock"] = True
            out.append(tr)
        return out

    def _shorad_fc_picture_vec(self, tur, gun, reds) -> list[dict]:
        st = self.state
        pic = self._track_picture
        if not pic or reds.size == 0:
            return list(pic)
        T = np.array([tr["pos"] for tr in pic])
        RP = st.pos[reds]
        d = np.sqrt(np.sum((T[:, None, :] - RP[None, :, :]) ** 2, axis=2))
        j = np.argmin(d, axis=1)
        dmin = d[np.arange(len(pic)), j]
        rg = np.sqrt(np.sum((RP - gun) ** 2, axis=1))[j]
        ok = (dmin <= self.SHORAD_FC_GATE_M) & (rg <= self.SHORAD_FC_RANGE_M)
        ok &= ~np.array([bool(tr.get("is_false", False)) for tr in pic])
        if tur.viewshed is not None and np.any(ok):
            q = RP[j[ok]]
            ok[ok] = np.asarray(tur.viewshed.visible(q[:, 0], q[:, 1], q[:, 2]), bool)
        k = np.flatnonzero(ok)
        out = list(pic)
        if k.size:
            z = self.rng.shorad_fc.standard_normal((k.size, 6))
            for n, ti in enumerate(k):
                rid = int(reds[j[ti]])
                tr = dict(pic[ti])
                tr["pos"] = st.pos[rid] + self.SHORAD_FC_POS_SIGMA_M * z[n, :3]
                tr["vel"] = st.vel[rid] + self.SHORAD_FC_VEL_SIGMA_MPS * z[n, 3:]
                tr["fc_lock"] = True
                out[ti] = tr
        return out

    def step(self) -> None:
        dt = self.cfg.dt
        st = self.state
        tick_events: list[dict] = []
        if self.pending_launch:
            self._activate_launches(tick_events)

        # 1. Sensors
        prev_scan_t = self.radar.next_scan_t
        self.negation.step(float(st.t), tick_events)
        radar_ids = [] if self.negation.radar_is_dark(float(st.t)) else self.radar_ids
        inst = self.installation
        if inst is not None:
            # M5 base services (previous-tick state): unpowered / unlinked sites drop out this tick
            off = inst.offline_sites()
            if off:
                radar_ids = [i for i in radar_ids if self._site_names.get(i) not in off]
            extra = inst.extra_c2_latency_s()
            self.tracker.p.c2_mu = (
                self._c2_mu0 if extra == 0.0 else float(np.log(np.exp(self._c2_mu0) + extra))
            )
            saved = (self.passive.esm_ids, self.passive.eoir_ids, self.comms.jammer_ids)
            if off:
                self.passive.esm_ids = [i for i in saved[0] if self._site_names.get(i) not in off]
                self.passive.eoir_ids = [i for i in saved[1] if self._site_names.get(i) not in off]
                self.comms.jammer_ids = [i for i in saved[2] if self._site_names.get(i) not in off]
        dets = self.radar.step(
            st, radar_ids, self.viewsheds, self.terrain, self.rng.radar, self.rng.false_plots, tick_events
        )
        scan_tick = self.radar.next_scan_t != prev_scan_t
        esm, eoir = self.passive.step(st, self.terrain, self.rng.radar, tick_events)
        # Feed EO/IR as position detections into tracker
        from cuas_sim.systems.radar import Detection

        for d in eoir:
            if d.sensor_id in self.passive.eoir_ids:  # Blue only into Blue tracker
                dets.append(Detection(d.sensor_id, d.target_id, d.t, d.pos, 0.0, 0.0, 0.0, 2.0, False, float(d.cep_m)))

        # 2. Comms & EW (+ GNSS drift)
        self.comms.step(st, self.terrain, self.rng.gnss_drift, tick_events, dt)
        if inst is not None:
            self.passive.esm_ids, self.passive.eoir_ids, self.comms.jammer_ids = saved

        # 3. Tracker
        self.tracker.predict(dt)
        self.tracker.update(dets, st.t, self.rng.c2_latency, tick_events, scan_tick=scan_tick)
        new_picture = []
        for slot, x, P in self.tracker.authorized_tracks(st.t):
            new_picture.append(
                {
                    "slot": int(slot),
                    "confirmed": True,
                    "authorized": True,
                    "pos": x[:3].copy(),
                    "vel": x[3:].copy(),
                    "is_false": bool(self.tracker.bank.is_false[slot]),
                    "P": P,
                }
            )

        # 4. C2 / fire control + SHORAD on buffered picture
        blue_order = self.cfg.blue.model_dump()
        if self.negation.ew_bearing is not None:
            for jid in self.comms.jammer_ids:
                self.comms.jam_bearing[jid] = self.negation.ew_bearing
        launchers = []
        for lid in self.launcher_ids:
            launchers.append(
                {
                    "id": int(lid),
                    "alive": bool(st.alive[lid]),
                    "ammo": int(st.ammo[lid]),
                    "cooldown_s": float(st.cooldown_s[lid]),
                    "mode": int(st.mode[lid]),
                    "energy": float(st.energy[lid]),
                    "pos": st.pos[lid].copy(),
                    "viewshed": self.viewsheds.get(self.radar_ids[0]) if self.radar_ids else None,
                }
            )
        for m in self.magazine:
            s = m["slot"]
            m["alive"] = bool(st.alive[s])
            m["mode"] = int(st.mode[s])
            m["pos"] = st.pos[s].copy()
            m["vel"] = st.vel[s].copy()
        ix_order = self.negation.order_for(float(st.t), blue_order, "interceptor")
        if inst is not None and inst.interceptor_hold():
            ix_order = {**ix_order, "wcs": 0}  # C2 handover / loss: no engagement authority (WEAPONS_HOLD)
        if self.calib is not None:
            ix_order = {**ix_order, "strict_rails": True}
        launches, cmd_acc = step_fire_control(
            st.t,
            ix_order,
            launchers,
            self.magazine,
            self._track_picture,
            self.fc,
            N_prime=self.cfg.blue.N_prime,
        )
        self._cmd_acc = cmd_acc
        for cmd in launches:
            s = cmd.interceptor_slot
            lid = cmd.launcher_id
            st.mode[s] = Mode.MIDCOURSE
            st.pos[s] = st.pos[lid].copy()
            st.pos[s, 2] += 40.0
            aim = cmd.aim_pos - st.pos[s]
            if np.linalg.norm(aim) < 1:
                aim = np.array([1.0, 0.0, 0.2])
            aim = aim / np.linalg.norm(aim)
            st.vel[s] = aim * self.ix_model.v_launch
            st.flight_time_s[s] = 0.0
            st.energy[s] = 1.0
            st.ammo[lid] = max(0, int(st.ammo[lid]) - 1)
            st.cooldown_s[lid] = 2.0
            for m in self.magazine:
                if m["slot"] == s:
                    m["mode"] = Mode.MIDCOURSE
            tick_events.append(
                {
                    "t": float(st.t),
                    "type": "INTERCEPTOR_LAUNCH",
                    "entity_id": int(s),
                    "track_id": int(cmd.track_slot),
                }
            )
            self._cmd_acc[s] = guided_accel(
                st.pos[s], st.vel[s], cmd.aim_pos, cmd.aim_vel, self.cfg.blue.N_prime, terrain=self.terrain
            )
        for lid in self.launcher_ids:
            st.cooldown_s[lid] = max(0.0, float(st.cooldown_s[lid]) - dt)
        if self._reserve:
            self._launcher_reloads(tick_events)

        wind_mean = np.array([self.cfg.wind_mean_mps[0], self.cfg.wind_mean_mps[1], 0.0])
        all_bursts = []
        for tur in self.shorad_turrets:
            picture = self._shorad_fc_picture(tur)
            all_bursts.extend(
                tur.step(
                    st,
                    picture,
                    self.negation.order_for(float(st.t), blue_order, "shorad"),
                    wind_mean[:2],
                    self.rng.endgame,
                    tick_events,
                    st.t,
                    dt,
                )
            )
        if all_bursts:
            self.endgame.queue_airbursts(all_bursts, st.t)

        # 5. Red policies (nav-state midcourse) + Red EO/IR terminal seeker overrides
        intents: dict[int, Intent] = {}
        obs = {"t": float(st.t)}
        for eid, pol in self.policies.items():
            if st.alive[eid]:
                intents[eid] = pol.act(st.nav_pos[eid], st.nav_vel[eid], obs)
        intents.update(
            self.red_terminal.step(st, self.policies, self.terrain, self.rng.red_terminal, tick_events)
        )
        if self.intent_hook is not None:
            self.intent_hook(self, intents)

        # Seeker / midcourse guidance
        reds = np.flatnonzero(st.allocated & st.alive & (st.team == Team.RED))
        for m in self.magazine:
            s = m["slot"]
            if not st.alive[s] or st.mode[s] in (Mode.STOWED, Mode.DESTROYED, Mode.INACTIVE):
                continue
            trk = next((tr for tr, ix in self.fc.assigned.items() if ix == s), None)
            pred = None
            tr = None
            if self.calib is not None and self.calib.ix_c2:
                if self._ix_midcourse(int(s), trk, tick_events):
                    continue
                trk = next((tr for tr, ix in self.fc.assigned.items() if ix == s), None)
            if trk is not None:
                tr = next((t for t in self._track_picture if t["slot"] == trk), None)
                if tr is None and self.calib is not None:
                    tr = self._ix_mem_track(int(s), trk)
                if tr is not None:
                    pred = tr["pos"] - st.pos[s]
                    self._cmd_acc[s] = guided_accel(
                        st.pos[s],
                        st.vel[s],
                        tr["pos"],
                        tr["vel"],
                        self.cfg.blue.N_prime,
                        terrain=self.terrain,
                    )
            R_to_pred = float(np.linalg.norm(pred)) if pred is not None else 1e9
            if R_to_pred < self.cfg.blue.seeker_range_m or st.mode[s] == Mode.SEEKER:
                cands = [
                    (int(rid), st.pos[rid].copy(), st.vel[rid].copy(), float(st.base_rcs_m2[rid]))
                    for rid in reds
                ]
                pred_los = pred if pred is not None else st.vel[s]
                fs = self.seeker_filt.state.get(int(s))
                if st.mode[s] == Mode.SEEKER and fs is not None:
                    # Track-while-locked: gate on the seeker's own predicted LOS, not the lagged
                    # radar track (which can be >0.15 rad off at short range and break lock).
                    pred_los = fs[0] + fs[1] * dt
                est, eid = self.seeker.measure(st.pos[s], st.vel[s], cands, pred_los, self.rng["seeker"])
                if est is not None and eid is not None:
                    if st.mode[s] != Mode.SEEKER:
                        tick_events.append(
                            {
                                "t": float(st.t),
                                "type": "SEEKER_HANDOFF",
                                "entity_id": int(s),
                                "lock_id": int(eid),
                            }
                        )
                    st.mode[s] = Mode.SEEKER
                    v_rel0 = (tr["vel"] - st.vel[s]) if tr is not None else None
                    r_hat, v_hat = self.seeker_filt.update(int(s), est, dt, v_rel0)
                elif st.mode[s] == Mode.SEEKER:
                    # Momentary seeker drop-out (FOV/gate): coast the relative-state filter
                    fc = self.seeker_filt.coast(int(s), dt)
                    r_hat, v_hat = fc if fc is not None else (None, None)
                else:
                    r_hat = v_hat = None
                if r_hat is not None:
                    a = pronav_accel(np.zeros(3), np.zeros(3), r_hat, v_hat, self.cfg.blue.N_prime)
                    if float(np.linalg.norm(r_hat)) > self.cfg.blue.seeker_range_m * 0.4:
                        # terrain-clearance bias far out only (target-AGL adaptive floor)
                        a = a + guided_accel(
                            st.pos[s],
                            st.vel[s],
                            st.pos[s] + r_hat,
                            st.vel[s] + v_hat,
                            0.0,
                            terrain=self.terrain,
                            loft=True,
                        )
                    self._cmd_acc[s] = a

        # 6. Platforms
        self._prev_pos = st.pos.copy()
        fw_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.FIXED_WING))
        if fw_idx.size:
            wind = self.wind.step(fw_idx, dt, self.rng.wind)
            prof = self.profiles.has[fw_idx]
            if np.any(~prof):
                lk = ~prof
                self.fw_model.step(st, fw_idx[lk], [intents.get(int(i), Intent()) for i in fw_idx[lk]], self.terrain,
                                   wind[lk], dt, tick_events)
            if np.any(prof):
                step_fixed_wing_vec(st, fw_idx[prof], [intents.get(int(i), Intent()) for i in fw_idx[prof]],
                                    self.terrain, wind[prof], dt, tick_events, self.profiles)
        quad_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.QUAD))
        if quad_idx.size:
            wind = self.wind.step(quad_idx, dt, self.rng.wind)
            prof = self.profiles.has[quad_idx]
            if np.any(~prof):
                lk = ~prof
                self.quad_model.step(st, quad_idx[lk], [intents.get(int(i), Intent()) for i in quad_idx[lk]],
                                     self.terrain, wind[lk], dt, tick_events)
            if np.any(prof):
                cut = (self.comms.link_lost_s > 0.0) | self.comms.failsafe
                step_quad_vec(st, quad_idx[prof], [intents.get(int(i), Intent()) for i in quad_idx[prof]],
                              self.terrain, wind[prof], dt, tick_events, self.profiles, throttle_cut=cut)
        ix_idx = np.flatnonzero(
            st.allocated
            & st.alive
            & (st.platform_type == PlatformType.INTERCEPTOR)
            & (st.mode != Mode.STOWED)
            & (st.mode != Mode.DESTROYED)
        )
        if ix_idx.size:
            wind = np.zeros((ix_idx.size, 3))
            cmd = np.zeros((ix_idx.size, 3))
            for k, i in enumerate(ix_idx):
                cmd[k] = self._cmd_acc.get(int(i), np.zeros(3))
            self.ix_model.step(st, ix_idx, None, self.terrain, wind, dt, tick_events, cmd_acc=cmd)
        for ptype, um in ((PlatformType.UGV_W, self.ugv_w_model), (PlatformType.UGV_T, self.ugv_t_model)):
            u_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == ptype))
            if u_idx.size:
                um.step(
                    st,
                    u_idx,
                    [intents.get(int(i), Intent()) for i in u_idx],
                    self.terrain,
                    None,
                    dt,
                    tick_events,
                )
                st.nav_pos[u_idx] = st.pos[
                    u_idx
                ]  # UGV nav: wheel odometry + map matching (no GNSS drift model)
                st.nav_vel[u_idx] = st.vel[u_idx]
        st_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.STATIC))
        if st_idx.size:
            self.static_model.step(
                st, st_idx, None, self.terrain, np.zeros((st_idx.size, 3)), dt, tick_events
            )

        # 7. Endgame
        self.endgame.step(st, self._prev_pos, dt, tick_events, self.rng.endgame)
        if inst is not None:
            if inst.alt_toc_site is not None:
                alt = [i for i, n in self._site_names.items() if n == inst.alt_toc_site]
                inst.alt_toc_alive = bool(st.alive[alt[0]]) if alt else True
            inst.step(float(st.t), dt, tick_events, self.rng.installation, blast_slots=self._secondary_blast)

        # 8. Telemetry
        st.t += dt
        st.step_idx += 1
        self.events.extend(tick_events)
        auth = list(self.tracker.authorized_tracks(st.t))
        self.telemetry.record(st, tick_events, auth)
        self._track_picture = new_picture

    def _secondary_blast(self, pos, W_kg: float, t: float, events: list) -> None:
        """Sympathetic detonation of an installation magazine: blast Blue static sites (structures are handled
        by
        the installation system itself)."""
        st = self.state
        assets = np.flatnonzero(
            st.allocated & st.alive & (st.team == Team.BLUE) & (st.platform_type == PlatformType.STATIC)
        )
        self.endgame.blast_sites(
            st,
            np.asarray(pos, float),
            W_kg,
            assets,
            events,
            t,
            effector=None,
            kind="SECONDARY_BLAST",
            shield=self.endgame._site_shield(st, pos, assets),
        )

    def run(self) -> EpisodeResult:
        n = int(round(self.cfg.duration_s / self.cfg.dt))
        st = self.state
        red_air = st.allocated & (st.team == Team.RED) & (st.platform_type != PlatformType.STATIC)
        grace = int(round(2.0 / self.cfg.dt))
        quiet = 0
        for _ in range(n):
            self.step()
            # Early termination: no Red air platform alive for 2 s (outcome is decided; Blue
            # cannot lose more value).  Saves sweep time; telemetry still covers the decision.
            quiet = 0 if (np.any(st.alive & red_air) or self.pending_launch) else quiet + 1
            if self.cfg.early_stop and quiet >= grace:
                break
        moes = episode_moes(self.state, self.events, self.cfg, installation=self.installation)
        metrics = {
            "duration_s": self.cfg.duration_s,
            "t_end_s": float(self.state.t),
            "steps": self.state.step_idx,
            **moes,
            "blue_alive_static": int(
                np.sum(
                    self.state.alive
                    & (self.state.team == Team.BLUE)
                    & (self.state.platform_type == PlatformType.STATIC)
                )
            ),
        }
        return EpisodeResult(
            events=self.events,
            metrics=metrics,
            telemetry=self.telemetry,
            state=self.state,
            terrain=self.terrain,
            logical_hash=self.telemetry.logical_hash() if self.telemetry.enabled else "",
        )


def load_scenario(path: str | Path, overrides: list[str] | None = None) -> ScenarioConfig:
    data = yaml.safe_load(Path(path).read_text())
    if overrides:
        from cuas_sim.command.defense_scaling import apply_overrides

        data = apply_overrides(data, overrides)
    return ScenarioConfig.model_validate(data)


def run_episode(cfg: ScenarioConfig) -> EpisodeResult:
    eng = SimEngine(cfg)
    return eng.run()
