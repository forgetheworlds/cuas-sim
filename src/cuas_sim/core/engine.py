"""Canonical 8-stage 50 Hz lockstep loop with previous-tick perception buffering (SPEC §2.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from cuas_sim.command.blue_fire_control import FireControlState, step_fire_control
from cuas_sim.command.schemas import ScenarioConfig
from cuas_sim.core.enums import Mode, PlatformType, Role, Team
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.state import MAX_SLOTS, WorldState
from cuas_sim.io.metrics import episode_moes, summarize_events
from cuas_sim.io.telemetry import TelemetryBuffer
from cuas_sim.platforms.fixed_wing import FixedWingModel
from cuas_sim.platforms.intent import Intent
from cuas_sim.platforms.interceptor import InterceptorModel
from cuas_sim.platforms.quadcopter import QuadcopterModel
from cuas_sim.platforms.static_site import StaticSiteModel
from cuas_sim.policies.baselines.strike import BaselineStrikePolicy
from cuas_sim.policies.baselines.tactics import BaitPolicy, BaitSplitStrikePolicy, HighDivePolicy, NOEPolicy
from cuas_sim.systems.comms_ew import CommsEWSystem
from cuas_sim.systems.endgame import EndgameSystem
from cuas_sim.systems.guidance import SeekerParams, TerminalSeeker, guided_accel
from cuas_sim.systems.passive_sensors import PassiveSensorSystem
from cuas_sim.systems.radar import RadarParams, RadarSystem
from cuas_sim.systems.shorad import ShoradParams, ShoradTurret
from cuas_sim.systems.tracker import CVEKFTracker
from cuas_sim.terrain.provider import MountainParams, ParametricMountainTerrain
from cuas_sim.terrain.viewshed import ViewshedGrid
from cuas_sim.terrain.wind import WindModel

DT = 0.02


@dataclass
class EpisodeResult:
    events: list[dict]
    metrics: dict
    telemetry: TelemetryBuffer
    state: WorldState
    terrain: ParametricMountainTerrain
    logical_hash: str = ""


def _make_policy(rp):
    name = getattr(rp, "policy", "baseline_strike") or "baseline_strike"
    pp = dict(getattr(rp, "policy_params", {}) or {})
    target = pp.get("target_xy", [5200.0, 2500.0])
    start = pp.get("start_xy", [rp.x, rp.y])
    if name == "high_dive":
        return HighDivePolicy(target, dive_pitch_rad=pp.get("dive_pitch_rad", 0.45),
                              cruise_alt=pp.get("cruise_alt", rp.desired_alt_m),
                              speed=rp.speed_mps, start_xy=start)
    if name == "noe":
        return NOEPolicy(target, agl_m=pp.get("agl_m", rp.desired_alt_m),
                         speed=rp.speed_mps, start_xy=start, y_offset=pp.get("y_offset", 0.0))
    if name == "bait":
        return BaitPolicy(target, speed=rp.speed_mps, alt=rp.desired_alt_m, start_xy=start,
                          y_offset=pp.get("y_offset", 400.0))
    if name in ("bait_split_strike", "bait_split"):
        return BaitSplitStrikePolicy(target, delay_s=pp.get("delay_s", 15.0),
                                     agl_m=pp.get("agl_m", 80.0), speed=rp.speed_mps,
                                     start_xy=start, y_offset=pp.get("y_offset", -250.0))
    # Registered red_candidates / plugins (import side-effect registers them)
    try:
        import cuas_sim.policies.red_candidates.wave_strike  # noqa: F401
        from cuas_sim.core.registries import POLICIES
        if name in POLICIES:
            cls = POLICIES[name]
            return cls(target, speed=rp.speed_mps, start_xy=start, **pp)
    except Exception:
        pass
    wps = rp.waypoints or [[rp.x + 5000, rp.y, rp.desired_alt_m]]
    return BaselineStrikePolicy(wps, rp.alt_mode, rp.speed_mps)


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
    policies: dict = field(default_factory=dict)
    seeker: TerminalSeeker = field(default_factory=TerminalSeeker)
    radar_ids: list = field(default_factory=list)
    launcher_ids: list = field(default_factory=list)
    shorad_turrets: list = field(default_factory=list)
    magazine: list = field(default_factory=list)
    events: list = field(default_factory=list)
    _cmd_acc: dict = field(default_factory=dict)
    _prev_pos: np.ndarray = field(default_factory=lambda: np.zeros((MAX_SLOTS, 3)))
    _track_picture: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = RngStreams(self.cfg.master_seed)
        self.state = WorldState()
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
        gust = float(self.cfg.wind_gust_sigma)
        self.wind = WindModel(tuple(self.cfg.wind_mean_mps[:2]), gust, n=MAX_SLOTS)
        rp = RadarParams(**{**asdict(RadarParams()), **(self.cfg.radar or {})})
        if "clutter_agl_m" in epi:
            rp.h_clutter_m = float(epi["clutter_agl_m"])
        if "notch_mps" in epi:
            rp.notch_mps = float(epi["notch_mps"])
        self.radar = RadarSystem(rp)
        self.tracker = CVEKFTracker()
        if "c2_latency_mu" in epi:
            self.tracker.p.c2_mu = float(epi["c2_latency_mu"])
        self.endgame = EndgameSystem()
        self.comms = CommsEWSystem()
        self.passive = PassiveSensorSystem()
        self.fc = FireControlState()
        self.seeker = TerminalSeeker(SeekerParams(range_m=self.cfg.blue.seeker_range_m))
        self.reset()

    def reset(self) -> None:
        self.rng.reseed(self.cfg.master_seed)
        self.state.reset()
        self.wind.reset()
        self.radar.reset()
        self.tracker.reset()
        self.endgame.reset()
        self.comms.reset()
        self.passive.reset()
        self.fc.reset()
        self.seeker.reset()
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
        self._spawn()
        self._prev_pos = self.state.pos.copy()
        n_steps = int(round(self.cfg.duration_s / self.cfg.dt)) + 2
        self.telemetry = TelemetryBuffer(self.cfg.record_telemetry, max_steps=n_steps)

    def _spawn(self) -> None:
        epi = dict(self.cfg.epistemic or {})
        for site in self.cfg.blue.sites:
            i = self.state.allocate_slot()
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
            vs = None
            if site.role in ("radar", "shorad", "jammer", "esm", "eo_ir"):
                vs = ViewshedGrid(self.terrain, (site.x, site.y), site.mast_height_m)
                self.viewsheds[i] = vs
            if site.role == "radar":
                self.state.role[i] = Role.RADAR_SITE
                self.radar_ids.append(i)
            elif site.role == "launcher":
                self.state.role[i] = Role.LAUNCHER_SITE
                self.state.ammo[i] = self.cfg.blue.interceptor_rails
                self.launcher_ids.append(i)
                for _ in range(self.cfg.blue.interceptor_rails):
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
                    self.state.unit_cost[j] = 25_000.0
                    self.state.mode[j] = Mode.STOWED
                    self.state.base_rcs_m2[j] = 0.02
                    self.magazine.append({"slot": j, "launcher_id": i, "alive": True, "mode": Mode.STOWED})
            elif site.role == "defended_asset":
                self.state.role[i] = Role.DEFENDED_ASSET
                self.state.bounding_radius_m[i] = max(site.bounding_radius_m, 3.0)
                self.state.vuln_class[i] = 1
            elif site.role == "shorad":
                self.state.role[i] = Role.SHORAD_SITE
                sp = ShoradParams()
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
                self.comms.jammer_ids.append(i)
                self.comms.viewsheds[i] = vs
                self.comms.jam_bearing[i] = 0.0  # beam toward west/approach by default later

        # Point jammers toward approach (west)
        for jid in self.comms.jammer_ids:
            self.comms.jam_bearing[jid] = np.pi  # -X / west

        for rp in self.cfg.red.platforms:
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
            pol = _make_policy(rp)
            pol.reset()
            self.policies[i] = pol
            if rp.role == "isr":
                self.passive.red_eoir_ids.append(i)

    def step(self) -> None:
        dt = self.cfg.dt
        st = self.state
        tick_events: list[dict] = []

        # 1. Sensors
        prev_scan_t = self.radar.next_scan_t
        dets = self.radar.step(st, self.radar_ids, self.viewsheds, self.terrain, self.rng.radar, self.rng.false_plots, tick_events)
        scan_tick = self.radar.next_scan_t != prev_scan_t
        esm, eoir = self.passive.step(st, self.terrain, self.rng.radar, tick_events)
        # Feed EO/IR as position detections into tracker
        from cuas_sim.systems.radar import Detection
        for d in eoir:
            if d.sensor_id in self.passive.eoir_ids:  # Blue only into Blue tracker
                dets.append(Detection(d.sensor_id, d.target_id, d.t, d.pos, 0.0, 0.0, 0.0, 2.0, False))

        # 2. Comms & EW (+ GNSS drift)
        self.comms.step(st, self.terrain, self.rng.gnss_drift, tick_events, dt)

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
        launches, cmd_acc = step_fire_control(
            st.t, self.cfg.blue.model_dump(), launchers, self.magazine, self._track_picture, self.fc,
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
            tick_events.append({"t": float(st.t), "type": "INTERCEPTOR_LAUNCH", "entity_id": int(s), "track_id": int(cmd.track_slot)})
            self._cmd_acc[s] = guided_accel(
                st.pos[s], st.vel[s], cmd.aim_pos, cmd.aim_vel, self.cfg.blue.N_prime, terrain=self.terrain
            )
        for lid in self.launcher_ids:
            st.cooldown_s[lid] = max(0.0, float(st.cooldown_s[lid]) - dt)

        wind_mean = np.array([self.cfg.wind_mean_mps[0], self.cfg.wind_mean_mps[1], 0.0])
        all_bursts = []
        for tur in self.shorad_turrets:
            all_bursts.extend(
                tur.step(st, self._track_picture, self.cfg.blue.model_dump(), wind_mean[:2], self.rng.endgame, tick_events, st.t, dt)
            )
        if all_bursts:
            self.endgame.queue_airbursts(all_bursts, st.t)

        # 5. Policies @ 10 Hz + terminal-envelope bookkeeping / home-on
        from cuas_sim.io.metrics import TERMINAL_ENVELOPE_M, dal_asset_indices, terminal_envelope_hit

        dal_idx = dal_asset_indices(st)
        intents: dict[int, Intent] = {}
        for eid, pol in self.policies.items():
            if not st.alive[eid]:
                continue
            obs = {"t": float(st.t)}
            # If inside terminal envelope of a DAL asset, override intent to dive on it
            if dal_idx.size and st.role[eid] == Role.STRIKE:
                dxy = np.linalg.norm(st.nav_pos[eid, :2] - st.pos[dal_idx, :2], axis=1)
                j = int(np.argmin(dxy))
                if dxy[j] <= TERMINAL_ENVELOPE_M:
                    tgt = st.pos[dal_idx[j]]
                    if not any(e.get("type") == "TERMINAL_ENVELOPE" and e.get("entity_id") == int(eid) for e in self.events):
                        tick_events.append(
                            {
                                "t": float(st.t),
                                "type": "TERMINAL_ENVELOPE",
                                "entity_id": int(eid),
                                "asset_id": int(dal_idx[j]),
                                "range_xy_m": float(dxy[j]),
                            }
                        )
                    hdg = float(np.arctan2(tgt[1] - st.nav_pos[eid, 1], tgt[0] - st.nav_pos[eid, 0]))
                    # Terminal dive to short HOB / impact altitude (accept CFIT risk as loss mechanism)
                    z_cmd = float(tgt[2] + 3.0)  # impact / short HOB
                    # Analytical EO terminal: once inside envelope, steer on truth (GNSS may be jammed)
                    st.nav_pos[eid] = st.pos[eid]
                    st.nav_vel[eid] = st.vel[eid]
                    st.gnss_jammed[eid] = False
                    intents[eid] = Intent(hdg, z_cmd, 0, max(float(st.speed[eid]), 28.0), "dive")
                    continue
            intents[eid] = pol.act(st.nav_pos[eid], st.nav_vel[eid], obs)

        # Seeker / midcourse guidance
        reds = np.flatnonzero(st.allocated & st.alive & (st.team == Team.RED))
        for m in self.magazine:
            s = m["slot"]
            if not st.alive[s] or st.mode[s] in (Mode.STOWED, Mode.DESTROYED, Mode.INACTIVE):
                continue
            trk = next((tr for tr, ix in self.fc.assigned.items() if ix == s), None)
            pred = None
            tr = None
            if trk is not None:
                tr = next((t for t in self._track_picture if t["slot"] == trk), None)
                if tr is not None:
                    pred = tr["pos"] - st.pos[s]
                    self._cmd_acc[s] = guided_accel(
                        st.pos[s], st.vel[s], tr["pos"], tr["vel"], self.cfg.blue.N_prime, terrain=self.terrain
                    )
            R_to_pred = float(np.linalg.norm(pred)) if pred is not None else 1e9
            if R_to_pred < self.cfg.blue.seeker_range_m or st.mode[s] == Mode.SEEKER:
                cands = [(int(rid), st.pos[rid].copy(), st.vel[rid].copy(), float(st.base_rcs_m2[rid])) for rid in reds]
                pred_los = pred if pred is not None else st.vel[s]
                est, eid = self.seeker.measure(st.pos[s], st.vel[s], cands, pred_los, self.rng["seeker"])
                if est is not None and eid is not None:
                    if st.mode[s] != Mode.SEEKER:
                        tick_events.append({"t": float(st.t), "type": "SEEKER_HANDOFF", "entity_id": int(s), "lock_id": int(eid)})
                    st.mode[s] = Mode.SEEKER
                    tpos = st.pos[s] + est
                    tvel = tr["vel"] if tr is not None else np.zeros(3)
                    use_loft = float(np.linalg.norm(est)) > self.cfg.blue.seeker_range_m * 0.4
                    self._cmd_acc[s] = guided_accel(
                        st.pos[s], st.vel[s], tpos, tvel, self.cfg.blue.N_prime, terrain=self.terrain, loft=use_loft
                    )

        # 6. Platforms
        self._prev_pos = st.pos.copy()
        fw_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.FIXED_WING))
        if fw_idx.size:
            wind = self.wind.step(fw_idx, dt, self.rng.wind)
            fw_intents = [intents.get(int(i), Intent()) for i in fw_idx]
            self.fw_model.step(st, fw_idx, fw_intents, self.terrain, wind, dt, tick_events)
        quad_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.QUAD))
        if quad_idx.size:
            wind = self.wind.step(quad_idx, dt, self.rng.wind)
            q_intents = [intents.get(int(i), Intent()) for i in quad_idx]
            self.quad_model.step(st, quad_idx, q_intents, self.terrain, wind, dt, tick_events)
        ix_idx = np.flatnonzero(
            st.allocated & st.alive & (st.platform_type == PlatformType.INTERCEPTOR)
            & (st.mode != Mode.STOWED) & (st.mode != Mode.DESTROYED)
        )
        if ix_idx.size:
            wind = np.zeros((ix_idx.size, 3))
            cmd = np.zeros((ix_idx.size, 3))
            for k, i in enumerate(ix_idx):
                cmd[k] = self._cmd_acc.get(int(i), np.zeros(3))
            self.ix_model.step(st, ix_idx, None, self.terrain, wind, dt, tick_events, cmd_acc=cmd)
        st_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.STATIC))
        if st_idx.size:
            self.static_model.step(st, st_idx, None, self.terrain, np.zeros((st_idx.size, 3)), dt, tick_events)

        # 7. Endgame
        self.endgame.step(st, self._prev_pos, dt, tick_events, self.rng.endgame)

        # 8. Telemetry
        st.t += dt
        st.step_idx += 1
        self.events.extend(tick_events)
        auth = list(self.tracker.authorized_tracks(st.t))
        self.telemetry.record(st, tick_events, auth)
        self._track_picture = new_picture

    def run(self) -> EpisodeResult:
        n = int(round(self.cfg.duration_s / self.cfg.dt))
        for _ in range(n):
            self.step()
        moes = episode_moes(self.state, self.events, self.cfg)
        metrics = {
            "duration_s": self.cfg.duration_s,
            "steps": self.state.step_idx,
            **moes,
            "blue_alive_static": int(
                np.sum(self.state.alive & (self.state.team == Team.BLUE) & (self.state.platform_type == PlatformType.STATIC))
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


def load_scenario(path: str | Path) -> ScenarioConfig:
    data = yaml.safe_load(Path(path).read_text())
    return ScenarioConfig.model_validate(data)


def run_episode(cfg: ScenarioConfig) -> EpisodeResult:
    eng = SimEngine(cfg)
    return eng.run()
