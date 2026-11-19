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
from cuas_sim.io.metrics import summarize_events
from cuas_sim.io.telemetry import TelemetryBuffer
from cuas_sim.platforms.fixed_wing import FixedWingModel
from cuas_sim.platforms.intent import Intent
from cuas_sim.platforms.interceptor import InterceptorModel
from cuas_sim.platforms.static_site import StaticSiteModel
from cuas_sim.policies.baselines.strike import BaselineStrikePolicy
from cuas_sim.systems.comms_ew import CommsEWSystem
from cuas_sim.systems.endgame import EndgameSystem
from cuas_sim.systems.guidance import SeekerParams, TerminalSeeker, pronav_accel
from cuas_sim.systems.radar import RadarParams, RadarSystem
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
    fc: FireControlState = field(init=False)
    telemetry: TelemetryBuffer = field(init=False)
    viewsheds: dict = field(default_factory=dict)
    fw_model: FixedWingModel = field(default_factory=FixedWingModel)
    ix_model: InterceptorModel = field(default_factory=InterceptorModel)
    static_model: StaticSiteModel = field(default_factory=StaticSiteModel)
    policies: dict = field(default_factory=dict)
    seeker: TerminalSeeker = field(default_factory=TerminalSeeker)
    radar_ids: list = field(default_factory=list)
    launcher_ids: list = field(default_factory=list)
    magazine: list = field(default_factory=list)  # interceptor slot metadata
    events: list = field(default_factory=list)
    _cmd_acc: dict = field(default_factory=dict)
    _prev_pos: np.ndarray = field(default_factory=lambda: np.zeros((MAX_SLOTS, 3)))
    _track_picture: list = field(default_factory=list)  # previous-tick buffered picture

    def __post_init__(self):
        self.rng = RngStreams(self.cfg.master_seed)
        self.state = WorldState()
        tp = MountainParams(**{**asdict(MountainParams()), **self.cfg.terrain})
        self.terrain = ParametricMountainTerrain(tp)
        self.wind = WindModel(tuple(self.cfg.wind_mean_mps), self.cfg.wind_gust_sigma, n=MAX_SLOTS)
        self.radar = RadarSystem(RadarParams())
        self.tracker = CVEKFTracker()
        self.endgame = EndgameSystem()
        self.comms = CommsEWSystem()
        self.fc = FireControlState()
        self.seeker = TerminalSeeker(SeekerParams(range_m=self.cfg.blue.seeker_range_m))
        self.reset()

    def reset(self) -> None:
        self.rng.reseed(self.cfg.master_seed)
        self.state.reset()
        self.wind.reset()
        self.radar.reset()
        self.tracker.reset()
        self.comms.reset()
        self.fc.reset()
        self.seeker.reset()
        self.events = []
        self.viewsheds = {}
        self.radar_ids = []
        self.launcher_ids = []
        self.magazine = []
        self.policies = {}
        self._cmd_acc = {}
        self._track_picture = []
        self._spawn()
        self._prev_pos = self.state.pos.copy()
        n_steps = int(round(self.cfg.duration_s / self.cfg.dt)) + 2
        self.telemetry = TelemetryBuffer(self.cfg.record_telemetry, max_steps=n_steps)

    def _spawn(self) -> None:
        # Blue sites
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
            if site.role == "radar":
                self.state.role[i] = Role.RADAR_SITE
                self.radar_ids.append(i)
                self.viewsheds[i] = ViewshedGrid(self.terrain, (site.x, site.y), site.mast_height_m)
            elif site.role == "launcher":
                self.state.role[i] = Role.LAUNCHER_SITE
                self.state.ammo[i] = self.cfg.blue.interceptor_rails
                self.launcher_ids.append(i)
                # Preallocate interceptor magazine slots next to launcher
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

        # Red platforms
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
            self.state.platform_type[i] = PlatformType.FIXED_WING
            self.state.role[i] = {"strike": Role.STRIKE, "isr": Role.ISR, "decoy": Role.DECOY}[rp.role]
            self.state.base_rcs_m2[i] = rp.base_rcs_m2
            self.state.bounding_radius_m[i] = rp.bounding_radius_m
            self.state.warhead_mass_kg[i] = rp.warhead_mass_kg
            self.state.unit_cost[i] = rp.unit_cost
            self.state.mode[i] = Mode.CRUISE
            self.state.throttle[i] = 0.6
            wps = rp.waypoints or [[rp.x + 5000, rp.y, rp.desired_alt_m]]
            self.policies[i] = BaselineStrikePolicy(wps, rp.alt_mode, rp.speed_mps)
            self.policies[i].reset()

    # ---- 8-stage step ------------------------------------------------------------------
    def step(self) -> None:
        dt = self.cfg.dt
        st = self.state
        tick_events: list[dict] = []

        # 1. Sensors
        # Radar.step advances next_scan_t when a scan fires; detect that for miss accounting
        prev_scan_t = self.radar.next_scan_t
        dets = self.radar.step(st, self.radar_ids, self.viewsheds, self.terrain, self.rng.radar, self.rng.false_plots, tick_events)
        scan_tick = self.radar.next_scan_t != prev_scan_t

        # 2. Comms & EW
        self.comms.step(st, self.terrain, self.rng.comms_ew, tick_events)

        # 3. Tracker (predict then update); publish picture for NEXT decision tick
        self.tracker.predict(dt)
        self.tracker.update(dets, st.t, self.rng.c2_latency, tick_events, scan_tick=scan_tick)
        # Build this-tick picture but decisions use previous-tick buffer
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

        # 4. C2 / fire control on BUFFERED picture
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
        # Refresh magazine live fields
        for m in self.magazine:
            s = m["slot"]
            m["alive"] = bool(st.alive[s])
            m["mode"] = int(st.mode[s])
            m["pos"] = st.pos[s].copy()
            m["vel"] = st.vel[s].copy()
        launches, cmd_acc = step_fire_control(
            st.t,
            self.cfg.blue.model_dump(),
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
            st.pos[s, 2] += 40.0  # clear local terrain / mast
            # Launch toward aim
            aim = cmd.aim_pos - st.pos[s]
            if np.linalg.norm(aim) < 1:
                aim = np.array([1.0, 0.0, 0.0])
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
                {"t": float(st.t), "type": "INTERCEPTOR_LAUNCH", "entity_id": int(s), "track_id": int(cmd.track_slot)}
            )
            # Seed guidance accel
            self._cmd_acc[s] = pronav_accel(st.pos[s], st.vel[s], cmd.aim_pos, cmd.aim_vel, self.cfg.blue.N_prime)

        # Decay launcher cooldowns
        for lid in self.launcher_ids:
            st.cooldown_s[lid] = max(0.0, float(st.cooldown_s[lid]) - dt)

        # 5. Local policies @ 10 Hz (every 5th tick)
        intents: dict[int, Intent] = {}
        if st.step_idx % 5 == 0:
            for eid, pol in self.policies.items():
                if st.alive[eid]:
                    intents[eid] = pol.act(st.nav_pos[eid], st.nav_vel[eid])
        else:
            for eid, pol in self.policies.items():
                if st.alive[eid]:
                    # Hold last: recompute cheaply
                    intents[eid] = pol.act(st.nav_pos[eid], st.nav_vel[eid])

        # Seeker handoff for interceptors inside seeker range
        reds = np.flatnonzero(st.allocated & st.alive & (st.team == Team.RED))
        for m in self.magazine:
            s = m["slot"]
            if not st.alive[s] or st.mode[s] in (Mode.STOWED, Mode.DESTROYED, Mode.INACTIVE):
                continue
            # Midcourse aim from assigned track
            trk = next((tr for tr, ix in self.fc.assigned.items() if ix == s), None)
            pred = None
            if trk is not None:
                tr = next((t for t in self._track_picture if t["slot"] == trk), None)
                if tr is not None:
                    pred = tr["pos"] - st.pos[s]
                    self._cmd_acc[s] = pronav_accel(
                        st.pos[s], st.vel[s], tr["pos"], tr["vel"], self.cfg.blue.N_prime
                    )
            # Terminal seeker
            R_to_pred = float(np.linalg.norm(pred)) if pred is not None else 1e9
            if R_to_pred < self.cfg.blue.seeker_range_m or st.mode[s] == Mode.SEEKER:
                cands = []
                for rid in reds:
                    cands.append((int(rid), st.pos[rid].copy(), st.vel[rid].copy(), float(st.base_rcs_m2[rid])))
                pred_los = pred if pred is not None else st.vel[s]
                est, eid = self.seeker.measure(st.pos[s], st.vel[s], cands, pred_los, self.rng["seeker"])
                if est is not None and eid is not None:
                    if st.mode[s] != Mode.SEEKER:
                        tick_events.append({"t": float(st.t), "type": "SEEKER_HANDOFF", "entity_id": int(s), "lock_id": int(eid)})
                    st.mode[s] = Mode.SEEKER
                    tpos = st.pos[s] + est
                    # Use relative geometry for ProNav; approximate target vel from track if available
                    tvel = tr["vel"] if trk is not None and (tr := next((t for t in self._track_picture if t["slot"] == trk), None)) else np.zeros(3)
                    self._cmd_acc[s] = pronav_accel(st.pos[s], st.vel[s], tpos, tvel, self.cfg.blue.N_prime)

        # 6. Platforms
        self._prev_pos = st.pos.copy()
        # Fixed wing
        fw_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.FIXED_WING))
        if fw_idx.size:
            wind = self.wind.step(fw_idx, dt, self.rng.wind)
            fw_intents = [intents.get(int(i), Intent()) for i in fw_idx]
            self.fw_model.step(st, fw_idx, fw_intents, self.terrain, wind, dt, tick_events)
        # Interceptors in flight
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
        # Statics
        st_idx = np.flatnonzero(st.allocated & st.alive & (st.platform_type == PlatformType.STATIC))
        if st_idx.size:
            self.static_model.step(st, st_idx, None, self.terrain, np.zeros((st_idx.size, 3)), dt, tick_events)

        # 7. Endgame CPA
        self.endgame.step(st, self._prev_pos, dt, tick_events, self.rng.endgame)

        # 8. Telemetry
        st.t += dt
        st.step_idx += 1
        self.events.extend(tick_events)
        auth = list(self.tracker.authorized_tracks(st.t))
        self.telemetry.record(st, tick_events, auth)

        # Publish new picture for next tick (1-tick latency)
        self._track_picture = new_picture

    def run(self) -> EpisodeResult:
        n = int(round(self.cfg.duration_s / self.cfg.dt))
        for _ in range(n):
            self.step()
        metrics = {
            "duration_s": self.cfg.duration_s,
            "steps": self.state.step_idx,
            "events": summarize_events(self.events),
            "red_alive": int(np.sum(self.state.alive & (self.state.team == Team.RED))),
            "blue_alive_static": int(
                np.sum(self.state.alive & (self.state.team == Team.BLUE) & (self.state.platform_type == PlatformType.STATIC))
            ),
            "interceptors_expended": int(
                np.sum(
                    (self.state.platform_type == PlatformType.INTERCEPTOR)
                    & (self.state.mode != Mode.STOWED)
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


def load_scenario(path: str | Path) -> ScenarioConfig:
    data = yaml.safe_load(Path(path).read_text())
    return ScenarioConfig.model_validate(data)


def run_episode(cfg: ScenarioConfig) -> EpisodeResult:
    eng = SimEngine(cfg)
    return eng.run()
