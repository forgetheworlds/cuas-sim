"""Canonical 8-stage 50 Hz lockstep simulation Engine (SPEC §2.2)."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

import cuas_sim.platforms  # noqa: F401  # ensure all @register_platform models are loaded
import cuas_sim.policies  # noqa: F401  # ensure all @register_policy baselines are loaded
from cuas_sim.command.blue_fire_control import BlueCommandState, decide_fire_control
from cuas_sim.command.observation import IntelTarget, build_effector_view, build_ownship_obs
from cuas_sim.command.picture import (
    EffectorView,
    EsmBearing,
    IntentBuffers,
    LaunchOrder,
    TacticalPicture,
)
from cuas_sim.command.schemas import NegationOrder, NegationOrderType, WcsMode
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.events import EventLog, EventType
from cuas_sim.core.registries import get_platform, get_policy
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.core.state import (
    MAX_SLOTS,
    ManeuverMode,
    PlatformType,
    Role,
    Team,
    WorldState,
)
from cuas_sim.io.telemetry import TelemetryStage
from cuas_sim.platforms.interceptor import InterceptorParams
from cuas_sim.terrain.viewshed import los_dda
from cuas_sim.terrain.wind import WindField

STAGES: tuple[str, ...] = (
    "sensors",
    "comms_ew",
    "tracker",
    "command",
    "policies",
    "platforms",
    "endgame",
    "telemetry",
)


class Stage(Protocol):
    """Protocol implemented by each of the 8 canonical simulation stages."""

    name: str

    def reset(self, ctx: EpisodeContext) -> None: ...

    def step(self, ctx: EpisodeContext) -> None: ...


@dataclass
class PlotBuffer:
    """Transient same-tick measurement buffer written by sensors, consumed by tracker."""

    radar_plots: list[Any] = field(default_factory=list)
    esm_bearings: list[EsmBearing] = field(default_factory=list)
    eoir_plots: list[Any] = field(default_factory=list)

    def clear(self) -> None:
        self.radar_plots.clear()
        self.esm_bearings.clear()
        self.eoir_plots.clear()


def _slot_roles(compiled: CompiledScenario, slots: tuple[int, ...]) -> list[int]:
    by_slot = {e.slot: e for e in compiled.entities}
    return [int(getattr(by_slot[s], "role", 0) or 0) for s in slots if s in by_slot]


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if ``fn`` accepts ``kwarg`` or arbitrary ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.name == kwarg or param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


@dataclass
class EpisodeContext:
    """Mutable per-episode workspace owned by Engine and passed through STAGES."""

    state: WorldState
    rng: RngStreams
    compiled: CompiledScenario
    intent: IntentBuffers
    plots: PlotBuffer
    picture_visible: TacticalPicture
    picture_pending: TacticalPicture | None
    launch_orders: list[LaunchOrder]
    events: EventLog
    tick: int
    t: float
    done: bool = False
    telemetry_buffer: Any = None
    interceptor_accel_cmd: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((MAX_SLOTS, 3), dtype=np.float64)
    )
    interceptor_target_track: NDArray[np.int32] = field(
        default_factory=lambda: np.full(MAX_SLOTS, -1, dtype=np.int32)
    )
    interceptor_seeker_locked: NDArray[np.bool_] = field(
        default_factory=lambda: np.zeros(MAX_SLOTS, dtype=np.bool_)
    )
    red_intel: list[IntelTarget] = field(default_factory=list)
    red_swarm_order: Any = None
    wind_field: Any = None
    blue_command_state: BlueCommandState = field(default_factory=BlueCommandState)
    pending_negation_orders: list[NegationOrder] = field(default_factory=list)
    red_mission_aborted: bool = False


@dataclass
class EpisodeResult:
    """Summary returned at the end of Engine.run_episode()."""

    master_seed: int
    scenario_hash: str
    ticks: int
    t_end: float
    events: list[dict[str, Any]]
    metrics: dict[str, Any]
    telemetry: Any = None


class SensorsStage:
    """Stage 1: Composite Radar + Passive ESM/EO-IR sensor evaluation."""

    name: str = "sensors"

    def __init__(self, compiled: CompiledScenario) -> None:
        from cuas_sim.systems.radar import RadarSystem

        self._radar = RadarSystem(compiled)
        self._has_passive = any(
            (s.esm is not None and s.esm.enabled)
            or (s.eoir is not None and s.eoir.enabled)
            for s in compiled.scenario.blue.sites
        ) or any(g.role == "ISR" for g in compiled.scenario.red.groups)
        self._passive: Any = None
        if self._has_passive:
            from cuas_sim.systems.passive_sensors import PassiveSensorsSystem

            self._passive = PassiveSensorsSystem(compiled)

    def reset(self, ctx: EpisodeContext) -> None:
        self._radar.reset(ctx)
        if self._passive is not None:
            self._passive.reset(ctx)

    def step(self, ctx: EpisodeContext) -> None:
        emcon_slots = ctx.blue_command_state.radar_emcon_slots
        masked: list[int] = []
        if emcon_slots:
            state = ctx.state
            for rslot in emcon_slots:
                if state.active[rslot]:
                    state.active[rslot] = False
                    masked.append(rslot)
        try:
            self._radar.step(ctx)
        finally:
            if masked:
                state = ctx.state
                for rslot in masked:
                    state.active[rslot] = True
        if self._passive is not None:
            self._passive.step(ctx)


class CommandStage:
    """Stage 4: Delayed CommandByNegation + Automated Blue layered fire control."""

    name: str = "command"

    def __init__(
        self,
        compiled: CompiledScenario,
        shorad: Any = None,
        comms_ew: Any = None,
        platforms: Any = None,
        negation_advisor: Any = None,
    ) -> None:
        sim = compiled.scenario.sim
        self._interval = max(1, round(1.0 / (float(sim.policy_hz) * float(sim.dt))))
        self._dal_sites = tuple(
            (sx, sy, w) for _, _, sx, sy, w in compiled.dal_sites
        )
        self._shorad = shorad
        self._comms_ew = comms_ew
        self._platforms = platforms
        self._negation_advisor = negation_advisor
        self._launcher_slot_set = frozenset(compiled.launcher_slots)
        self._shorad_slot_set = frozenset(compiled.shorad_slots)
        self._radar_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.team == Team.BLUE and ent.role == Role.RADAR_SITE
        )
        self._bunker_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.team == Team.BLUE and ent.role == Role.COMMAND_BUNKER
        )
        self._base_jammer_az: dict[int, float] = {}
        self._clone_jammer_configs()
        self._last_track_pos = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
        self._last_track_vel = np.zeros((MAX_SLOTS, 3), dtype=np.float64)

    def _clone_jammer_configs(self) -> None:
        if self._comms_ew is None or not hasattr(self._comms_ew, "_jammers"):
            return
        jammers = list(self._comms_ew._jammers)
        cloned = [replace(j, cfg=j.cfg.model_copy()) for j in jammers]
        self._comms_ew._jammers = cloned
        self._base_jammer_az = {int(j.slot): float(j.cfg.azimuth_rad) for j in cloned}

    def reset(self, ctx: EpisodeContext) -> None:
        ctx.interceptor_target_track.fill(-1)
        ctx.interceptor_seeker_locked.fill(False)
        ctx.blue_command_state.reset()
        ctx.red_mission_aborted = False
        self._last_track_pos.fill(0.0)
        self._last_track_vel.fill(0.0)
        if self._comms_ew is not None and hasattr(self._comms_ew, "_jammers"):
            for j in self._comms_ew._jammers:
                if int(j.slot) in self._base_jammer_az:
                    j.cfg.azimuth_rad = self._base_jammer_az[int(j.slot)]
        if self._negation_advisor is not None and hasattr(self._negation_advisor, "reset"):
            self._negation_advisor.reset(ctx.compiled.scenario.blue)
        if self._shorad is not None:
            self._shorad.reset(ctx)

    def _check_negation_comms(
        self,
        ctx: EpisodeContext,
        order: NegationOrder,
    ) -> tuple[bool, bool]:
        """Return ``(can_deliver, permanently_dead)`` for a due NegationOrder."""
        state = ctx.state
        compiled = ctx.compiled
        team_target = str(order.params.get("team", "BLUE")).upper()

        if team_target == "RED":
            red_slots = compiled.slot_by_team.get(int(Team.RED), ())
            alive_red = [s for s in red_slots if state.alive[s] and state.active[s]]
            if not alive_red:
                return False, True
            if not any(bool(state.comms_linked[s]) for s in alive_red):
                return False, False
            return True, False

        if self._bunker_slots:
            if not any(bool(state.alive[b]) for b in self._bunker_slots):
                return False, True
            c2_ok = any(
                bool(state.alive[b] and state.comms_linked[b]) for b in self._bunker_slots
            )
        else:
            blue_alive = [s for s in compiled.blue_site_slots if state.alive[s]]
            if not blue_alive:
                return False, True
            c2_ok = any(bool(state.comms_linked[s]) for s in blue_alive)

        if order.target_site is not None:
            tslot = compiled.site_slots.get(order.target_site)
            if tslot is not None:
                if not bool(state.alive[tslot]):
                    return False, True
                target_ok = bool(state.comms_linked[tslot])
                return (c2_ok and target_ok), False
            return c2_ok, False

        if not c2_ok:
            return False, False
        non_hub_alive = [
            s
            for s in compiled.blue_site_slots
            if s not in self._bunker_slots and state.alive[s]
        ]
        if non_hub_alive:
            return any(bool(state.comms_linked[s]) for s in non_hub_alive), False
        blue_linked = any(
            bool(state.alive[s] and state.comms_linked[s]) for s in compiled.blue_site_slots
        )
        return blue_linked, False

    def _apply_negation_order(self, ctx: EpisodeContext, order: NegationOrder) -> None:
        state = ctx.state
        compiled = ctx.compiled
        cmd_state = ctx.blue_command_state
        params = order.params
        otype = order.order_type
        target_slot: int | None = (
            compiled.site_slots.get(order.target_site)
            if order.target_site is not None
            else (self._bunker_slots[0] if self._bunker_slots else None)
        )

        if otype == NegationOrderType.ENGAGE_HOLD:
            hold = bool(params.get("hold", True))
            dur = params.get("duration_s")
            until = (
                float(ctx.t) + float(dur)
                if (hold and dur is not None)
                else (float("inf") if hold else -1.0)
            )
            if order.target_site is not None and order.target_site in compiled.site_slots:
                tslot = compiled.site_slots[order.target_site]
                if hold:
                    cmd_state.site_engage_hold_until_t[tslot] = until
                    if self._shorad is not None and tslot in self._shorad_slot_set:
                        self._shorad._target_track[tslot] = -1
                else:
                    cmd_state.site_engage_hold_until_t.pop(tslot, None)
            else:
                cmd_state.engage_hold_until_t = until if hold else None
                if hold and self._shorad is not None:
                    for s in self._shorad_slot_set:
                        self._shorad._target_track[s] = -1

        elif otype == NegationOrderType.SET_WCS:
            clear_hold = bool(params.get("clear_hold", True))
            if order.target_site is not None and order.target_site in compiled.site_slots:
                tslot = compiled.site_slots[order.target_site]
                raw_wcs = (
                    params.get("wcs")
                    or params.get("wcs_shorad")
                    or params.get("wcs_interceptor")
                )
                if raw_wcs is not None:
                    wmode = WcsMode(str(raw_wcs))
                    cmd_state.site_wcs_override[tslot] = wmode
                    if (
                        wmode == WcsMode.WEAPONS_HOLD
                        and self._shorad is not None
                        and tslot in self._shorad_slot_set
                    ):
                        self._shorad._target_track[tslot] = -1
                    elif clear_hold and wmode != WcsMode.WEAPONS_HOLD:
                        cmd_state.site_engage_hold_until_t.pop(tslot, None)
            else:
                wcs_all = params.get("wcs")
                layer = str(params.get("layer", "all")).lower()
                if "wcs_interceptor" in params:
                    cmd_state.wcs_interceptor_override = WcsMode(str(params["wcs_interceptor"]))
                elif wcs_all is not None and layer in ("all", "interceptor"):
                    cmd_state.wcs_interceptor_override = WcsMode(str(wcs_all))
                if "wcs_shorad" in params:
                    cmd_state.wcs_shorad_override = WcsMode(str(params["wcs_shorad"]))
                elif wcs_all is not None and layer in ("all", "shorad"):
                    cmd_state.wcs_shorad_override = WcsMode(str(wcs_all))
                if (
                    cmd_state.wcs_shorad_override == WcsMode.WEAPONS_HOLD
                    and self._shorad is not None
                ):
                    for s in self._shorad_slot_set:
                        self._shorad._target_track[s] = -1
                if clear_hold and (
                    cmd_state.wcs_interceptor_override not in (None, WcsMode.WEAPONS_HOLD)
                    or cmd_state.wcs_shorad_override not in (None, WcsMode.WEAPONS_HOLD)
                ):
                    cmd_state.engage_hold_until_t = None
            if "salvo_cap" in params:
                cmd_state.salvo_cap_override = int(params["salvo_cap"])
            if "decoy_rcs_threshold_m2" in params:
                cmd_state.decoy_rcs_threshold_override = float(params["decoy_rcs_threshold_m2"])

        elif otype == NegationOrderType.SHIFT_EW_SECTOR:
            if self._comms_ew is not None and hasattr(self._comms_ew, "_jammers"):
                t_site_slot = (
                    compiled.site_slots.get(order.target_site)
                    if order.target_site is not None
                    else None
                )
                for j in self._comms_ew._jammers:
                    if int(j.team) != int(Team.BLUE):
                        continue
                    if t_site_slot is not None and int(j.slot) != int(t_site_slot):
                        continue
                    cur_az = float(j.cfg.azimuth_rad)
                    if "azimuth_rad" in params:
                        new_az = float(wrap_pi(float(params["azimuth_rad"])))
                    elif "azimuth_deg" in params:
                        new_az = float(wrap_pi(math.radians(float(params["azimuth_deg"]))))
                    elif "delta_rad" in params:
                        new_az = float(wrap_pi(cur_az + float(params["delta_rad"])))
                    elif "delta_deg" in params:
                        new_az = float(wrap_pi(cur_az + math.radians(float(params["delta_deg"]))))
                    elif "target_xy_m" in params:
                        tx, ty = params["target_xy_m"]
                        jx, jy = float(state.pos[j.slot, 0]), float(state.pos[j.slot, 1])
                        new_az = math.atan2(float(ty) - jy, float(tx) - jx)
                    else:
                        new_az = cur_az
                    j.cfg.azimuth_rad = new_az
                    cmd_state.jammer_azimuth_overrides[int(j.slot)] = new_az
                    if target_slot is None:
                        target_slot = int(j.slot)

        elif otype == NegationOrderType.TOGGLE_RADAR_EMCON:
            if order.target_site is not None and order.target_site in compiled.site_slots:
                cand_slots = [compiled.site_slots[order.target_site]]
            else:
                cand_slots = list(self._radar_slots)
            for rslot in cand_slots:
                if "emcon" in params:
                    new_emcon = bool(params["emcon"])
                elif "enabled" in params:
                    new_emcon = not bool(params["enabled"])
                else:
                    new_emcon = rslot not in cmd_state.radar_emcon_slots
                if new_emcon:
                    cmd_state.radar_emcon_slots.add(rslot)
                    ent = compiled.entities[rslot]
                    has_jammer = bool(
                        ent.site_config is not None
                        and ent.site_config.jammer is not None
                        and ent.site_config.jammer.enabled
                    )
                    state.emitting_rf[rslot] = has_jammer
                else:
                    cmd_state.radar_emcon_slots.discard(rslot)
                    state.emitting_rf[rslot] = True
                if target_slot is None:
                    target_slot = rslot

        elif otype == NegationOrderType.RELEASE_RESERVE_WAVE:
            cmd_state.reserve_wave_released = True
            if "salvo_cap" in params:
                cmd_state.salvo_cap_override = int(params["salvo_cap"])
            if bool(params.get("clear_hold", True)):
                cmd_state.engage_hold_until_t = None
            if (
                str(params.get("team", "")).upper() == "RED" or "group" in params
            ) and self._platforms is not None and hasattr(self._platforms, "release_pending_red"):
                grp_name = str(params["group"]) if "group" in params else None
                self._platforms.release_pending_red(ctx, group_name=grp_name)
            else:
                for ent in compiled.entities:
                    if (
                        ent.team == Team.BLUE
                        and ent.platform_type != PlatformType.AIR_INTERCEPTOR
                        and state.alive[ent.slot]
                        and not state.active[ent.slot]
                        and (order.target_site is None or ent.name == order.target_site)
                    ):
                        state.active[ent.slot] = True
                        state.prev_pos[ent.slot] = state.pos[ent.slot]

        elif otype == NegationOrderType.ABORT_MISSION:
            if str(params.get("team", "BLUE")).upper() == "RED":
                ctx.red_mission_aborted = True
            elif order.target_site is not None and order.target_site in compiled.site_slots:
                tslot = compiled.site_slots[order.target_site]
                cmd_state.site_wcs_override[tslot] = WcsMode.WEAPONS_HOLD
                cmd_state.site_engage_hold_until_t[tslot] = float("inf")
                if self._shorad is not None and tslot in self._shorad_slot_set:
                    self._shorad._target_track[tslot] = -1
            else:
                cmd_state.abort_mission = True
                cmd_state.wcs_interceptor_override = WcsMode.WEAPONS_HOLD
                cmd_state.wcs_shorad_override = WcsMode.WEAPONS_HOLD
                if self._shorad is not None:
                    for s in self._shorad_slot_set:
                        self._shorad._target_track[s] = -1

        cmd_state.executed_orders.append(
            {
                "t": float(ctx.t),
                "tick": int(ctx.tick),
                "order_type": otype.value,
                "target_site": order.target_site,
                "issue_t": float(order.issue_t),
                "cognitive_delay_s": float(order.cognitive_delay_s),
                "params": dict(params),
            }
        )
        ctx.events.emit(
            EventType.COMMAND_NEGATION,
            t=ctx.t,
            tick=ctx.tick,
            slot=target_slot,
            order_type=otype.value,
            target_site=order.target_site,
            issue_t=float(order.issue_t),
            cognitive_delay_s=float(order.cognitive_delay_s),
            params=dict(params),
        )

    def _process_negation_orders(self, ctx: EpisodeContext) -> None:
        if not ctx.pending_negation_orders:
            return
        remaining: list[NegationOrder] = []
        t_now = float(ctx.t)
        for order in ctx.pending_negation_orders:
            due_t = float(order.issue_t) + float(order.cognitive_delay_s)
            if t_now + 1e-12 < due_t:
                remaining.append(order)
                continue
            can_deliver, permanently_dead = self._check_negation_comms(ctx, order)
            if permanently_dead:
                continue
            if not can_deliver:
                remaining.append(order)
                continue
            self._apply_negation_order(ctx, order)
        ctx.pending_negation_orders = remaining

    def step(self, ctx: EpisodeContext) -> None:
        if self._negation_advisor is not None and ctx.tick % self._interval == 0:
            advised = self._negation_advisor.step(
                ctx.picture_visible,
                ctx.compiled.scenario.blue,
                ctx.blue_command_state,
                ctx.t,
            )
            if advised:
                ctx.pending_negation_orders.extend(advised)

        self._process_negation_orders(ctx)

        if ctx.tick % self._interval != 0:
            return

        compiled = ctx.compiled
        if not compiled.launcher_slots and not compiled.shorad_slots:
            return

        pic = ctx.picture_visible
        if pic.track_id.shape[0] == 0:
            return

        state = ctx.state
        effectors: list[EffectorView] = []

        if compiled.launcher_slots:
            active_ints = np.flatnonzero(
                state.active_mask
                & (state.team == int(Team.BLUE))
                & (state.platform_type == int(PlatformType.AIR_INTERCEPTOR))
            )

            # Count active in-flight interceptors per launcher (midcourse channels & per-track)
            in_flight_by_launcher: dict[int, dict[int, int]] = {}
            in_flight_total_by_launcher: dict[int, int] = {}
            for islot_np in active_ints:
                islot = int(islot_np)
                lslot = int(state.owner_slot[islot])
                tid = int(ctx.interceptor_target_track[islot])
                if not ctx.interceptor_seeker_locked[islot]:
                    in_flight_total_by_launcher[lslot] = (
                        in_flight_total_by_launcher.get(lslot, 0) + 1
                    )
                if tid >= 0:
                    per_track = in_flight_by_launcher.setdefault(lslot, {})
                    per_track[tid] = per_track.get(tid, 0) + 1

            for lslot in compiled.launcher_slots:
                if not (state.alive[lslot] and state.active[lslot]):
                    continue
                lcfg = compiled.launcher_configs[lslot]
                in_flight_count = in_flight_total_by_launcher.get(lslot, 0)
                avail_ammo = 0 if in_flight_count >= lcfg.rails else int(state.ammo[lslot])
                effectors.append(
                    build_effector_view(
                        slot=lslot,
                        kind="LAUNCHER",
                        pos=state.pos[lslot],
                        ammo=avail_ammo,
                        cooldown_s=float(state.cooldown_s[lslot]),
                        r_min_m=float(lcfg.r_min_m),
                        r_max_m=float(lcfg.r_max_m),
                        alt_min_m=float(lcfg.alt_min_m),
                        alt_max_m=float(lcfg.alt_max_m),
                        in_flight_by_track=in_flight_by_launcher.get(lslot, {}),
                    )
                )

        if self._shorad is not None and compiled.shorad_slots:
            effectors.extend(self._shorad.build_effector_views(ctx))

        if not effectors:
            return

        orders = decide_fire_control(
            picture=pic,
            effectors=effectors,
            defense_order=compiled.scenario.blue,
            t=ctx.t,
            terrain=compiled.terrain,
            viewsheds=compiled.viewsheds,
            dal_sites=self._dal_sites,
            command_state=ctx.blue_command_state,
        )
        if not orders:
            return

        shorad_orders: list[LaunchOrder] = []
        launcher_orders: list[LaunchOrder] = []
        for order in orders:
            if order.effector_slot in self._shorad_slot_set:
                shorad_orders.append(order)
            elif order.effector_slot in self._launcher_slot_set:
                launcher_orders.append(order)

        if shorad_orders and self._shorad is not None:
            self._shorad.handle_orders(ctx, shorad_orders)
            ctx.launch_orders.extend(shorad_orders)

        if not launcher_orders:
            return

        pos_ext, vel_ext = pic.extrapolate(ctx.t)
        track_idx_map = {int(tid): i for i, tid in enumerate(pic.track_id)}

        for order in launcher_orders:
            lslot = order.effector_slot
            mag_slots = compiled.launcher_magazines.get(lslot, ())
            mslot = -1
            for cand in mag_slots:
                if state.alive[cand] and not state.active[cand]:
                    mslot = cand
                    break
            if mslot < 0 or state.ammo[lslot] <= 0:
                continue

            lcfg = compiled.launcher_configs[lslot]
            ti = track_idx_map.get(order.track_id)
            lpos = state.pos[lslot].copy()
            mast = 4.0
            ent = compiled.entities[lslot]
            if ent.site_config is not None:
                mast = max(2.0, float(ent.site_config.mast_height_m))
            launch_pos = np.array([lpos[0], lpos[1], lpos[2] + mast], dtype=np.float64)

            if ti is not None:
                t_pos = pos_ext[ti]
                t_vel = vel_ext[ti]
                dx = float(t_pos[0] - launch_pos[0])
                dy = float(t_pos[1] - launch_pos[1])
                dz = float(t_pos[2] - launch_pos[2])
                az = math.atan2(dy, dx)
                horiz = max(math.hypot(dx, dy), 1.0)
                el = max(math.radians(20.0), min(math.radians(65.0), math.atan2(dz, horiz)))
                self._last_track_pos[mslot] = t_pos
                self._last_track_vel[mslot] = t_vel
            else:
                az = 0.0
                el = math.radians(30.0)

            v0 = 20.0
            ce = math.cos(el)
            vel0 = np.array(
                [v0 * ce * math.cos(az), v0 * ce * math.sin(az), v0 * math.sin(el)],
                dtype=np.float64,
            )

            state.active[mslot] = True
            state.alive[mslot] = True
            state.hp[mslot] = np.float32(1.0)
            state.energy[mslot] = np.float32(1.0)
            state.burn_time_s[mslot] = np.float32(0.0)
            state.terrain_contact[mslot] = False
            state.pos[mslot] = launch_pos
            state.prev_pos[mslot] = launch_pos
            state.nav_pos[mslot] = launch_pos
            state.vel[mslot] = vel0
            state.nav_vel[mslot] = vel0
            state.rpy[mslot] = np.array([0.0, el, az], dtype=np.float64)
            state.speed[mslot] = v0

            state.ammo[lslot] = max(0, int(state.ammo[lslot]) - 1)
            state.cooldown_s[lslot] = np.float32(lcfg.cooldown_s)
            ctx.interceptor_target_track[mslot] = int(order.track_id)
            ctx.interceptor_seeker_locked[mslot] = False
            ctx.launch_orders.append(order)
            ctx.events.emit(
                EventType.INTERCEPTOR_LAUNCH,
                t=ctx.t,
                tick=ctx.tick,
                slot=mslot,
                other=lslot,
                track_id=int(order.track_id),
            )


class PoliciesStage:
    """Stage 5: 10 Hz Red/Blue local policy evaluation + 50 Hz interceptor guidance."""

    name: str = "policies"

    def __init__(self, compiled: CompiledScenario) -> None:
        sim = compiled.scenario.sim
        self._dt = float(sim.dt)
        self._policy_interval = max(1, round(1.0 / (float(sim.policy_hz) * self._dt)))
        self._red_policies: list[tuple[tuple[int, ...], Any]] = []
        for grp in compiled.red_policy_groups:
            pol_cls = get_policy(grp.policy_name)
            pol = pol_cls(
                waypoints_xy_m=grp.waypoints_xy_m,
                alt_mode=int(grp.alt_mode),
                alt_m=float(grp.alt_m),
                speed_mps=float(grp.speed_mps),
                policy_params=grp.policy_params,
            )
            self._red_policies.append((grp.slots, pol))
        _prio = {int(Role.ISR): 0, int(Role.RELAY): 0}

        def _grp_prio(item: tuple[tuple[int, ...], Any]) -> int:
            return 0 if any(int(r) in _prio for r in _slot_roles(compiled, item[0])) else 1

        self._red_policies.sort(key=_grp_prio)  # stable: commanders first
        self._pol_swarm = [_accepts_kwarg(p.step, "swarm_order") for _, p in self._red_policies]
        self._order_emit_t: dict[int, float] = {}

        icfg = compiled.scenario.blue.interceptor
        self._pn_gain = float(icfg.pn_nav_gain)
        self._seeker_range_m = float(icfg.seeker_range_m)
        self._seeker_fov_deg = float(icfg.seeker_fov_deg)
        from cuas_sim.systems.guidance import TerminalSeeker, pn_accel

        self._seeker_cls = TerminalSeeker
        self._pn_accel = pn_accel
        self._seekers: dict[int, Any] = {}
        self._seeker_handed_off = np.zeros(MAX_SLOTS, dtype=np.bool_)
        self._last_mc_pos = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
        self._last_mc_vel = np.zeros((MAX_SLOTS, 3), dtype=np.float64)
        self._cached_vis: dict[int, tuple[tuple[int, ...], NDArray[np.bool_]]] = {}
        self._int_slots_tuple: tuple[int, ...] = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.AIR_INTERCEPTOR
        )
        self._red_slots_tuple: tuple[int, ...] = tuple(
            compiled.slot_by_team.get(int(Team.RED), ())
        )

    def reset(self, ctx: EpisodeContext) -> None:
        ctx.red_swarm_order = None
        self._order_emit_t.clear()
        for _, pol in self._red_policies:
            pol.reset()
        ctx.red_intel = [
            IntelTarget(
                name=str(d["name"]),
                pos_enu=np.asarray(d["pos_enu"], dtype=np.float64),
                dal_weight=float(d["dal_weight"]),
            )
            for d in ctx.compiled.generate_red_intel(ctx.rng)
        ]
        ctx.interceptor_accel_cmd.fill(0.0)
        self._seeker_handed_off.fill(False)
        self._last_mc_pos.fill(0.0)
        self._last_mc_vel.fill(0.0)
        self._cached_vis.clear()
        for seeker in self._seekers.values():
            seeker.reset()

    def _get_seeker(self, slot: int) -> Any:
        seeker = self._seekers.get(slot)
        if seeker is None:
            seeker = self._seeker_cls(
                r_seeker_m=self._seeker_range_m,
                fov_deg=self._seeker_fov_deg,
                alpha=0.18,
                beta=0.015,
            )
            self._seekers[slot] = seeker
        return seeker

    def step(self, ctx: EpisodeContext) -> None:
        state = ctx.state

        # 1. 10 Hz Red local policies (strictly nav_state via observation.py)
        if ctx.tick % self._policy_interval == 0:
            if ctx.red_mission_aborted:
                for rslot in self._red_slots_tuple:
                    if state.alive[rslot] and state.active[rslot]:
                        ctx.intent.maneuver_mode[rslot] = int(ManeuverMode.HOLD)
                        ctx.intent.speed_mps[rslot] = 0.0
            else:
                for (slots, pol), wants_order in zip(
                    self._red_policies, self._pol_swarm, strict=True
                ):
                    act = [s for s in slots if state.alive[s] and state.active[s]]
                    if not act:
                        continue
                    obs = build_ownship_obs(
                        terrain=ctx.compiled.terrain,
                        role=state.role,
                        slots=act,
                        nav_pos=state.nav_pos,
                        nav_vel=state.nav_vel,
                        energy=state.energy,
                        rwr_state=state.rwr_state,
                        rwr_bearing_rad=state.rwr_bearing_rad,
                        comms_linked=state.comms_linked,
                        t=ctx.t,
                    )
                    kw: dict[str, Any] = {"intel_targets": ctx.red_intel, "picture": None}
                    if wants_order:
                        kw["swarm_order"] = ctx.red_swarm_order
                    res = pol.step(obs, ctx.intent, **kw)
                    iss = getattr(res, "issuer_slot", None)
                    if iss is not None and 0 <= int(iss) < MAX_SLOTS:
                        iss = int(iss)
                        if bool(state.comms_linked[iss]) and bool(state.alive[iss]):
                            ctx.red_swarm_order = res
                            last = self._order_emit_t.get(iss)
                            if last is None or ctx.t - last >= 1.0:
                                self._order_emit_t[iss] = ctx.t
                                ctx.events.emit(
                                    EventType.COMMAND_NEGATION,
                                    t=ctx.t,
                                    tick=ctx.tick,
                                    slot=iss,
                                    verbose=False,
                                    order_type="SWARM_ORDER",
                                    target_xy=[float(res.target_xy[0]), float(res.target_xy[1])],
                                    flank_offset_m=float(res.flank_offset_m),
                                    posture=int(res.posture),
                                )
                order = ctx.red_swarm_order
                if order is not None:
                    iss = int(order.issuer_slot)
                    if (
                        not (state.alive[iss] and state.comms_linked[iss])
                        and ctx.t - float(order.t_issued) > 3.0
                    ):
                        ctx.red_swarm_order = None

        # 2. 50 Hz Interceptor ProNav midcourse + TerminalSeeker guidance
        if not self._int_slots_tuple:
            return
        alive_arr = state.alive
        active_arr = state.active
        active_ints = [s for s in self._int_slots_tuple if alive_arr[s] and active_arr[s]]
        if not active_ints:
            return

        pic = ctx.picture_visible
        track_idx_map: dict[int, int] = {}
        pos_ext = np.zeros((0, 3), dtype=np.float64)
        vel_ext = np.zeros((0, 3), dtype=np.float64)
        if pic.track_id.shape[0] > 0:
            pos_ext, vel_ext = pic.extrapolate(ctx.t)
            track_idx_map = {int(tid): i for i, tid in enumerate(pic.track_id)}

        red_list = [s for s in self._red_slots_tuple if alive_arr[s] and active_arr[s]]
        red_key = tuple(red_list)
        has_red = bool(red_list)
        if has_red:
            red_idx = np.asarray(red_list, dtype=np.intp)
            red_pos = state.pos[red_idx]
            red_vel = state.vel[red_idx]
            red_sig = state.base_rcs_m2[red_idx].astype(np.float64)
        else:
            red_pos = np.zeros((0, 3), dtype=np.float64)
            red_vel = np.zeros((0, 3), dtype=np.float64)
            red_sig = np.zeros(0, dtype=np.float64)
        terrain = ctx.compiled.terrain
        refresh_vis = (ctx.tick % self._policy_interval) == 0

        rel_pos_batch = np.empty((len(active_ints), 3), dtype=np.float64)
        rel_vel_batch = np.empty((len(active_ints), 3), dtype=np.float64)

        for idx_i, islot in enumerate(active_ints):
            tid = int(ctx.interceptor_target_track[islot])
            ti = track_idx_map.get(tid)
            if ti is not None:
                mc_pos = pos_ext[ti]
                mc_vel = vel_ext[ti]
                self._last_mc_pos[islot] = mc_pos
                self._last_mc_vel[islot] = mc_vel
            else:
                self._last_mc_pos[islot] = (
                    self._last_mc_pos[islot] + self._last_mc_vel[islot] * self._dt
                )
                mc_pos = self._last_mc_pos[islot]
                mc_vel = self._last_mc_vel[islot]

            m_pos = state.pos[islot]
            m_vel = state.vel[islot]
            seeker = self._get_seeker(islot)

            d_mc = m_pos - mc_pos
            dist_mc_sq = float(d_mc[0] * d_mc[0] + d_mc[1] * d_mc[1] + d_mc[2] * d_mc[2])
            seeker_thresh = 1.25 * self._seeker_range_m
            measurements: list[Any] = []
            if has_red and (dist_mc_sq <= seeker_thresh * seeker_thresh or seeker.locked):
                cached_vis = self._cached_vis.get(islot)
                vis = cached_vis[1] if cached_vis is not None else None
                if terrain is not None and (
                    refresh_vis or cached_vis is None or cached_vis[0] != red_key
                ):
                    p0_rep = np.broadcast_to(m_pos, (red_pos.shape[0], 3))
                    vis = np.asarray(los_dda(terrain, p0_rep, red_pos, step_m=25.0), dtype=bool)
                    self._cached_vis[islot] = (red_key, vis)
                measurements = seeker.generate_measurements(
                    interceptor_pos=m_pos,
                    interceptor_vel=m_vel,
                    candidate_pos=red_pos,
                    candidate_vel=red_vel,
                    candidate_sig=red_sig,
                    rng=ctx.rng.radar,
                    candidate_visible=vis if terrain is not None else None,
                )

            est = seeker.step(
                interceptor_pos=m_pos,
                interceptor_vel=m_vel,
                midcourse_pos=mc_pos,
                midcourse_vel=mc_vel,
                measurements=measurements,
                dt=self._dt,
            )

            ctx.interceptor_seeker_locked[islot] = bool(est.locked)
            if est.locked and not self._seeker_handed_off[islot]:
                self._seeker_handed_off[islot] = True
                ctx.events.emit(
                    EventType.SEEKER_HANDOFF,
                    t=ctx.t,
                    tick=ctx.tick,
                    slot=islot,
                    track_id=tid,
                    range_m=float(np.linalg.norm(est.rel_pos)),
                )

            rel_pos_batch[idx_i] = est.rel_pos
            rel_vel_batch[idx_i] = est.rel_vel
            ctx.intent.maneuver_mode[islot] = (
                int(ManeuverMode.TERMINAL) if est.locked else int(ManeuverMode.CRUISE)
            )

        cmds = self._pn_accel(rel_pos_batch, rel_vel_batch, n_prime=self._pn_gain)
        for idx_i, islot in enumerate(active_ints):
            ctx.interceptor_accel_cmd[islot] = cmds[idx_i]


class PlatformsStage:
    """Stage 6: Delayed wave spawns, wind sampling, and 50 Hz platform kinematics."""

    name: str = "platforms"

    def __init__(self, compiled: CompiledScenario) -> None:
        self._dt = float(compiled.scenario.sim.dt)
        self._wind_enabled = bool(compiled.scenario.wind.enabled)
        self._wind_field = WindField(compiled.scenario.wind, n_slots=MAX_SLOTS)

        ip_params = InterceptorParams.from_config(compiled.scenario.blue.interceptor)
        self._static = get_platform(PlatformType.STATIC_SITE)()
        self._fixed_wing = get_platform(PlatformType.AIR_FIXED_WING)()
        self._interceptor = get_platform(PlatformType.AIR_INTERCEPTOR)(params=ip_params)
        self._quad = get_platform(PlatformType.AIR_QUADCOPTER)()
        self._ugv_w = get_platform(PlatformType.GROUND_WHEELED)()
        self._ugv_t = get_platform(PlatformType.GROUND_TRACKED)()
        self._ugvw_reset_terrain = _accepts_kwarg(self._ugv_w.reset, "terrain")
        self._ugvw_reset_trav = _accepts_kwarg(self._ugv_w.reset, "traversability")
        self._ugvt_reset_terrain = _accepts_kwarg(self._ugv_t.reset, "terrain")
        self._ugvt_reset_trav = _accepts_kwarg(self._ugv_t.reset, "traversability")
        self._ugvw_step_trav = _accepts_kwarg(self._ugv_w.step, "traversability")
        self._ugvt_step_trav = _accepts_kwarg(self._ugv_t.step, "traversability")

        self._static_slots = np.asarray(compiled.blue_site_slots, dtype=np.intp)
        self._fw_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.AIR_FIXED_WING
        )
        self._int_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.AIR_INTERCEPTOR
        )
        self._quad_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.AIR_QUADCOPTER
        )
        self._ugvw_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.GROUND_WHEELED
        )
        self._ugvt_slots = tuple(
            ent.slot
            for ent in compiled.entities
            if ent.platform_type == PlatformType.GROUND_TRACKED
        )
        self._delayed_red_template: list[tuple[float, int]] = sorted(
            (float(ent.launch_time_s), ent.slot)
            for ent in compiled.entities
            if ent.team == Team.RED and not ent.active_at_start
        )
        self._red_group_slots: dict[str, tuple[int, ...]] = {
            grp.name: grp.slots for grp in compiled.red_policy_groups
        }
        self._pending_red: list[tuple[float, int]] = []

    @property
    def wind_field(self) -> WindField:
        """Return the WindField instance owned by PlatformsStage."""
        return self._wind_field

    def release_pending_red(
        self,
        ctx: EpisodeContext,
        group_name: str | None = None,
    ) -> list[int]:
        """Immediately activate pending delayed Red slots (used by RELEASE_RESERVE_WAVE)."""
        if not self._pending_red:
            return []
        target_slots = (
            set(self._red_group_slots.get(group_name, ())) if group_name is not None else None
        )
        state = ctx.state
        released: list[int] = []
        remaining: list[tuple[float, int]] = []
        for launch_t, rslot in self._pending_red:
            if target_slots is None or rslot in target_slots:
                if state.alive[rslot] and not state.active[rslot]:
                    state.active[rslot] = True
                    state.prev_pos[rslot] = state.pos[rslot]
                    released.append(rslot)
            else:
                remaining.append((launch_t, rslot))
        self._pending_red = remaining
        return released

    def reset(self, ctx: EpisodeContext) -> None:
        self._wind_field.reset(ctx.rng.wind)
        ctx.wind_field = self._wind_field
        self._static.reset(state=ctx.state, terrain=ctx.compiled.terrain)
        self._fixed_wing.reset()
        self._interceptor.reset()
        self._quad.reset()
        ugvw_reset_kw: dict[str, Any] = {}
        if self._ugvw_reset_terrain:
            ugvw_reset_kw["terrain"] = ctx.compiled.terrain
        if self._ugvw_reset_trav:
            ugvw_reset_kw["traversability"] = ctx.compiled.traversability
        self._ugv_w.reset(**ugvw_reset_kw)
        ugvt_reset_kw: dict[str, Any] = {}
        if self._ugvt_reset_terrain:
            ugvt_reset_kw["terrain"] = ctx.compiled.terrain
        if self._ugvt_reset_trav:
            ugvt_reset_kw["traversability"] = ctx.compiled.traversability
        self._ugv_t.reset(**ugvt_reset_kw)
        self._pending_red = list(self._delayed_red_template)

    def step(self, ctx: EpisodeContext) -> None:
        state = ctx.state
        terrain = ctx.compiled.terrain

        # Activate delayed Red wave spawns whose wave_delay_s has elapsed
        while self._pending_red and ctx.t >= self._pending_red[0][0]:
            _, rslot = self._pending_red.pop(0)
            if state.alive[rslot] and not state.active[rslot]:
                state.active[rslot] = True
                state.prev_pos[rslot] = state.pos[rslot]

        wind: NDArray[np.float64] | None = None
        if self._wind_enabled:
            wind = self._wind_field.sample_at(state.active_mask, ctx.t, self._dt, ctx.rng.wind)

        alive_arr = state.alive
        active_arr = state.active

        if self._static_slots.size > 0 and np.any(state.cooldown_s[self._static_slots] > 0.0):
            # Static sites are grounded at reset(); step only when a launcher cooldown is active
            static_idx = self._static_slots[
                alive_arr[self._static_slots]
                & active_arr[self._static_slots]
                & (state.cooldown_s[self._static_slots] > 0.0)
            ]
            if static_idx.size > 0:
                self._static.step(
                    state, ctx.intent, static_idx, self._dt, terrain=None, wind=wind
                )

        if self._fw_slots:
            fw_list = [s for s in self._fw_slots if alive_arr[s] and active_arr[s]]
            if fw_list:
                self._fixed_wing.step(
                    state,
                    ctx.intent,
                    np.asarray(fw_list, dtype=np.intp),
                    self._dt,
                    terrain=terrain,
                    wind=wind,
                )

        if self._int_slots:
            int_list = [s for s in self._int_slots if alive_arr[s] and active_arr[s]]
            if int_list:
                int_idx = np.asarray(int_list, dtype=np.intp)
                self._interceptor.step(
                    state,
                    ctx.intent,
                    int_idx,
                    self._dt,
                    terrain=terrain,
                    wind=wind,
                    accel_cmd=ctx.interceptor_accel_cmd,
                )
                for islot in int_list:
                    if alive_arr[islot] and float(state.energy[islot]) <= 0.0:
                        state.alive[islot] = False
                        state.active[islot] = False
                        state.hp[islot] = np.float32(0.0)
                        ctx.events.emit(
                            EventType.ENTITY_DESTROYED,
                            t=ctx.t,
                            tick=ctx.tick,
                            slot=islot,
                            cause="ENERGY_EXHAUSTED",
                        )

        if self._quad_slots:
            quad_list = [s for s in self._quad_slots if alive_arr[s] and active_arr[s]]
            if quad_list:
                self._quad.step(
                    state,
                    ctx.intent,
                    np.asarray(quad_list, dtype=np.intp),
                    self._dt,
                    terrain=terrain,
                    wind=wind,
                )

        if self._ugvw_slots:
            ugvw_list = [s for s in self._ugvw_slots if alive_arr[s] and active_arr[s]]
            if ugvw_list:
                ugvw_kw: dict[str, Any] = {"terrain": terrain, "wind": wind}
                if self._ugvw_step_trav:
                    ugvw_kw["traversability"] = ctx.compiled.traversability
                self._ugv_w.step(
                    state,
                    ctx.intent,
                    np.asarray(ugvw_list, dtype=np.intp),
                    self._dt,
                    **ugvw_kw,
                )

        if self._ugvt_slots:
            ugvt_list = [s for s in self._ugvt_slots if alive_arr[s] and active_arr[s]]
            if ugvt_list:
                ugvt_kw: dict[str, Any] = {"terrain": terrain, "wind": wind}
                if self._ugvt_step_trav:
                    ugvt_kw["traversability"] = ctx.compiled.traversability
                self._ugv_t.step(
                    state,
                    ctx.intent,
                    np.asarray(ugvt_list, dtype=np.intp),
                    self._dt,
                    **ugvt_kw,
                )


class Engine:
    """Canonical 50 Hz lockstep simulation loop with double-buffered perception."""

    def __init__(
        self,
        compiled: CompiledScenario,
        record_telemetry: bool | None = None,
        stages: dict[str, Stage] | None = None,
        negation_advisor: Any = None,
    ) -> None:
        self.compiled = compiled
        sim_cfg = compiled.scenario.sim
        self.dt: float = float(sim_cfg.dt)
        self.t_max: float = float(sim_cfg.t_max)
        self.max_ticks: int = int(math.ceil(self.t_max / self.dt - 1e-12))
        self.record_telemetry: bool = (
            bool(sim_cfg.record_telemetry) if record_telemetry is None else bool(record_telemetry)
        )

        self.state = WorldState.create()
        self.intent = IntentBuffers.create()
        self.plots = PlotBuffer()
        self.events = EventLog(record_verbose=self.record_telemetry)

        from cuas_sim.systems.comms_ew import CommsEwSystem
        from cuas_sim.systems.endgame import EndgameStage
        from cuas_sim.systems.shorad import ShoradSystem
        from cuas_sim.systems.tracker import TrackerStage

        self._shorad = ShoradSystem(compiled)
        comms_ew_stage = CommsEwSystem(compiled)
        platforms_stage = PlatformsStage(compiled)
        self._wind_field = platforms_stage.wind_field
        self._negation_advisor = negation_advisor

        default_stages: dict[str, Stage] = {
            "sensors": SensorsStage(compiled),
            "comms_ew": comms_ew_stage,
            "tracker": TrackerStage(compiled),
            "command": CommandStage(
                compiled,
                shorad=self._shorad,
                comms_ew=comms_ew_stage,
                platforms=platforms_stage,
                negation_advisor=negation_advisor,
            ),
            "policies": PoliciesStage(compiled),
            "platforms": platforms_stage,
            "endgame": EndgameStage(shorad=self._shorad),
            "telemetry": TelemetryStage(enabled=self.record_telemetry),
        }
        provided = stages or {}
        unknown = set(provided.keys()) - set(STAGES)
        if unknown:
            raise ValueError(f"Unknown stage names: {sorted(unknown)}")
        self._stages: list[Stage] = [
            provided.get(name, default_stages[name]) for name in STAGES
        ]

        self._master_seed: int = 0
        self.ctx = EpisodeContext(
            state=self.state,
            rng=RngStreams(0),
            compiled=self.compiled,
            intent=self.intent,
            plots=self.plots,
            picture_visible=TacticalPicture.empty(0.0),
            picture_pending=None,
            launch_orders=[],
            events=self.events,
            tick=0,
            t=0.0,
            done=False,
            wind_field=self._wind_field,
            blue_command_state=BlueCommandState(),
            pending_negation_orders=list(self.compiled.scenario.negation_orders),
        )

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Registered stages in canonical execution order."""
        return tuple(self._stages)

    @property
    def rng(self) -> RngStreams:
        """Active episode RNG streams."""
        return self.ctx.rng

    def queue_negation_order(self, order: NegationOrder) -> None:
        """Queue a delayed CommandByNegation order into the active EpisodeContext."""
        self.ctx.pending_negation_orders.append(order)

    def reset(self, master_seed: int) -> None:
        """Deterministically reset WorldState, RNG streams, buffers, and all stages."""
        self._master_seed = int(master_seed)
        rng = RngStreams(self._master_seed)
        self.compiled.populate_world(self.state, rng)
        self.intent.reset()
        self.plots.clear()
        self.events.reset()
        self.ctx = EpisodeContext(
            state=self.state,
            rng=rng,
            compiled=self.compiled,
            intent=self.intent,
            plots=self.plots,
            picture_visible=TacticalPicture.empty(0.0),
            picture_pending=None,
            launch_orders=[],
            events=self.events,
            tick=0,
            t=0.0,
            done=False,
            telemetry_buffer=None,
            wind_field=self._wind_field,
            blue_command_state=BlueCommandState(),
            pending_negation_orders=list(self.compiled.scenario.negation_orders),
        )
        for stage in self._stages:
            stage.reset(self.ctx)

    def step(self) -> bool:
        """Execute one 50 Hz tick strictly across STAGES and swap double buffers."""
        if self.ctx.done:
            return True

        for stage in self._stages:
            stage.step(self.ctx)

        # Double-buffered 1-tick perception swap (SPEC §2.2):
        # tracker writes picture_pending; consumers read picture_visible next tick.
        if self.ctx.picture_pending is not None:
            self.ctx.picture_visible = self.ctx.picture_pending
            self.ctx.picture_pending = None

        self.ctx.plots.clear()
        self.ctx.launch_orders.clear()

        self.ctx.tick += 1
        self.ctx.t = round(self.ctx.tick * self.dt, 10)
        self.state.step_idx = self.ctx.tick
        self.state.t = self.ctx.t

        if self.ctx.tick >= self.max_ticks:
            self.ctx.done = True
        return self.ctx.done

    def _compute_outcome_metrics(self) -> dict[str, Any]:
        """Compute plain-Python MOE summary from final WorldState & EventLog."""
        state = self.state
        compiled = self.compiled
        events = self.events.to_list()

        total_dal = compiled.total_blue_dal_weight
        dal_destroyed_abs = 0.0
        blue_loss_cost = 0.0
        blue_site_outcomes: list[dict[str, Any]] = []

        for slot in compiled.blue_site_slots:
            alive = bool(state.alive[slot])
            hp = float(state.hp[slot]) if alive else 0.0
            hp = max(0.0, min(1.0, hp))
            dal_w = float(state.dal_weight[slot])
            u_cost = float(state.unit_cost[slot])
            dal_destroyed_abs += dal_w * (1.0 - hp)
            blue_loss_cost += u_cost * (1.0 - hp)
            blue_site_outcomes.append(
                {
                    "slot": int(slot),
                    "name": state.name[slot],
                    "dal_weight": dal_w,
                    "alive": alive,
                    "hp": hp,
                    "unit_cost": u_cost,
                }
            )

        dal_value_destroyed = dal_destroyed_abs / total_dal if total_dal > 0.0 else 0.0

        interceptors_launched = sum(
            1 for ev in events if ev.get("type") == EventType.INTERCEPTOR_LAUNCH.value
        )
        shorad_bursts = sum(
            1 for ev in events if ev.get("type") == EventType.SHORAD_BURST.value
        )
        blue_munitions_cost = (
            float(interceptors_launched) * float(compiled.scenario.blue.interceptor.unit_cost)
            + float(shorad_bursts) * float(compiled.scenario.costs.shorad_burst)
        )
        red_cost_committed = float(compiled.total_red_cost_committed)
        cer = (blue_loss_cost + blue_munitions_cost) / max(red_cost_committed, 1.0)

        red_slots = compiled.slot_by_team.get(int(Team.RED), [])
        n_red_total = len(red_slots)
        red_strike_slots = [s for s in red_slots if float(state.warhead_mass_kg[s]) > 0.0]
        n_red_strike = len(red_strike_slots)

        warhead_det_slots: set[int] = set()
        red_killed_by_int = 0
        red_killed_by_shorad = 0
        red_cfit = 0
        blue_cfit = 0
        red_slot_set = set(red_slots)

        for ev in events:
            et = ev.get("type")
            sl = ev.get("slot")
            if et == EventType.ENTITY_DESTROYED.value:
                cause = ev.get("cause")
                if sl in red_slot_set and cause in {"DIRECT_IMPACT", "PROX_FRAG"}:
                    red_killed_by_int += 1
                elif sl in red_slot_set and cause == "SHORAD_BURST":
                    red_killed_by_shorad += 1
                elif sl in red_slot_set and cause == "WARHEAD_DETONATION":
                    warhead_det_slots.add(int(sl))
            elif et == EventType.CFIT.value:
                if sl in red_slot_set:
                    red_cfit += 1
                else:
                    blue_cfit += 1

        # Count surviving strike drones within 60 m of any Blue DAL site at t_end as leakers
        blue_dal_pos = (
            state.pos[list(compiled.blue_site_slots), :2]
            if compiled.blue_site_slots
            else np.zeros((0, 2), dtype=np.float64)
        )
        penetrated_slots = set(warhead_det_slots)
        for s in red_strike_slots:
            if s in penetrated_slots:
                continue
            if state.alive[s] and state.active[s] and blue_dal_pos.shape[0] > 0:
                d_xy = np.linalg.norm(blue_dal_pos - state.pos[s, :2][None, :], axis=1)
                if float(np.min(d_xy)) <= 60.0:
                    penetrated_slots.add(s)

        red_penetrated = len(penetrated_slots)
        p_penetrate = float(red_penetrated) / max(n_red_strike, 1)
        cfit_rate = float(red_cfit) / max(n_red_total, 1)

        return {
            "master_seed": int(self._master_seed),
            "ticks": int(self.ctx.tick),
            "t_end": float(self.ctx.t),
            "dal_value_destroyed": float(min(1.0, max(0.0, dal_value_destroyed))),
            "p_penetrate": float(min(1.0, max(0.0, p_penetrate))),
            "cer": float(cer),
            "cfit_rate": float(min(1.0, max(0.0, cfit_rate))),
            "blue_loss_cost": float(blue_loss_cost),
            "blue_munitions_cost": float(blue_munitions_cost),
            "red_cost_committed": float(red_cost_committed),
            "interceptors_launched": int(interceptors_launched),
            "shorad_bursts": int(shorad_bursts),
            "n_red_total": int(n_red_total),
            "n_red_strike": int(n_red_strike),
            "red_killed_by_interceptor": int(red_killed_by_int),
            "red_killed_by_shorad": int(red_killed_by_shorad),
            "red_cfit": int(red_cfit),
            "blue_cfit": int(blue_cfit),
            "red_penetrated": int(red_penetrated),
            "any_penetration": bool(red_penetrated > 0),
            "blue_site_outcomes": blue_site_outcomes,
        }

    def run_episode(self, master_seed: int) -> EpisodeResult:
        """Reset with master_seed and execute until episode termination."""
        self.reset(master_seed)
        while not self.step():
            pass
        return EpisodeResult(
            master_seed=self._master_seed,
            scenario_hash=self.compiled.scenario_hash,
            ticks=self.ctx.tick,
            t_end=self.ctx.t,
            events=self.events.to_list(),
            metrics=self._compute_outcome_metrics(),
            telemetry=self.ctx.telemetry_buffer,
        )
