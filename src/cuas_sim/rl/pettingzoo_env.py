"""PettingZoo ParallelEnv RL wrapper and PPO smoke runner over 10 Hz ticks (SPEC §4, §10).

Truth isolation:
    Agent observations are constructed strictly via ``cuas_sim.command.observation``
    (``build_ownship_obs`` from ``nav_state`` / receivers and ``build_padded_track_table``
    from ``TacticalPicture``) plus noisy pre-mission ``red_intel``. Ground-truth enemy
    positions or ``WorldState.pos/vel`` are never exposed to RL observations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from cuas_sim.command.encoding import EGO_OBS_DIM, RED_ACT_DIM, decode_red_action, encode_ego_obs
from cuas_sim.command.observation import (
    IntelTarget,
    build_ownship_obs,
    build_padded_track_table,
)
from cuas_sim.command.picture import IntentBuffers, OwnshipObs
from cuas_sim.command.schemas import Scenario, WcsMode
from cuas_sim.core.coords import wrap_pi
from cuas_sim.core.engine import Engine, EpisodeContext, PoliciesStage
from cuas_sim.core.events import EventType
from cuas_sim.core.scenario import CompiledScenario, compile_scenario
from cuas_sim.core.state import AltMode, ManeuverMode, PlatformType, Team

OBS_DIM: int = 15
ACT_DIM: int = 4

_DEFAULT_SCENARIO_REL = Path("scenarios") / "m0_demo.yaml"


def _default_scenario_path() -> Path:
    """Locate the repository default scenario YAML."""
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / _DEFAULT_SCENARIO_REL
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / _DEFAULT_SCENARIO_REL
    if cwd_candidate.exists():
        return cwd_candidate
    raise FileNotFoundError(f"Could not locate default scenario at {candidate}")


class _RlPoliciesStage:
    """Engine Stage 5 wrapper that preserves non-RL policies & interceptor guidance
    while applying RL-commanded intents for controlled slots."""

    name: str = "policies"

    def __init__(
        self,
        compiled: CompiledScenario,
        controlled_red_slots: Sequence[int],
    ) -> None:
        self._inner = PoliciesStage(compiled)
        self._controlled_slots: tuple[int, ...] = tuple(int(s) for s in controlled_red_slots)
        self._rl_heading = np.zeros(64, dtype=np.float64)
        self._rl_alt_m = np.zeros(64, dtype=np.float64)
        self._rl_alt_mode = np.full(64, int(AltMode.AGL), dtype=np.int8)
        self._rl_speed = np.zeros(64, dtype=np.float64)
        self._rl_mode = np.full(64, int(ManeuverMode.CRUISE), dtype=np.int8)
        self._has_cmd = np.zeros(64, dtype=np.bool_)

    def reset(self, ctx: EpisodeContext) -> None:
        self._inner.reset(ctx)
        self._rl_heading.fill(0.0)
        self._rl_alt_m.fill(200.0)
        self._rl_alt_mode.fill(int(AltMode.AGL))
        self._rl_speed.fill(35.0)
        self._rl_mode.fill(int(ManeuverMode.CRUISE))
        self._has_cmd.fill(False)

    def set_slot_intent(
        self,
        slot: int,
        *,
        heading_rad: float,
        alt_m: float,
        alt_mode: int,
        speed_mps: float,
        maneuver_mode: int,
    ) -> None:
        self._rl_heading[slot] = float(heading_rad)
        self._rl_alt_m[slot] = float(alt_m)
        self._rl_alt_mode[slot] = int(alt_mode)
        self._rl_speed[slot] = float(speed_mps)
        self._rl_mode[slot] = int(maneuver_mode)
        self._has_cmd[slot] = True

    def step(self, ctx: EpisodeContext) -> None:
        self._inner.step(ctx)
        intent = ctx.intent
        for slot in self._controlled_slots:
            if self._has_cmd[slot]:
                intent.heading_rad[slot] = self._rl_heading[slot]
                intent.alt_m[slot] = self._rl_alt_m[slot]
                intent.alt_mode[slot] = self._rl_alt_mode[slot]
                intent.speed_mps[slot] = self._rl_speed[slot]
                intent.maneuver_mode[slot] = self._rl_mode[slot]


class CuasParallelEnv(ParallelEnv[str, NDArray[np.float32], NDArray[np.float32]]):
    """PettingZoo ParallelEnv wrapping cuas-sim Engine over 10 Hz decision ticks."""

    metadata: dict[str, Any] = {
        "render_modes": ["human", "ansi"],
        "name": "cuas_sim_parallel_v0",
    }

    def __init__(
        self,
        scenario: Scenario | CompiledScenario | str | Path | None = None,
        *,
        ticks_per_decision: int | None = 5,
        max_cycles: int | None = None,
        controlled_groups: Sequence[str] | None = None,
        control_blue: bool = False,
        seed: int = 0,
        render_mode: str | None = None,
        record_telemetry: bool = False,
        obs_mode: str = "legacy",
    ) -> None:
        super().__init__()
        if obs_mode not in ("legacy", "ego"):
            raise ValueError(f"obs_mode must be 'legacy' or 'ego', got {obs_mode!r}")
        self.obs_mode = obs_mode
        if scenario is None:
            sc_obj = Scenario.from_yaml(_default_scenario_path())
            self._compiled = compile_scenario(sc_obj)
        elif isinstance(scenario, (str, Path)):
            sc_obj = Scenario.from_yaml(scenario)
            self._compiled = compile_scenario(sc_obj)
        elif isinstance(scenario, Scenario):
            self._compiled = compile_scenario(scenario)
        elif isinstance(scenario, CompiledScenario):
            self._compiled = scenario
        else:
            raise TypeError(f"Unsupported scenario type: {type(scenario)!r}")

        self._base_blue_order = self._compiled.scenario.blue.model_copy(deep=True)
        sim_cfg = self._compiled.scenario.sim
        if ticks_per_decision is None:
            self.ticks_per_decision = max(
                1, round(1.0 / (float(sim_cfg.policy_hz) * float(sim_cfg.dt)))
            )
        else:
            self.ticks_per_decision = max(1, int(ticks_per_decision))

        self.max_cycles: int | None = int(max_cycles) if max_cycles is not None else None
        self.render_mode = render_mode
        self._seed = int(seed)
        self._control_blue = bool(control_blue)

        # Terrain normalization geometry (bounds_xy_m = [xmin, xmax, ymin, ymax])
        xmin, xmax, ymin, ymax = self._compiled.scenario.terrain.bounds_xy_m
        self._cx = 0.5 * (float(xmin) + float(xmax))
        self._cy = 0.5 * (float(ymin) + float(ymax))
        self._hx = max(0.5 * (float(xmax) - float(xmin)), 1.0)
        self._hy = max(0.5 * (float(ymax) - float(ymin)), 1.0)
        self._diag = max(math.hypot(2.0 * self._hx, 2.0 * self._hy), 1.0)
        self._t_max = max(float(sim_cfg.t_max), 1e-6)

        # Select controlled Red slots
        group_filter = set(controlled_groups) if controlled_groups is not None else None
        if group_filter is not None:
            allowed_slots: set[int] = set()
            for grp in self._compiled.red_policy_groups:
                if grp.name in group_filter:
                    allowed_slots.update(grp.slots)
        else:
            allowed_slots = set(self._compiled.slot_by_team.get(int(Team.RED), ()))

        red_entities = [
            ent
            for ent in self._compiled.entities
            if ent.team == Team.RED and ent.slot in allowed_slots
        ]
        if not red_entities:
            raise ValueError("No Red entities available to control in CuasParallelEnv")

        self._agent_to_slot: dict[str, int] = {}
        self._slot_to_agent: dict[int, str] = {}
        self._entity_by_slot: dict[int, Any] = {}
        possible: list[str] = []
        used_names: set[str] = set()

        for ent in red_entities:
            agent_id = ent.name if ent.name not in used_names else f"{ent.name}_s{ent.slot}"
            used_names.add(agent_id)
            possible.append(agent_id)
            self._agent_to_slot[agent_id] = int(ent.slot)
            self._slot_to_agent[int(ent.slot)] = agent_id
            self._entity_by_slot[int(ent.slot)] = ent

        self._red_agents: tuple[str, ...] = tuple(possible)
        self._controlled_red_slots: tuple[int, ...] = tuple(
            self._agent_to_slot[a] for a in self._red_agents
        )

        self._blue_agent_id: str | None = "blue_c2" if self._control_blue else None
        if self._blue_agent_id is not None:
            possible.append(self._blue_agent_id)

        self.possible_agents: list[str] = possible
        self.agents: list[str] = []

        ego = obs_mode == "ego"

        def _box(dim: int, lo: float, hi: float) -> spaces.Box:
            return spaces.Box(
                low=np.full(dim, lo, dtype=np.float32),
                high=np.full(dim, hi, dtype=np.float32),
                dtype=np.float32,
            )

        # Cache distinct Box instances per agent for PettingZoo object-identity invariant
        self._obs_spaces: dict[str, spaces.Box] = {}
        self._act_spaces: dict[str, spaces.Box] = {}
        for agent in self.possible_agents:
            red = agent in self._agent_to_slot
            self._obs_spaces[agent] = (
                _box(EGO_OBS_DIM, -5.0, 5.0) if (ego and red) else _box(OBS_DIM, -10.0, 10.0)
            )
            self._act_spaces[agent] = _box(RED_ACT_DIM if (ego and red) else ACT_DIM, -1.0, 1.0)

        self._rl_stage = _RlPoliciesStage(self._compiled, self._controlled_red_slots)
        self.engine = Engine(
            self._compiled,
            record_telemetry=record_telemetry,
            stages={"policies": self._rl_stage},
        )

        self._decision_step: int = 0
        self._prev_dal_destroyed: float = 0.0
        self._prev_intel_dist: dict[int, float] = {}
        self._last_heading: dict[int, float] = {}
        self._prev_event_idx: int = 0
        self._episode_returns: dict[str, float] = {}

    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self._act_spaces[agent]

    def _compute_dal_destroyed(self) -> float:
        total_w = float(self._compiled.total_blue_dal_weight)
        if total_w <= 0.0:
            return 0.0
        state = self.engine.state
        destroyed = 0.0
        for bslot in self._compiled.blue_site_slots:
            hp = float(state.hp[bslot]) if state.alive[bslot] else 0.0
            hp = max(0.0, min(1.0, hp))
            destroyed += float(state.dal_weight[bslot]) * (1.0 - hp)
        return float(min(1.0, max(0.0, destroyed / total_w)))

    @staticmethod
    def _nearest_intel(
        nav_pos: NDArray[np.float64],
        intel_targets: Sequence[IntelTarget],
    ) -> tuple[float, float, float, float]:
        if not intel_targets:
            return (0.0, 0.0, 0.0, 0.0)
        nx, ny, nz = float(nav_pos[0]), float(nav_pos[1]), float(nav_pos[2])
        best_d2 = float("inf")
        best_dx = 0.0
        best_dy = 0.0
        best_dz = 0.0
        for tgt in intel_targets:
            dx = float(tgt.pos_enu[0]) - nx
            dy = float(tgt.pos_enu[1]) - ny
            dz = float(tgt.pos_enu[2]) - nz
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_dx = dx
                best_dy = dy
                best_dz = dz
        return (best_dx, best_dy, best_dz, math.sqrt(best_d2))

    def _build_red_observations(self, agent_ids: Sequence[str]) -> dict[str, NDArray[np.float32]]:
        red_list = [a for a in agent_ids if a in self._agent_to_slot]
        if not red_list:
            return {}

        slots = [self._agent_to_slot[a] for a in red_list]
        state = self.engine.state
        ctx = self.engine.ctx
        own_obs: OwnshipObs = build_ownship_obs(
            slots=slots,
            nav_pos=state.nav_pos,
            nav_vel=state.nav_vel,
            energy=state.energy,
            rwr_state=state.rwr_state,
            rwr_bearing_rad=state.rwr_bearing_rad,
            comms_linked=state.comms_linked,
            t=ctx.t,
        )

        t_norm = min(1.0, max(0.0, float(own_obs.t) / self._t_max))
        intel = ctx.red_intel
        out: dict[str, NDArray[np.float32]] = {}

        if self.obs_mode == "ego":
            for row, agent in enumerate(red_list):
                out[agent] = encode_ego_obs(own_obs, row, intel)
            return out

        for row, agent in enumerate(red_list):
            npos = own_obs.nav_pos[row]
            nvel = own_obs.nav_vel[row]
            rwr_s = int(own_obs.rwr_state[row])
            rwr_b = float(own_obs.rwr_bearing_rad[row]) if rwr_s > 0 else 0.0
            dx, dy, dz, dist_xy = self._nearest_intel(npos, intel)

            vec = np.array(
                [
                    (float(npos[0]) - self._cx) / self._hx,
                    (float(npos[1]) - self._cy) / self._hy,
                    float(npos[2]) / 2000.0,
                    float(nvel[0]) / 100.0,
                    float(nvel[1]) / 100.0,
                    float(nvel[2]) / 100.0,
                    float(own_obs.energy[row]),
                    float(rwr_s) / 2.0,
                    rwr_b / math.pi,
                    1.0 if bool(own_obs.comms_linked[row]) else 0.0,
                    dx / (2.0 * self._hx),
                    dy / (2.0 * self._hy),
                    dz / 2000.0,
                    dist_xy / self._diag,
                    t_norm,
                ],
                dtype=np.float32,
            )
            np.clip(vec, -10.0, 10.0, out=vec)
            out[agent] = vec

        return out

    def _build_blue_observation(self) -> NDArray[np.float32]:
        """Build truth-isolated Blue C2 observation strictly from TacticalPicture."""
        ctx = self.engine.ctx
        pic = ctx.picture_visible
        table = build_padded_track_table(pic, ctx.t, max_tracks=8)
        valid = table["valid_mask"]
        n_valid = int(np.sum(valid))
        n_conf = int(np.sum(table["confirmed"] & valid))
        n_auth = int(np.sum(table["authorized"] & valid))

        if n_valid > 0:
            idx0 = int(np.flatnonzero(valid)[0])
            pos0 = table["pos"][idx0]
            vel0 = table["vel"][idx0]
            px = (float(pos0[0]) - self._cx) / self._hx
            py = (float(pos0[1]) - self._cy) / self._hy
            pz = float(pos0[2]) / 2000.0
            vx = float(vel0[0]) / 100.0
            vy = float(vel0[1]) / 100.0
            vz = float(vel0[2]) / 100.0
        else:
            px = py = pz = vx = vy = vz = 0.0

        state = self.engine.state
        total_int_ammo = sum(int(state.ammo[s]) for s in self._compiled.launcher_slots)
        total_shorad_ammo = sum(int(state.ammo[s]) for s in self._compiled.shorad_slots)
        dal_alive = 1.0 - self._compute_dal_destroyed()
        t_norm = min(1.0, max(0.0, float(ctx.t) / self._t_max))

        vec = np.array(
            [
                px,
                py,
                pz,
                vx,
                vy,
                vz,
                dal_alive,
                min(1.0, float(n_valid) / 8.0),
                min(1.0, float(n_conf) / 8.0),
                min(1.0, float(n_auth) / 8.0),
                min(1.0, float(total_int_ammo) / 16.0),
                min(1.0, float(total_shorad_ammo) / 48.0),
                min(1.0, float(len(pic.esm_bearings)) / 8.0),
                1.0 if self._compiled.scenario.blue.shoot_look_shoot else 0.0,
                t_norm,
            ],
            dtype=np.float32,
        )
        np.clip(vec, -10.0, 10.0, out=vec)
        return vec

    def _build_observations(self, agent_ids: Sequence[str]) -> dict[str, NDArray[np.float32]]:
        obs = self._build_red_observations(agent_ids)
        if self._blue_agent_id is not None and self._blue_agent_id in agent_ids:
            obs[self._blue_agent_id] = self._build_blue_observation()
        return obs

    def _apply_red_action(
        self,
        slot: int,
        action: NDArray[np.float32],
        own_row_vel: NDArray[np.float64],
    ) -> None:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        vx, vy = float(own_row_vel[0]), float(own_row_vel[1])
        if math.hypot(vx, vy) > 0.5:
            cur_heading = math.atan2(vy, vx)
        else:
            cur_heading = self._last_heading.get(slot, 0.0)

        if self.obs_mode == "ego":
            h, alt, am, spd, man = decode_red_action(a.astype(np.float32), cur_heading)
            self._last_heading[slot] = h
            self._rl_stage.set_slot_intent(
                slot, heading_rad=h, alt_m=alt, alt_mode=am, speed_mps=spd, maneuver_mode=man
            )
            intent = self.engine.intent
            intent.heading_rad[slot] = h
            intent.alt_m[slot] = alt
            intent.alt_mode[slot] = am
            intent.speed_mps[slot] = spd
            intent.maneuver_mode[slot] = man
            return

        delta_heading = float(a[0]) * (0.5 * math.pi)
        cmd_heading = float(wrap_pi(cur_heading + delta_heading))
        self._last_heading[slot] = cmd_heading

        # Action[1]: AGL altitude in [5.0, 445.0] m
        cmd_alt_m = 225.0 + 220.0 * float(a[1])
        cmd_alt_mode = int(AltMode.AGL)

        # Action[2]: platform-agnostic speed fraction mapped to platform envelope
        ent = self._entity_by_slot[slot]
        if ent.platform_type == PlatformType.AIR_FIXED_WING:
            cmd_speed = 50.0 + 30.0 * float(a[2])  # [20, 80] m/s
        elif ent.platform_type == PlatformType.AIR_QUADCOPTER:
            cmd_speed = 14.0 + 14.0 * float(a[2])  # [0, 28] m/s
        else:
            cmd_speed = 7.5 + 7.5 * float(a[2])  # [0, 15] m/s (UGV)

        # Action[3]: maneuver / evasion / terminal dive trigger
        trig = float(a[3])
        if trig < -0.33:
            cmd_mode = int(ManeuverMode.NOE)
        elif trig > 0.33:
            cmd_mode = int(ManeuverMode.DIVING if a[1] < -0.5 else ManeuverMode.EVADE)
        else:
            cmd_mode = int(ManeuverMode.CRUISE)

        self._rl_stage.set_slot_intent(
            slot,
            heading_rad=cmd_heading,
            alt_m=cmd_alt_m,
            alt_mode=cmd_alt_mode,
            speed_mps=cmd_speed,
            maneuver_mode=cmd_mode,
        )
        intent: IntentBuffers = self.engine.intent
        intent.heading_rad[slot] = cmd_heading
        intent.alt_m[slot] = cmd_alt_m
        intent.alt_mode[slot] = cmd_alt_mode
        intent.speed_mps[slot] = cmd_speed
        intent.maneuver_mode[slot] = cmd_mode

    def _apply_blue_action(self, action: NDArray[np.float32]) -> None:
        """Map optional Blue C2 action to standing BlueDefenseOrder posture."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        blue_order = self._compiled.scenario.blue
        if a[0] < -0.33:
            blue_order.wcs_interceptor = WcsMode.WEAPONS_HOLD
        elif a[0] < 0.33:
            blue_order.wcs_interceptor = WcsMode.WEAPONS_TIGHT
        else:
            blue_order.wcs_interceptor = WcsMode.WEAPONS_FREE

        if a[1] < -0.33:
            blue_order.wcs_shorad = WcsMode.WEAPONS_HOLD
        elif a[1] < 0.33:
            blue_order.wcs_shorad = WcsMode.WEAPONS_TIGHT
        else:
            blue_order.wcs_shorad = WcsMode.WEAPONS_FREE

        blue_order.shoot_look_shoot = bool(a[2] >= 0.0)
        blue_order.salvo_cap = 2 if a[3] > 0.5 else 1

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict[str, Any]]]:
        _ = options
        if seed is not None:
            self._seed = int(seed)

        # Restore original BlueDefenseOrder in case control_blue mutated it
        self._compiled.scenario.blue = self._base_blue_order.model_copy(deep=True)
        self.engine.reset(self._seed)

        self.agents = list(self.possible_agents)
        self._decision_step = 0
        self._prev_dal_destroyed = self._compute_dal_destroyed()
        self._prev_event_idx = len(self.engine.events)
        self._episode_returns = dict.fromkeys(self.possible_agents, 0.0)

        state = self.engine.state
        intel = self.engine.ctx.red_intel
        self._prev_intel_dist.clear()
        self._last_heading.clear()

        own_obs = build_ownship_obs(
            slots=self._controlled_red_slots,
            nav_pos=state.nav_pos,
            nav_vel=state.nav_vel,
            energy=state.energy,
            rwr_state=state.rwr_state,
            rwr_bearing_rad=state.rwr_bearing_rad,
            comms_linked=state.comms_linked,
            t=self.engine.ctx.t,
        )
        for row, slot in enumerate(self._controlled_red_slots):
            _, _, _, dist_xy = self._nearest_intel(own_obs.nav_pos[row], intel)
            self._prev_intel_dist[slot] = dist_xy
            ent = self._entity_by_slot[slot]
            self._last_heading[slot] = float(ent.rpy[2])

        observations = self._build_observations(self.agents)
        infos: dict[str, dict[str, Any]] = {
            agent: {
                "t": float(self.engine.ctx.t),
                "decision_step": 0,
                "dal_destroyed": self._prev_dal_destroyed,
            }
            for agent in self.agents
        }
        return observations, infos

    def step(
        self,
        actions: dict[str, NDArray[np.float32]],
    ) -> tuple[
        dict[str, NDArray[np.float32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        live_agents = list(self.agents)
        state = self.engine.state

        # Build truth-isolated pre-step ownship velocities for delta-heading actions
        active_red_agents = [a for a in live_agents if a in self._agent_to_slot]
        if active_red_agents:
            red_slots = [self._agent_to_slot[a] for a in active_red_agents]
            pre_obs = build_ownship_obs(
                slots=red_slots,
                nav_pos=state.nav_pos,
                nav_vel=state.nav_vel,
                energy=state.energy,
                rwr_state=state.rwr_state,
                rwr_bearing_rad=state.rwr_bearing_rad,
                comms_linked=state.comms_linked,
                t=self.engine.ctx.t,
            )
            for row, agent in enumerate(active_red_agents):
                if agent in actions:
                    self._apply_red_action(red_slots[row], actions[agent], pre_obs.nav_vel[row])

        if self._blue_agent_id is not None and self._blue_agent_id in actions:
            self._apply_blue_action(actions[self._blue_agent_id])

        # Advance 50 Hz Engine across ticks_per_decision ticks (default 5 -> 10 Hz)
        for _ in range(self.ticks_per_decision):
            done = self.engine.step()
            if done or not any(bool(state.alive[s]) for s in self._controlled_red_slots):
                break

        self._decision_step += 1

        # Gather outcome deltas from new events & DAL HP changes
        all_events = self.engine.events.to_list()
        new_events = all_events[self._prev_event_idx :]
        self._prev_event_idx = len(all_events)

        cur_dal_destroyed = self._compute_dal_destroyed()
        delta_dal = max(0.0, cur_dal_destroyed - self._prev_dal_destroyed)
        self._prev_dal_destroyed = cur_dal_destroyed

        cfit_slots: set[int] = set()
        killed_slots: set[int] = set()
        exhausted_slots: set[int] = set()
        detonated_slots: set[int] = set()

        for ev in new_events:
            et = ev.get("type")
            sl = ev.get("slot")
            if sl is None:
                continue
            slot_i = int(sl)
            if et == EventType.CFIT.value:
                cfit_slots.add(slot_i)
            elif et == EventType.ENTITY_DESTROYED.value:
                cause = str(ev.get("cause", ""))
                if cause in {"DIRECT_IMPACT", "PROX_FRAG", "SHORAD_BURST"}:
                    killed_slots.add(slot_i)
                elif cause == "ENERGY_EXHAUSTED":
                    exhausted_slots.add(slot_i)
                elif cause == "WARHEAD_DETONATION":
                    detonated_slots.add(slot_i)

        # Post-step truth-isolated observations
        observations = self._build_observations(live_agents)

        # Progress shaping from nav_pos & red_intel (truth-isolated)
        post_red_obs: OwnshipObs | None = None
        if active_red_agents:
            red_slots = [self._agent_to_slot[a] for a in active_red_agents]
            post_red_obs = build_ownship_obs(
                slots=red_slots,
                nav_pos=state.nav_pos,
                nav_vel=state.nav_vel,
                energy=state.energy,
                rwr_state=state.rwr_state,
                rwr_bearing_rad=state.rwr_bearing_rad,
                comms_linked=state.comms_linked,
                t=self.engine.ctx.t,
            )
        row_by_agent = {a: idx for idx, a in enumerate(active_red_agents)}

        all_red_dead = not any(bool(state.alive[s]) for s in self._controlled_red_slots)
        time_truncated = bool(
            self.engine.ctx.done
            or (self.max_cycles is not None and self._decision_step >= self.max_cycles)
        )

        rewards: dict[str, float] = {}
        terminations: dict[str, bool] = {}
        truncations: dict[str, bool] = {}
        infos: dict[str, dict[str, Any]] = {}

        intel = self.engine.ctx.red_intel
        for agent in live_agents:
            if agent == self._blue_agent_id:
                rew = -10.0 * delta_dal + 1.0 * float(len(killed_slots))
                term = all_red_dead
                trunc = (not term) and time_truncated
                rewards[agent] = float(rew)
                terminations[agent] = term
                truncations[agent] = trunc
                self._episode_returns[agent] = self._episode_returns.get(agent, 0.0) + float(rew)
                infos[agent] = {
                    "t": float(self.engine.ctx.t),
                    "decision_step": self._decision_step,
                    "dal_destroyed": cur_dal_destroyed,
                    "episode_return": self._episode_returns[agent],
                }
                continue

            slot = self._agent_to_slot[agent]
            is_alive = bool(state.alive[slot])
            is_active = bool(state.active[slot])

            rew = 0.0
            if is_alive and is_active and post_red_obs is not None:
                row = row_by_agent[agent]
                _, _, _, dist_xy = self._nearest_intel(post_red_obs.nav_pos[row], intel)
                prev_dist = self._prev_intel_dist.get(slot, dist_xy)
                self._prev_intel_dist[slot] = dist_xy
                rew += float(np.clip(0.002 * (prev_dist - dist_xy), -0.5, 0.5))

            rew += 10.0 * delta_dal
            if slot in detonated_slots:
                rew += 5.0
            if slot in killed_slots:
                rew -= 2.0
            if slot in cfit_slots:
                rew -= 3.0
            if slot in exhausted_slots:
                rew -= 1.0

            term = not is_alive
            trunc = (not term) and time_truncated

            rewards[agent] = float(rew)
            terminations[agent] = term
            truncations[agent] = trunc
            self._episode_returns[agent] = self._episode_returns.get(agent, 0.0) + float(rew)
            infos[agent] = {
                "t": float(self.engine.ctx.t),
                "decision_step": self._decision_step,
                "alive": is_alive,
                "active": is_active,
                "dal_destroyed": cur_dal_destroyed,
                "penetrated": slot in detonated_slots,
                "cfit": slot in cfit_slots,
                "episode_return": self._episode_returns[agent],
            }

        self.agents = [a for a in live_agents if not (terminations[a] or truncations[a])]
        return observations, rewards, terminations, truncations, infos

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        msg = (
            f"t={self.engine.ctx.t:.2f}s step={self._decision_step} "
            f"alive_agents={len(self.agents)}/{len(self.possible_agents)} "
            f"dal_destroyed={self._prev_dal_destroyed:.3f}"
        )
        if self.render_mode == "human":
            print(msg)
            return None
        return msg

    def close(self) -> None:
        return None


def run_ppo_smoke(
    scenario_path: str | Path | None = None,
    *,
    episodes: int = 2,
    max_cycles: int = 80,
    seed: int = 42,
    hidden_dim: int = 32,
    lr: float = 3e-3,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
) -> dict[str, Any]:
    """Run a pure-NumPy PPO-clip actor-critic rollout & gradient update smoke check."""
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")

    env = CuasParallelEnv(scenario=scenario_path, max_cycles=max_cycles, seed=seed)
    rng = np.random.default_rng(int(seed))

    # Parameter-shared 2-layer tanh actor-critic (Gaussian policy + scalar value)
    scale1 = math.sqrt(2.0 / (OBS_DIM + hidden_dim))
    scale2 = math.sqrt(2.0 / (hidden_dim + ACT_DIM))
    w1_pi = rng.normal(0.0, scale1, size=(OBS_DIM, hidden_dim))
    b1_pi = np.zeros(hidden_dim, dtype=np.float64)
    w2_pi = rng.normal(0.0, scale2, size=(hidden_dim, ACT_DIM))
    b2_pi = np.zeros(ACT_DIM, dtype=np.float64)
    log_std = np.full(ACT_DIM, -0.5, dtype=np.float64)

    w1_v = rng.normal(0.0, scale1, size=(OBS_DIM, hidden_dim))
    b1_v = np.zeros(hidden_dim, dtype=np.float64)
    w2_v = rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + 1)), size=(hidden_dim, 1))
    b2_v = np.zeros(1, dtype=np.float64)

    def _actor_forward(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        h = np.tanh(x @ w1_pi + b1_pi)
        mu = np.tanh(h @ w2_pi + b2_pi)
        return mu, h

    def _critic_forward(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        h = np.tanh(x @ w1_v + b1_v)
        v = (h @ w2_v + b2_v)[:, 0]
        return v, h

    all_obs: list[NDArray[np.float64]] = []
    all_act: list[NDArray[np.float64]] = []
    all_logp: list[float] = []
    all_adv: list[float] = []
    all_ret: list[float] = []
    episode_returns: list[float] = []
    total_steps = 0

    gamma = 0.99
    gae_lambda = 0.95

    for ep in range(episodes):
        obs_dict, _ = env.reset(seed=seed + ep)
        traj_obs: dict[str, list[NDArray[np.float64]]] = {a: [] for a in env.possible_agents}
        traj_act: dict[str, list[NDArray[np.float64]]] = {a: [] for a in env.possible_agents}
        traj_logp: dict[str, list[float]] = {a: [] for a in env.possible_agents}
        traj_rew: dict[str, list[float]] = {a: [] for a in env.possible_agents}
        traj_val: dict[str, list[float]] = {a: [] for a in env.possible_agents}
        traj_done: dict[str, list[bool]] = {a: [] for a in env.possible_agents}
        ep_ret = 0.0

        while env.agents:
            cur_agents = list(env.agents)
            x_batch = np.stack([obs_dict[a].astype(np.float64) for a in cur_agents], axis=0)
            mu_batch, _ = _actor_forward(x_batch)
            v_batch, _ = _critic_forward(x_batch)
            std = np.exp(np.clip(log_std, -2.5, 0.5))

            raw_actions = mu_batch + rng.normal(0.0, 1.0, size=mu_batch.shape) * std[None, :]
            clipped_actions = np.clip(raw_actions, -1.0, 1.0)
            logp_batch = -0.5 * np.sum(
                ((raw_actions - mu_batch) / std[None, :]) ** 2
                + 2.0 * np.log(std[None, :])
                + math.log(2.0 * math.pi),
                axis=1,
            )

            actions_dict = {
                agent: clipped_actions[i].astype(np.float32) for i, agent in enumerate(cur_agents)
            }
            next_obs, rews, terms, truncs, _ = env.step(actions_dict)
            total_steps += 1

            for i, agent in enumerate(cur_agents):
                r = float(rews[agent])
                done_flag = bool(terms[agent] or truncs[agent])
                traj_obs[agent].append(x_batch[i])
                traj_act[agent].append(raw_actions[i])
                traj_logp[agent].append(float(logp_batch[i]))
                traj_rew[agent].append(r)
                traj_val[agent].append(float(v_batch[i]))
                traj_done[agent].append(done_flag)
                ep_ret += r

            obs_dict = next_obs

        episode_returns.append(float(ep_ret))

        # Per-agent GAE(gamma, lambda)
        for agent in env.possible_agents:
            rewards_a = traj_rew[agent]
            if not rewards_a:
                continue
            vals_a = traj_val[agent]
            dones_a = traj_done[agent]
            n_t = len(rewards_a)
            adv_a = np.zeros(n_t, dtype=np.float64)
            last_gae = 0.0
            for t_idx in range(n_t - 1, -1, -1):
                nonterminal = 0.0 if dones_a[t_idx] else 1.0
                next_val = vals_a[t_idx + 1] if t_idx + 1 < n_t else 0.0
                delta = rewards_a[t_idx] + gamma * next_val * nonterminal - vals_a[t_idx]
                last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
                adv_a[t_idx] = last_gae
            ret_a = adv_a + np.asarray(vals_a, dtype=np.float64)

            all_obs.extend(traj_obs[agent])
            all_act.extend(traj_act[agent])
            all_logp.extend(traj_logp[agent])
            all_adv.extend(adv_a.tolist())
            all_ret.extend(ret_a.tolist())

    env.close()

    obs_arr = np.stack(all_obs, axis=0)
    act_arr = np.stack(all_act, axis=0)
    logp_old_arr = np.asarray(all_logp, dtype=np.float64)
    adv_arr = np.asarray(all_adv, dtype=np.float64)
    ret_arr = np.asarray(all_ret, dtype=np.float64)
    adv_arr = (adv_arr - np.mean(adv_arr)) / (np.std(adv_arr) + 1e-8)

    w2_pi_before = w2_pi.copy()
    policy_loss = 0.0
    value_loss = 0.0
    approx_kl = 0.0
    n_samples = float(obs_arr.shape[0])

    for _ in range(ppo_epochs):
        mu, h_pi = _actor_forward(obs_arr)
        std = np.exp(np.clip(log_std, -2.5, 0.5))
        inv_var = 1.0 / (std * std)
        diff = act_arr - mu
        logp = -0.5 * np.sum(
            (diff * diff) * inv_var[None, :] + 2.0 * np.log(std[None, :]) + math.log(2.0 * math.pi),
            axis=1,
        )
        ratio = np.exp(np.clip(logp - logp_old_arr, -10.0, 10.0))
        surr1 = ratio * adv_arr
        surr2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_arr
        use_unclipped = surr1 <= surr2
        policy_loss = float(-np.mean(np.minimum(surr1, surr2)))
        approx_kl = float(np.mean(logp_old_arr - logp))

        # Analytical gradient of -mean(min(surr1, surr2)) wrt mu and log_std
        d_logp = np.where(use_unclipped, -(ratio * adv_arr) / n_samples, 0.0)
        d_mu = d_logp[:, None] * (diff * inv_var[None, :])
        d_log_std = np.sum(
            d_logp[:, None] * ((diff * diff) * inv_var[None, :] - 1.0),
            axis=0,
        )

        d_pre_mu = d_mu * (1.0 - mu * mu)
        g_w2_pi = h_pi.T @ d_pre_mu
        g_b2_pi = np.sum(d_pre_mu, axis=0)
        d_h_pi = d_pre_mu @ w2_pi.T
        d_pre_h_pi = d_h_pi * (1.0 - h_pi * h_pi)
        g_w1_pi = obs_arr.T @ d_pre_h_pi
        g_b1_pi = np.sum(d_pre_h_pi, axis=0)

        # Critic MSE loss & gradient
        v_pred, h_v = _critic_forward(obs_arr)
        v_err = v_pred - ret_arr
        value_loss = float(0.5 * np.mean(v_err * v_err))
        d_v = (v_err / n_samples)[:, None]
        g_w2_v = h_v.T @ d_v
        g_b2_v = np.sum(d_v, axis=0)
        d_h_v = d_v @ w2_v.T
        d_pre_h_v = d_h_v * (1.0 - h_v * h_v)
        g_w1_v = obs_arr.T @ d_pre_h_v
        g_b1_v = np.sum(d_pre_h_v, axis=0)

        grads = [g_w1_pi, g_b1_pi, g_w2_pi, g_b2_pi, d_log_std, g_w1_v, g_b1_v, g_w2_v, g_b2_v]
        grad_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
        clip_scale = min(1.0, 0.5 / max(grad_norm, 1e-8))

        w1_pi -= lr * clip_scale * g_w1_pi
        b1_pi -= lr * clip_scale * g_b1_pi
        w2_pi -= lr * clip_scale * g_w2_pi
        b2_pi -= lr * clip_scale * g_b2_pi
        log_std = np.clip(log_std - lr * clip_scale * d_log_std, -2.5, 0.5)

        w1_v -= lr * clip_scale * g_w1_v
        b1_v -= lr * clip_scale * g_b1_v
        w2_v -= lr * clip_scale * g_w2_v
        b2_v -= lr * clip_scale * g_b2_v

    weights_all = [w1_pi, b1_pi, w2_pi, b2_pi, log_std, w1_v, b1_v, w2_v, b2_v]
    weights_finite = all(bool(np.all(np.isfinite(w))) for w in weights_all)
    weights_changed = bool(np.any(w2_pi != w2_pi_before))

    return {
        "episodes": int(episodes),
        "total_steps": int(total_steps),
        "samples": int(n_samples),
        "episode_returns": episode_returns,
        "mean_episode_return": float(np.mean(episode_returns)),
        "policy_loss": float(policy_loss),
        "value_loss": float(value_loss),
        "approx_kl": float(approx_kl),
        "weights_finite": weights_finite,
        "weights_changed": weights_changed,
    }


__all__ = [
    "ACT_DIM",
    "OBS_DIM",
    "CuasParallelEnv",
    "run_ppo_smoke",
]
