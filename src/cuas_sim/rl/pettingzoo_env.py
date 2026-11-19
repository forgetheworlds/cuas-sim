"""PettingZoo ``ParallelEnv`` for Red local evasion (SPEC §12 Milestone 4).

Agents = the Red strike platforms of a gauntlet plan (default: the M2 champion on the Tier-3 *Dev* orders).
Each
agent step = ``decision_ticks`` physics ticks (default 10 = 0.2 s at 50 Hz).  The engine's scripted mission
policy +
Red terminal seeker still produce each platform's intent; the agent's action is applied on top of it through
the
engine ``intent_hook`` *only while a MAWS / RWR threat warning is active* (``rl/evasion.py``).

Truth isolation: observations are built by ``rl/evasion.build_obs`` from ownship nav state, map AGL, the intel
aim
point, the platform's own terminal-seeker commitment flag and the noisy ``rl/sensors.py`` threat reports.  No
truth
position/velocity of any other entity enters an observation.

Reward (per agent, aligned with ``io.metrics.red_score``): the DAL value destroyed in a decision step,
Delta(sum_DAL w*(1-hp)), is credited to the agent(s) whose warhead detonated in that step (shared equally by
all live
agents only if no Red detonation explains it); +0.25/n_strike on first reaching the terminal envelope; -0.25
if
killed by SHORAD/interceptor; -0.10 on CFIT outside a committed dive.  (``reward_mode="shared"`` restores the
first-run variant that gave the DAL term to every agent -- see runs/m4/REPORT.md: it taught agents to flee.)
"""

from __future__ import annotations

import functools
from pathlib import Path

import gymnasium
import numpy as np
import yaml
from pettingzoo import ParallelEnv

from cuas_sim.core.engine import SimEngine
from cuas_sim.core.enums import PlatformType, Role, Team
from cuas_sim.rl.evasion import ACT_DIM, OBS_DIM, apply_action, build_obs, scripted_action, threat_active
from cuas_sim.rl.sensors import threat_reports

REPO = Path(__file__).resolve().parents[3]
CHAMPION = REPO / "runs/m2_gauntlet/champion_plan.yaml"
FALLBACK_PLAN = REPO / "scenarios/candidates/gen06_add_fpv_quad_launcher.yaml"


def load_champion_red() -> dict:
    """The M2 champion RedStrikePlan (tuned params bound).  Falls back to the gen06 candidate with default
    params."""
    if CHAMPION.exists():
        return yaml.safe_load(CHAMPION.read_text())["red"]
    from cuas_sim.red_team.runner import bind_params, default_params, load_candidate

    cand = load_candidate(FALLBACK_PLAN)
    return bind_params(cand["red"], default_params(cand))


class EvasionParallelEnv(ParallelEnv):
    metadata = {"name": "cuas_red_evasion_v0", "render_modes": []}

    def __init__(
        self,
        tier: int = 3,
        kind: str = "dev",
        red_plan: dict | None = None,
        seed_base: int = 50_000,
        decision_ticks: int = 10,
        duration_s: float | None = None,
        controller: str = "agent",
        order_index: int | None = None,
        reward_mode: str = "credited",
    ):
        from cuas_sim.red_team.runner import load_suite

        self.suite = load_suite(tier, kind)
        if duration_s is not None:
            self.suite = {**self.suite, "duration_s": float(duration_s)}
        self.red_plan = red_plan or load_champion_red()
        self.names = [p["name"] for p in self.red_plan["platforms"]]
        self.possible_agents = list(self.names)
        self.agents: list[str] = []
        self.seed_base = int(seed_base)
        self.k = int(decision_ticks)
        self.controller = controller  # "agent" (use actions) | "scripted" | "none" (ignore actions)
        self.order_index = order_index
        self.reward_mode = reward_mode
        self._ep = 0
        self.eng: SimEngine | None = None
        self._np_random = np.random.default_rng(0)
        self._last_obs: dict = {}
        self._actions: dict = {}

    # ---- spaces
    # ------------------------------------------------------------------------------------------------
    @functools.cache  # noqa: B019
    def observation_space(self, agent):
        return gymnasium.spaces.Box(-5.0, 5.0, (OBS_DIM,), np.float32)

    @functools.cache  # noqa: B019
    def action_space(self, agent):
        return gymnasium.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

    # ---- helpers
    # -----------------------------------------------------------------------------------------------
    def _dal_value(self) -> float:
        st = self.eng.state
        m = st.allocated & (st.team == Team.BLUE) & (st.dal_weight > 0)
        return float(np.sum(st.dal_weight[m] * (1.0 - np.clip(st.hp[m], 0, 1))))

    def _committed(self, slot: int) -> bool:
        return slot in self.eng.red_terminal.committed

    def _observe(self) -> dict[str, np.ndarray]:
        st = self.eng.state
        slots = [self.slot[a] for a in self.agents]
        reps = threat_reports(self.eng, slots)
        obs = {}
        T = max(self.eng.cfg.duration_s, 1.0)
        for a in self.agents:
            s = self.slot[a]
            npos, nvel = st.nav_pos[s], st.nav_vel[s]
            agl = float(npos[2] - self.eng.terrain.elevation(npos[0], npos[1]))
            aim = getattr(self.eng.policies.get(s), "aim_xy", (npos[0], npos[1]))
            obs[a] = build_obs(
                npos,
                nvel,
                agl,
                aim,
                reps[s],
                st.platform_type[s] == PlatformType.QUAD,
                float(st.t) / T,
                self._committed(s),
            )
        self._last_obs = obs
        return obs

    def _hook(self, eng, intents) -> None:
        for a, act in self._actions.items():
            s = self.slot.get(a)
            if s is None or s not in intents or not eng.state.alive[s]:
                continue
            o = self._last_obs.get(a)
            if o is None or not threat_active(o):
                continue
            intents[s] = apply_action(
                intents[s], act, eng.state.platform_type[s] == PlatformType.QUAD, self._committed(s)
            )

    # ---- PettingZoo API
    # ----------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        from cuas_sim.red_team.runner import build_scenario

        options = options or {}
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            self._ep = 0
            self._seed = int(seed)
        orders = self.suite["blue_orders"]
        if "order_index" in options:
            oi = int(options["order_index"])
        elif self.order_index is not None:
            oi = int(self.order_index)
        else:
            oi = int(self._np_random.integers(len(orders)))
        base = self.seed_base + 7919 * int(getattr(self, "_seed", 0))
        ep_seed = int(options.get("episode_seed", base + self._ep))
        self._ep += 1
        cfg = build_scenario(self.suite, orders[oi], self.red_plan, ep_seed)
        self.eng = SimEngine(cfg)
        self.eng.intent_hook = self._hook
        st = self.eng.state
        red = [int(i) for i in np.flatnonzero(st.allocated & (st.team == Team.RED))]
        self.slot = dict(zip(self.names, red))
        self.agents = [a for a in self.possible_agents if st.alive[self.slot[a]]]
        self.n_strike = max(1, sum(int(st.role[self.slot[a]] == Role.STRIKE) for a in self.agents))
        self._actions = {}
        self._dal0 = self._dal_value()
        self._events_seen = 0
        self._envelope: set[int] = set()
        self._quiet = 0
        self.episode_info = {"order": orders[oi].get("name"), "seed": ep_seed}
        obs = self._observe()
        return obs, {a: {} for a in self.agents}

    def step(self, actions: dict):
        if self.controller == "agent":
            self._actions = {
                a: np.asarray(actions.get(a, np.zeros(ACT_DIM)), np.float32) for a in self.agents
            }
        elif self.controller == "scripted":
            t = float(self.eng.state.t)
            self._actions = {a: scripted_action(self._last_obs[a], t) for a in self.agents}
        else:
            self._actions = {}
        st = self.eng.state
        n_total = int(round(self.eng.cfg.duration_s / self.eng.cfg.dt))
        red_air = st.allocated & (st.team == Team.RED)
        for _ in range(self.k):
            if st.step_idx >= n_total:
                break
            self.eng.step()
            self._quiet = 0 if np.any(st.alive & red_air) else self._quiet + 1
        dal = self._dal_value()
        shared = dal - self._dal0
        self._dal0 = dal
        slot2agent = {self.slot[a]: a for a in self.agents}
        new_events = self.eng.events[self._events_seen :]
        strikers = {
            slot2agent[e["entity_id"]]
            for e in new_events
            if e.get("type") == "WARHEAD_DETONATION" and e.get("entity_id") in slot2agent
        }
        if self.reward_mode == "shared" or not strikers:
            rew = {a: float(shared) for a in self.agents}
        else:
            rew = {a: (float(shared) / len(strikers) if a in strikers else 0.0) for a in self.agents}
        diving = set(self.eng.red_terminal.committed)
        for e in new_events:
            a = slot2agent.get(e.get("entity_id"))
            if a is None:
                continue
            typ = e.get("type")
            blue_kill = (typ == "SHORAD_BURST" and "pk" in e) or (
                typ in ("PROX_DETONATE", "DIRECT_IMPACT")
                and "damage" not in e
                and e.get("killed", typ == "DIRECT_IMPACT")
            )
            if typ == "TERMINAL_ENVELOPE" and e["entity_id"] not in self._envelope:
                self._envelope.add(e["entity_id"])
                rew[a] += 0.25 / self.n_strike
            elif blue_kill and not st.alive[e["entity_id"]]:
                rew[a] -= 0.25
            elif typ == "CFIT" and e["entity_id"] not in diving:
                rew[a] -= 0.10
        self._events_seen = len(self.eng.events)
        time_up = st.step_idx >= n_total or self._quiet >= int(round(2.0 / self.eng.cfg.dt))
        terms = {a: bool(not st.alive[self.slot[a]]) for a in self.agents}
        truncs = {a: bool(time_up and not terms[a]) for a in self.agents}
        obs = self._observe()
        infos = {a: {} for a in self.agents}
        self.agents = [a for a in self.agents if not (terms[a] or truncs[a])]
        return obs, rew, terms, truncs, infos

    def episode_metrics(self) -> dict:
        from cuas_sim.io.metrics import episode_moes, red_score

        m = episode_moes(self.eng.state, self.eng.events, self.eng.cfg)
        m["red_score"] = red_score(m)
        return m

    def close(self):
        self.eng = None


def parallel_env(**kw) -> EvasionParallelEnv:
    return EvasionParallelEnv(**kw)
