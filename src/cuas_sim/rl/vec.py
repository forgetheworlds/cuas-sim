"""Parameter-sharing multi-process VecEnv adapter: PettingZoo ParallelEnv -> Stable-Baselines3 VecEnv.

Every (worker env, agent) pair is one VecEnv slot, so a single shared policy controls every Red platform
(parameter sharing).  Dead agents are padded with zero observations and zero reward until their env resets
("black death", as in SuperSuit).  Worker ``info`` carries ``episode_metrics`` (red_score etc.) at env reset.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def _worker(remote, make_env, seed):
    env = make_env()
    ep = 0
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    ep_rew = 0.0
    ep_len = 0

    def full_obs(o):
        return np.stack([o.get(a, np.zeros(obs_dim, np.float32)) for a in agents]).astype(np.float32)

    obs, _ = env.reset(seed=seed)
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send(full_obs(obs))
        elif cmd == "step":
            live = list(env.agents)
            o, r, te, tr, _ = env.step({a: data[k] for k, a in enumerate(agents) if a in live})
            rew = np.array([r.get(a, 0.0) for a in agents], np.float32)
            ep_rew += float(rew.sum())
            ep_len += 1
            dones = np.zeros(len(agents), bool)
            infos = [{} for _ in agents]
            for k, a in enumerate(agents):
                if a in live and (te.get(a) or tr.get(a)):
                    dones[k] = True
                    infos[k]["terminal_observation"] = o[a].astype(np.float32)
                    infos[k]["TimeLimit.truncated"] = bool(tr.get(a) and not te.get(a))
            if not env.agents:  # env finished: close every remaining (padded) slot and reset
                m = env.episode_metrics()
                info_ep = {
                    "red_score": m["red_score"],
                    "dal": m["dal_value_destroyed"],
                    "red_alive": m["red_alive"],
                    "order": env.episode_info["order"],
                    "team_return": ep_rew,
                    "len": ep_len,
                }
                for k, _a in enumerate(agents):
                    if not dones[k]:
                        dones[k] = True
                        infos[k]["terminal_observation"] = np.zeros(obs_dim, np.float32)
                        infos[k]["TimeLimit.truncated"] = False
                infos[0]["episode_metrics"] = info_ep
                ep += 1
                ep_rew, ep_len = 0.0, 0
                o, _ = env.reset()
            obs = o
            remote.send((full_obs(o), rew, dones, infos))
        elif cmd == "close":
            remote.close()
            break


class PZSharedVecEnv(VecEnv):
    def __init__(self, make_env, n_workers: int, seed: int = 0):
        probe = make_env()
        self.agents = list(probe.possible_agents)
        self.n_ag = len(self.agents)
        obs_space = probe.observation_space(self.agents[0])
        act_space = probe.action_space(self.agents[0])
        probe.close()
        ctx = mp.get_context("fork")
        self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, make_env, seed + w), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)
        self.n_workers = n_workers
        super().__init__(n_workers * self.n_ag, obs_space, act_space)
        self.episode_log: list[dict] = []

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step_async(self, actions):
        acts = np.asarray(actions).reshape(self.n_workers, self.n_ag, -1)
        for r, a in zip(self.remotes, acts):
            r.send(("step", a))

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for r in self.remotes:
            o, rw, d, inf = r.recv()
            obs.append(o)
            rews.append(rw)
            dones.append(d)
            infos.extend(inf)
            if "episode_metrics" in inf[0]:
                self.episode_log.append(inf[0]["episode_metrics"])
        return np.concatenate(obs), np.concatenate(rews), np.concatenate(dones), infos

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
