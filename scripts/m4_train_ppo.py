"""M4: time-boxed CPU PPO (Stable-Baselines3) for Red local evasion on the Tier-3 *Dev* orders.

    .venv/bin/python scripts/m4_train_ppo.py --minutes 20 --workers 8 --out runs/m4/ppo

Writes learning_curve.csv (per finished training episode: wall time, timesteps, red_score, team return), the
model zip, and train.json.  Evaluation is a separate step (scripts/m4_eval_evasion.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from cuas_sim.rl.pettingzoo_env import EvasionParallelEnv
from cuas_sim.rl.vec import PZSharedVecEnv

REWARD_MODE = "credited"


def make_env():
    return EvasionParallelEnv(tier=3, kind="dev", seed_base=50_000, reward_mode=REWARD_MODE)


class TimeBox(BaseCallback):
    def __init__(self, minutes: float, out: Path, venv: PZSharedVecEnv):
        super().__init__()
        self.deadline = time.time() + minutes * 60
        self.t0 = time.time()
        self.out = out
        self.venv = venv
        self.n_logged = 0
        self.f = (out / "learning_curve.csv").open("w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(
            ["wall_s", "timesteps", "episode", "order", "red_score", "dal", "red_alive", "team_return"]
        )

    def _on_step(self) -> bool:
        log = self.venv.episode_log
        while self.n_logged < len(log):
            e = log[self.n_logged]
            self.w.writerow(
                [
                    round(time.time() - self.t0, 1),
                    self.num_timesteps,
                    self.n_logged,
                    e["order"],
                    e["red_score"],
                    e["dal"],
                    e["red_alive"],
                    round(e["team_return"], 4),
                ]
            )
            self.n_logged += 1
        self.f.flush()
        return time.time() < self.deadline

    def _on_rollout_end(self) -> None:
        log = self.venv.episode_log[-40:]
        if log:
            print(
                f"[ppo] t={time.time() - self.t0:6.0f}s steps={self.num_timesteps} "
                f"eps={len(self.venv.episode_log)} "
                f"red_score(last40)={np.mean([e['red_score'] for e in log]):.3f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/m4/ppo")
    ap.add_argument("--reward-mode", default="credited", choices=["credited", "shared"])
    a = ap.parse_args()
    global REWARD_MODE
    REWARD_MODE = a.reward_mode
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    venv = PZSharedVecEnv(make_env, a.workers, seed=1000 * a.seed + 1)
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=128,
        batch_size=1024,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=a.seed,
        policy_kwargs={"net_arch": [64, 64], "log_std_init": -0.7},
        device="cpu",
        verbose=0,
    )
    cb = TimeBox(a.minutes, out, venv)
    t0 = time.time()
    model.learn(total_timesteps=10**9, callback=cb)
    wall = time.time() - t0
    model.save(out / "ppo_evasion")
    json.dump(
        {
            "wall_s": wall,
            "timesteps": int(model.num_timesteps),
            "episodes": len(venv.episode_log),
            "workers": a.workers,
            "slots": venv.num_envs,
            "algo": "SB3 PPO (parameter-shared MLP 64x64)",
            "hyper": {
                "n_steps": 128,
                "batch_size": 1024,
                "n_epochs": 5,
                "lr": 3e-4,
                "gamma": 0.995,
                "gae_lambda": 0.95,
                "log_std_init": -0.7,
            },
            "train_suite": "tier3_dev (3 Blue orders, seeds 50000+)",
            "decision_hz": 5,
            "reward_mode": a.reward_mode,
        },
        (out / "train.json").open("w"),
        indent=2,
    )
    venv.close()
    print(f"[ppo] done {wall:.0f}s, {model.num_timesteps} steps, {len(venv.episode_log)} episodes")


if __name__ == "__main__":
    main()
