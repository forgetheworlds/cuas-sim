"""M4: CRN paired evaluation of local-evasion controllers on the sealed Tier-3 Held-Out orders.

    .venv/bin/python scripts/m4_eval_evasion.py --model runs/m4/ppo/ppo_evasion.zip --seeds 20 --out
    runs/m4/ppo

Controllers: none (scripted mission only), scripted (doctrine beam/weave reflex), ppo (deterministic mean
action).
Every controller flies the identical (order, seed) grid => Common Random Numbers; paired-difference 95% t-CIs.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cuas_sim.io.metrics import mean_ci, paired_diff_ci
from cuas_sim.red_team.runner import _HELDOUT_SEED_BASE, load_suite

_MODEL = None


def _run(payload):
    ctl, oi, seed, model_path, kind = payload
    global _MODEL
    import torch

    from cuas_sim.rl.pettingzoo_env import EvasionParallelEnv

    torch.set_num_threads(1)
    env = EvasionParallelEnv(tier=3, kind=kind, controller="agent" if ctl == "ppo" else ctl)
    if ctl == "ppo" and _MODEL is None:
        from stable_baselines3 import PPO

        _MODEL = PPO.load(model_path, device="cpu")
    obs, _ = env.reset(options={"order_index": oi, "episode_seed": seed})
    n_threat = n_steps = 0
    while env.agents:
        acts = {}
        if ctl == "ppo":
            keys = list(obs)
            a, _ = _MODEL.predict(np.stack([obs[k] for k in keys]), deterministic=True)
            acts = dict(zip(keys, a))
        for o in obs.values():
            n_steps += 1
            n_threat += int(o[8] > 0.5 or o[14] > 0.5)
        obs, *_ = env.step(acts or {k: np.zeros(2, np.float32) for k in env.agents})
    m = env.episode_metrics()
    lb = m["loss_breakdown"]
    return {
        "ctl": ctl,
        "order": env.episode_info["order"],
        "seed": seed,
        "red_score": m["red_score"],
        "dal": m["dal_value_destroyed"],
        "survival": m["red_alive"] / len(env.possible_agents),
        "leak": m["strike_leak_frac"],
        "killed_by_blue": lb["SHORAD"] + lb["INTERCEPTOR"],
        "cfit": lb["CFIT"],
        "threat_frac": n_threat / max(n_steps, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/m4/ppo/ppo_evasion.zip")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-offset", type=int, default=5000)  # distinct from the M2 held-out promotion seeds
    ap.add_argument("--out", default="runs/m4/ppo")
    ap.add_argument("--kind", default="heldout", choices=["heldout", "dev"])
    a = ap.parse_args()
    ctls = ["none", "scripted", "ppo"]
    n_orders = len(load_suite(3, a.kind)["blue_orders"])  # Dev has 3 orders, Held-Out 4
    grid = [
        (oi, _HELDOUT_SEED_BASE + a.seed_offset + 1000 * oi + s)
        for oi in range(n_orders)
        for s in range(a.seeds)
    ]
    payloads = [(c, oi, s, a.model, a.kind) for c in ctls for oi, s in grid]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_run, payloads, chunksize=2))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_rows_{a.kind}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    by = {c: sorted([r for r in rows if r["ctl"] == c], key=lambda r: (r["order"], r["seed"])) for c in ctls}
    res = {"n_pairs": len(grid), "suite": f"tier3_{a.kind} ({n_orders} orders)", "metrics": {}, "paired": {}}
    for k in ["red_score", "dal", "survival", "leak", "killed_by_blue", "cfit", "threat_frac"]:
        res["metrics"][k] = {c: list(mean_ci([r[k] for r in by[c]])) for c in ctls}
        res["paired"][k] = {
            f"{x}-{y}": list(paired_diff_ci([r[k] for r in by[x]], [r[k] for r in by[y]]))
            for x, y in (("ppo", "scripted"), ("scripted", "none"), ("ppo", "none"))
        }
    (out / f"eval_{a.kind}.json").write_text(json.dumps(res, indent=2))
    for k in ["red_score", "survival", "dal", "killed_by_blue"]:
        print(
            k,
            {c: round(v[0], 3) for c, v in res["metrics"][k].items()},
            {p: [round(x, 3) for x in v] for p, v in res["paired"][k].items()},
        )


if __name__ == "__main__":
    main()
