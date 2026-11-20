"""Pure-NumPy OpenAI-ES curriculum trainer + 4-way ablation for modular per-role MLPs.

Stage 1 trains the STRIKE net; stage 2 jointly refines STRIKE + DECOY + ISR commander.
Training-time fitness uses privileged world state (offline only); policies never see it.

Usage: .venv/bin/python -m cuas_sim.rl.train_marl [--gens1 8] [--gens2 8] [--pop 16]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cuas_sim.command.encoding import EGO_OBS_DIM, ISR_CMD_DIM, RED_ACT_DIM
from cuas_sim.command.schemas import Scenario
from cuas_sim.core.engine import Engine
from cuas_sim.core.scenario import compile_scenario
from cuas_sim.policies.mlp_policy import ROLE_DECOY, ROLE_ISR, ROLE_STRIKE, NumpyMlp

REPO = Path(__file__).resolve().parents[3]
SCENARIO = REPO / "scenarios" / "m4_modular_marl.yaml"
MODELS = REPO / "models" / "marl"
HIDDEN = 32
ROLES = {"strike": ROLE_STRIKE, "decoy": ROLE_DECOY, "isr": ROLE_ISR}
OUT_DIMS = {"strike": RED_ACT_DIM, "decoy": RED_ACT_DIM, "isr": RED_ACT_DIM + ISR_CMD_DIM}
HELD_OUT_SEEDS = (1001, 1002, 1003, 1004, 1005)

_ENGINES: dict[str, Engine] = {}


def _shapes(name: str) -> list[tuple[int, ...]]:
    o = OUT_DIMS[name]
    return [(EGO_OBS_DIM, HIDDEN), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (HIDDEN, o), (o,)]


def _unflat(name: str, vec: np.ndarray) -> NumpyMlp:
    parts, i = [], 0
    for sh in _shapes(name):
        n = int(np.prod(sh))
        parts.append(vec[i : i + n].reshape(sh).copy())
        i += n
    return NumpyMlp(*parts)


def _flat(net: NumpyMlp) -> np.ndarray:
    return np.concatenate([a.ravel() for a in (net.W1, net.b1, net.W2, net.b2, net.W3, net.b3)])


def _engine(variant: str) -> Engine:
    eng = _ENGINES.get(variant)
    if eng is None:
        sc = Scenario.from_yaml(SCENARIO)
        if variant == "doctrine":
            for g in sc.red.groups:
                g.policy = "red.isr_orbit" if g.role == "ISR" else "red.waypoint_strike"
        eng = Engine(compile_scenario(sc))
        _ENGINES[variant] = eng
    return eng


def rollout(task: dict[str, Any]) -> dict[str, float]:
    """One episode. task: variant, seed, nets{name: flat vec|None}, jam_isr."""
    eng = _engine(task["variant"])
    eng.reset(int(task["seed"]))
    nets = {k: _unflat(k, v) if v is not None else None for k, v in task["nets"].items()}
    stage = next(s for s in eng.stages if getattr(s, "name", "") == "policies")
    for _, pol in stage._red_policies:
        if not hasattr(pol, "_nets"):
            continue
        pol.__dict__.pop("step", None)  # drop any jam wrapper from a previous episode
        pol.role_weights = {}
        pol.weights_path = None
        for k, net in nets.items():
            if net is not None:
                pol._nets[ROLES[k]] = net
            else:  # untrained random MLP
                pol._nets.pop(ROLES[k], None)
        if task.get("jam_isr"):
            orig = pol.step

            def jam(obs, intent, _o=orig, **kw):  # type: ignore[no-untyped-def]
                import dataclasses

                obs = dataclasses.replace(obs, comms_linked=np.zeros_like(obs.comms_linked))
                return _o(obs, intent, **kw)

            pol.step = jam
    st = eng.state
    comp = eng.compiled
    strikers = [e.slot for e in comp.entities if getattr(e.role, "name", str(e.role)) == "STRIKE"]
    sites = list(comp.blue_site_slots)
    site_xy = [st.pos[s].copy() for s in sites]
    best = {s: 1e9 for s in strikers}
    tick = 0
    while not eng.step():
        tick += 1
        if tick % 5 == 0:
            for s in strikers:
                if st.alive[s]:
                    d = min(float(np.linalg.norm(st.pos[s] - p)) for p in site_xy)
                    best[s] = min(best[s], d)
    m = eng._compute_outcome_metrics()
    dal = float(m["dal_value_destroyed"])
    mind = float(np.mean([min(b, 4000.0) for b in best.values()])) if best else 4000.0
    alive = float(np.mean([bool(st.alive[s]) for s in strikers])) if strikers else 0.0
    fit = 6.0 * dal + 0.5 * (1.0 - mind / 3000.0) + 1.5 * math.exp(-mind / 60.0) + 0.2 * alive
    return {"fit": fit, "dal": dal, "min_d": mind, "alive": alive, "p_pen": float(m["p_penetrate"])}


def _map(pool: ProcessPoolExecutor, tasks: list[dict[str, Any]]) -> list[dict[str, float]]:
    return list(pool.map(rollout, tasks))


def es_stage(
    pool: ProcessPoolExecutor,
    theta: dict[str, np.ndarray],
    train: tuple[str, ...],
    gens: int,
    pop: int,
    sigma: float,
    lr: float,
    rng: np.random.Generator,
    seed0: int,
    log: Callable[[str], None],
) -> None:
    sizes = {k: theta[k].size for k in train}
    for g in range(gens):
        eps = rng.standard_normal((pop // 2, sum(sizes.values())))
        eps = np.concatenate([eps, -eps])
        seeds = [seed0 + 7 * g, seed0 + 7 * g + 1]
        tasks = []
        for e in eps:
            nets: dict[str, Any] = {k: theta[k].copy() for k in theta}
            i = 0
            for k in train:
                nets[k] = theta[k] + sigma * e[i : i + sizes[k]]
                i += sizes[k]
            for s in seeds:
                tasks.append({"variant": "modular", "seed": s, "nets": nets})
        res = _map(pool, tasks)
        fits = np.array(
            [np.mean([r["fit"] for r in res[i * 2 : i * 2 + 2]]) for i in range(len(eps))]
        )
        ranks = fits.argsort().argsort() / (len(fits) - 1) - 0.5
        grad = (ranks[:, None] * eps).sum(0) / (len(eps) * sigma)
        i = 0
        for k in train:
            theta[k] = theta[k] + lr * grad[i : i + sizes[k]]
            i += sizes[k]
        log(f"  gen {g + 1}/{gens} fit mean={fits.mean():.3f} max={fits.max():.3f}")


def evaluate(pool: ProcessPoolExecutor, theta: dict[str, np.ndarray]) -> dict[str, Any]:
    arms: dict[str, dict[str, Any]] = {
        "a_untrained_random_mlp": {"variant": "modular", "nets": dict.fromkeys(theta)},
        "b_doctrine_waypoint_strike": {"variant": "doctrine", "nets": {}},
        "c_trained_isr_jammed": {"variant": "modular", "nets": theta, "jam_isr": True},
        "d_trained_live_isr_commander": {"variant": "modular", "nets": theta},
    }
    out: dict[str, Any] = {}
    for name, cfg in arms.items():
        res = _map(pool, [{**cfg, "seed": s} for s in HELD_OUT_SEEDS])
        out[name] = {
            k: float(np.mean([r[k] for r in res]))
            for k in ("dal", "p_pen", "min_d", "alive", "fit")
        }
        out[name]["dal_per_seed"] = [round(r["dal"], 3) for r in res]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens1", type=int, default=8)
    ap.add_argument("--gens2", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=MODELS)
    ap.add_argument("--resume", action="store_true", help="warm-start from --out weights")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    rng = np.random.default_rng(args.seed)
    theta = {
        k: _flat(NumpyMlp.random_init(EGO_OBS_DIM, OUT_DIMS[k], HIDDEN, seed=args.seed + ROLES[k]))
        for k in ROLES
    }
    files = {"strike": "strike_mlp.npz", "decoy": "decoy_mlp.npz", "isr": "isr_commander_mlp.npz"}
    if args.resume:
        for k, f in files.items():
            theta[k] = _flat(NumpyMlp.load_npz(args.out / f))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        log("stage 1: STRIKE")
        es_stage(pool, theta, ("strike",), args.gens1, args.pop, args.sigma, args.lr, rng, 100, log)
        log("stage 2: STRIKE+DECOY+ISR")
        es_stage(
            pool,
            theta,
            ("strike", "decoy", "isr"),
            args.gens2,
            args.pop,
            args.sigma,
            args.lr,
            rng,
            500,
            log,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        files = {
            "strike": "strike_mlp.npz",
            "decoy": "decoy_mlp.npz",
            "isr": "isr_commander_mlp.npz",
        }
        for k, f in files.items():
            _unflat(k, theta[k]).save_npz(args.out / f)
        ablation = evaluate(pool, theta)
    ablation["train_seconds"] = round(time.time() - t0, 1)
    (args.out / "ablation.json").write_text(json.dumps(ablation, indent=2))
    for k, v in ablation.items():
        log(f"{k}: {v}")
    assert math.isfinite(sum(float(np.sum(v)) for v in theta.values()))


if __name__ == "__main__":
    main()
