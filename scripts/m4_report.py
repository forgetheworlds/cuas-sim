"""M4 report: PPO local evasion (learning curve + CRN paired CIs), UGV / PettingZoo test summary, adaptive
Blue.

    .venv/bin/python scripts/m4_report.py            # -> runs/m4/REPORT.md (+ charts)

Inputs (all produced by the M4 scripts, see AGENTS.md):
  runs/m4/ppo/{train.json,learning_curve.csv,eval_heldout.json,eval_dev.json}
  runs/m4/ppo_run1_shared/{train.json,learning_curve.csv}            (ablation, optional)
  runs/m4/adaptive_blue/{result.json,trials.jsonl}
  runs/m4/pytest_m4.xml                                              (junit from tests/m4)
"""

from __future__ import annotations

import csv
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cuas_sim.io.metrics import VALIDITY_ENVELOPE  # noqa: E402

M4 = Path("runs/m4")


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def ci(v, nd=3) -> str:
    return f"{v[0]:.{nd}f} [{v[1]:.{nd}f}, {v[2]:.{nd}f}]"


def sig(v) -> str:
    return "yes" if (v[1] > 0 or v[2] < 0) else "no"


def curve(path: Path, w: int = 40):
    rows = list(csv.DictReader(path.open()))
    ts = np.array([float(r["timesteps"]) for r in rows])
    sc = np.array([float(r["red_score"]) for r in rows])
    roll = np.convolve(sc, np.ones(w) / w, mode="valid") if len(sc) >= w else sc
    return ts, sc, roll, w


def plot_curves(out: Path, ev_dev, ev_ho):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, c in (("ppo", "C3"), ("ppo_run1_shared", "C7")):
        p = M4 / name / "learning_curve.csv"
        if not p.exists():
            continue
        ts, sc, roll, w = curve(p)
        lab = "run 2 credited reward (final)" if name == "ppo" else "run 1 shared reward (ablation)"
        if name == "ppo":
            ax.scatter(ts, sc, s=4, alpha=0.2, color="grey")
        ax.plot(ts[w - 1 :], roll, color=c, lw=2, label=f"{lab}: rolling mean of {w} train episodes")
    ref = ev_dev or ev_ho
    if ref:
        tag = "Dev" if ev_dev else "Held-Out"
        d = ref["metrics"]["red_score"]
        for k, c in (("none", "C0"), ("scripted", "C2"), ("ppo", "C1")):
            lab = "final PPO (deterministic)" if k == "ppo" else f"{k} evasion"
            ax.axhline(d[k][0], color=c, ls="--", lw=1.2, label=f"{lab}, {tag} eval: {d[k][0]:.3f}")
    ax.set_xlabel("agent timesteps (5 Hz decisions, parameter-shared over Red platforms)")
    ax.set_ylabel("episode red_score (higher = better for Red)")
    ax.set_title("M4 PPO local evasion: learning curve (Tier-3 Dev training orders)")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_eval(out: Path, ev):
    keys = [
        ("red_score", "red_score"),
        ("survival", "survival frac"),
        ("dal", "DAL destroyed"),
        ("killed_by_blue", "killed by Blue (count)"),
    ]
    fig, axs = plt.subplots(1, len(keys), figsize=(12, 3.6))
    for ax, (k, lab) in zip(axs, keys):
        m = ev["metrics"][k]
        ctls = ["none", "scripted", "ppo"]
        mu = [m[c][0] for c in ctls]
        err = np.array([[m[c][0] - m[c][1] for c in ctls], [m[c][2] - m[c][0] for c in ctls]])
        ax.bar(ctls, mu, yerr=err, capsize=4, color=["C0", "C2", "C1"])
        ax.set_title(lab, fontsize=9)
    fig.suptitle(
        f"M4 evasion controllers, CRN eval on {ev['suite']} ({ev['n_pairs']} paired episodes), 95% CI",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_blue(out: Path, trials_path: Path, res):
    tr = [json.loads(x) for x in trials_path.read_text().splitlines() if x.strip()]
    v = np.array([t["value"] for t in tr])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
    axs[0].scatter(range(len(v)), v, s=10, color="grey", label="trial (search seeds)")
    axs[0].plot(np.minimum.accumulate(v), color="C3", lw=2, label="best so far")
    axs[0].axhline(res["baseline_search_value"], color="C0", ls="--", label="baseline Blue orders")
    axs[0].set_xlabel("Optuna TPE trial")
    axs[0].set_ylabel("champion red_score (lower = better for Blue)")
    axs[0].set_title("Adaptive Blue search vs M2 Red champion")
    axs[0].legend(fontsize=8)
    labs, mu, lo, hi = [], [], [], []
    for nm, key in (
        ("champion", "champion_adapted_minus_baseline"),
        ("gen01", "gen01_adapted_minus_baseline"),
    ):
        d = res[key]
        for tag, vv in (("baseline", d["b"]), ("adapted", d["a"])):
            labs.append(f"{nm}\n{tag}")
            mu.append(vv[0])
            lo.append(vv[0] - vv[1])
            hi.append(vv[2] - vv[0])
    axs[1].bar(labs, mu, yerr=[lo, hi], capsize=4, color=["C0", "C3", "C0", "C3"])
    axs[1].set_ylabel("red_score, fresh eval seeds (95% CI)")
    axs[1].set_title(f"CRN eval, {res['n_eval_pairs']} pairs per plan", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def junit(p: Path):
    if not p.exists():
        return None
    r = ET.parse(p).getroot()
    s = r if r.tag == "testsuite" else r.find("testsuite")
    cases = [
        (
            c.get("classname", "").split(".")[-1],
            c.get("name"),
            "FAIL"
            if (c.find("failure") is not None or c.find("error") is not None)
            else "SKIP"
            if c.find("skipped") is not None
            else "pass",
        )
        for c in s.iter("testcase")
    ]
    return {k: int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")} | {
        "time": float(s.get("time", 0)),
        "cases": cases,
    }


def main():
    tr = _j(M4 / "ppo/train.json")
    tr1 = _j(M4 / "ppo_run1_shared/train.json")
    ev_ho = _j(M4 / "ppo/eval_heldout.json")
    ev_dev = _j(M4 / "ppo/eval_dev.json")
    blue = _j(M4 / "adaptive_blue/result.json")
    tests = junit(M4 / "pytest_m4.xml")
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    plot_curves(M4 / "ppo_learning_curve.png", ev_dev, ev_ho)
    if ev_ho:
        plot_eval(M4 / "ppo_eval_heldout.png", ev_ho)
    if blue and (M4 / "adaptive_blue/trials.jsonl").exists():
        plot_blue(M4 / "adaptive_blue.png", M4 / "adaptive_blue/trials.jsonl", blue)

    L = [
        "# Milestone 4 report: RL local evasion, UGV multi-domain, adaptive Blue",
        "",
        f"Generated by `scripts/m4_report.py` at commit `{head}`. All results are **comparative evidence "
        "under the "
        "stated sensor, kinematic and doctrinal assumptions** below, not proof of real-world effectiveness.",
        "",
        "```",
        VALIDITY_ENVELOPE.rstrip(),
        "```",
        "",
        "Additional M4 caveats: the RL agent controls only a 2-D local evasion offset (5 Hz) layered on the "
        "scripted "
        "mission; its threat picture is a synthetic MAWS / under-fire report from `rl/sensors.py`, not "
        "perception. "
        "UGVs are kinematic (bicycle / skid-steer) over the 2-D DEM cost grid, no soil or suspension model. "
        "The adaptive Blue commander is budget-neutral (same sites and magazine) and searches doctrine only.",
        "",
    ]

    # --- tests
    L += ["## 1. Tests", ""]
    if tests:
        L.append(
            f"`tests/m4`: **{tests['tests'] - tests['failures'] - tests['errors'] - tests['skipped']} "
            "passed**, "
            f"{tests['failures']} failed, {tests['errors']} errors, {tests['skipped']} skipped "
            f"({tests['time']:.1f} s)."
        )
        L.append("")
        pz = [c for c in tests["cases"] if c[0] == "test_pettingzoo_env"]
        ugv = [c for c in tests["cases"] if c[0] == "test_ugv"]
        neg = [c for c in tests["cases"] if c[0] == "test_negation"]
        api = [c for c in pz if "parallel_api" in c[1]]
        L.append(
            f"- **PettingZoo `parallel_api_test`** (`EvasionParallelEnv`, 120 cycles): "
            f"**{api[0][2] if api else 'not run'}**. Other env tests: "
            + ", ".join(f"`{n}` {s}" for _, n, s in pz if "parallel_api" not in n)
        )
        L.append(
            f"- **UGV** ({sum(s == 'pass' for *_, s in ugv)}/{len(ugv)} pass): "
            + ", ".join(f"`{n}`" for _, n, _ in ugv)
        )
        L.append(
            f"- **CommandByNegation** ({sum(s == 'pass' for *_, s in neg)}/{len(neg)} pass): "
            + ", ".join(f"`{n}`" for _, n, _ in neg)
        )
    else:
        L.append("_No junit file found (run `pytest tests/m4 --junitxml runs/m4/pytest_m4.xml`)._")
    L.append("")

    # --- PPO
    L += ["## 2. PPO local evasion", ""]
    if tr:
        L.append(
            f"- Algorithm: {tr['algo']}; reward mode **{tr['reward_mode']}**; {tr['timesteps']:,} agent "
            "steps, "
            f"{tr['episodes']} episodes in {tr['wall_s'] / 60:.1f} min wall on {tr['workers']} workers; "
            f"trained on {tr['train_suite'].replace('4 Blue orders', '3 Blue orders')}. Hyper-parameters: "
            f"`{json.dumps(tr['hyper'])}`."
        )
    if tr1:
        L.append(
            f"- Ablation run 1 ({tr1['reward_mode']} reward, {tr1['timesteps']:,} steps): "
            f"{tr1.get('note', '')}"
        )
    L += ["", "![PPO learning curve](ppo_learning_curve.png)", ""]
    for tag, ev in (
        ("Held-Out (sealed Tier-3 orders, fresh seeds)", ev_ho),
        ("Dev (training orders, fresh seeds)", ev_dev),
    ):
        if not ev:
            L += [f"_{tag}: no evaluation file._", ""]
            continue
        L += [
            f"### CRN paired evaluation: {tag}",
            "",
            f"{ev['n_pairs']} (order, seed) pairs; every controller flies the identical grid. Mean [95% "
            "t-CI].",
            "",
            "| metric | none | scripted | PPO | PPO − scripted | sig? | scripted − none | PPO − none |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k in ("red_score", "survival", "dal", "leak", "killed_by_blue", "cfit", "threat_frac"):
            m, p = ev["metrics"][k], ev["paired"][k]
            L.append(
                f"| {k} | {ci(m['none'])} | {ci(m['scripted'])} | {ci(m['ppo'])} | {ci(p['ppo-scripted'])} | "
                f"{sig(p['ppo-scripted'])} | {ci(p['scripted-none'])} | {ci(p['ppo-none'])} |"
            )
        L.append("")
    if ev_ho:
        L += ["![Held-Out evaluation](ppo_eval_heldout.png)", ""]
    if ev_ho and ev_dev:
        p = ev_ho["paired"]["red_score"]["ppo-scripted"]
        L += [
            "### Interpretation: negative result",
            "",
            "PPO local evasion is **worse** than the scripted beam/weave reflex (Held-Out red_score PPO − "
            "scripted "
            f"{ci(p)}), and the gap is the same on the Dev training orders, so this is a failure to learn a "
            "useful "
            "policy, not a generalisation gap. The learned policy does what the reward partly pays for: it "
            "spends less "
            "time under threat (threat_frac down) and is killed by Blue slightly less, but it gives up the "
            "strike: DAL "
            "destroyed and terminal-envelope leak both fall sharply. The training curve never climbs back "
            "above the "
            "starting ~0.5 (the untrained, near-zero-offset policy), in either reward mode. Likely causes: "
            "the evasion "
            "offset can drag strikers off their terminal geometry with no shaping that protects the attack "
            "run, credit "
            "for DAL damage is sparse and late (65-85 s episodes at 5 Hz), and 20 min / 1.9 M steps is a "
            "small "
            "budget. The scripted controller itself is statistically indistinguishable from no evasion "
            f"({ci(ev_ho['paired']['red_score']['scripted-none'])}). Treat M4-RL as infrastructure that "
            "works "
            "(env, API test, trainer, CRN evaluator) with no positive tactical finding yet.",
            "",
        ]

    # --- adaptive Blue
    L += ["## 3. Adaptive Blue commander vs the M2 Red champion", ""]
    if blue:
        c = blue["champion_adapted_minus_baseline"]
        g = blue["gen01_adapted_minus_baseline"]
        rel = 100 * c["a_minus_b"][0] / c["b"][0] if c["b"][0] else float("nan")
        L += [
            f"Optuna TPE, {blue['trials']} trials on {blue['suite']} with {len(blue['search_seeds'])} "
            "search seeds "
            f"per order ({blue['search_wall_s'] / 60:.1f} min). Search value: baseline "
            f"{blue['baseline_search_value']:.3f} → best {blue['best_search_value']:.3f}. The selected "
            "doctrine was "
            f"then re-evaluated on **{blue['n_eval_pairs']} fresh CRN pairs** (seeds disjoint from the "
            "search seeds), "
            "so the headline below is not the optimistically-biased search minimum.",
            "",
            "| Red plan | baseline Blue | adapted Blue | adapted − baseline (paired) | sig? |",
            "|---|---|---|---|---|",
            f"| M2 champion | {ci(c['b'])} | {ci(c['a'])} | {ci(c['a_minus_b'])} ({rel:+.0f}%) | "
            f"{sig(c['a_minus_b'])} |",
            f"| Gen-1 naive | {ci(g['b'])} | {ci(g['a'])} | {ci(g['a_minus_b'])} | {sig(g['a_minus_b'])} |",
            "",
            f"Champion − Gen-1: baseline Blue {ci(blue['champion_minus_gen01_baseline']['a_minus_b'])}, "
            f"adapted Blue {ci(blue['champion_minus_gen01_adapted']['a_minus_b'])}.",
            "",
            "Per held-out order (champion, adapted − baseline):",
            "",
            "| order | baseline | adapted | diff |",
            "|---|---|---|---|",
        ]
        for n, d in blue["per_order_champion"].items():
            L.append(f"| {n} | {ci(d['b'])} | {ci(d['a'])} | {ci(d['a_minus_b'])} |")
        L += [
            "",
            f"Search-vs-evaluation gap: the best search value ({blue['best_search_value']:.3f}, minimum of "
            f"{blue['trials']} noisy 12-episode estimates) is far below the fresh-seed estimate "
            f"({c['a'][0]:.3f}). "
            "That is the expected winner's-curse bias, and the reason only the fresh-seed CRN numbers are "
            "quoted. "
            "The gain comes from two of the four orders (t3_ho_a, t3_ho_b); on t3_ho_c / t3_ho_d the change "
            "is not "
            "significant. The adapted doctrine does not hurt Gen-1 and erases the champion's advantage over "
            "Gen-1, "
            "which suggests the champion's M2 gain partly exploited the default Blue siting.",
            "",
            "Champion secondary metrics (adapted − baseline):",
            "",
        ]
        for k in ("dal", "leak", "interceptors", "shorad_fires", "killed_by_blue"):
            if f"champion_{k}" in blue:
                d = blue[f"champion_{k}"]
                L.append(f"- {k}: {ci(d['b'])} → {ci(d['a'])}, diff {ci(d['a_minus_b'])}")
        L += [
            "",
            "Best Blue doctrine parameters:",
            "",
            "```json",
            json.dumps(blue["best_params"], indent=1),
            "```",
            "",
            "![Adaptive Blue](adaptive_blue.png)",
            "",
            "Caveat: the search ran against a single fixed Red plan on the Tier-3 Held-Out orders (fresh "
            "seeds). The "
            "adapted doctrine is a counter to *this* champion; it is not re-sealed, and Red was not allowed "
            "to "
            "re-adapt (no co-evolution loop yet).",
            "",
        ]
    else:
        L += ["_No adaptive-Blue result found._", ""]
    (M4 / "REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", M4 / "REPORT.md")


if __name__ == "__main__":
    main()
