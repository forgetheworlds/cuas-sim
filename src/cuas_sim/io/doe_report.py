"""Write the M1 DOE markdown report + PNG charts from ``provenance.json`` (SPEC §8.3/§8.4)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"high_dive": "#c44", "noe": "#4a4", "bait_split": "#48a"}
CAUSES = ("SHORAD", "INTERCEPTOR", "CFIT", "ENERGY", "WARHEAD_EXPENDED", "SURVIVED")
CAUSE_COLORS = ("#e69f00", "#d55e00", "#7f7f7f", "#56b4e9", "#009e73", "#cccccc")


def _bar_ci(ax, names, means, los, his, ylabel, title, ylim=None):
    xs = np.arange(len(names))
    yerr = np.array([np.array(means) - np.array(los), np.array(his) - np.array(means)])
    ax.bar(xs, means, yerr=yerr, capsize=5, color=[COLORS.get(n, "#888") for n in names])
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(*ylim)


def write_charts(out_dir: Path, report: dict) -> None:
    S = report["aleatory_summary"]
    names = list(S)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    _bar_ci(
        axes[0],
        names,
        [S[t]["dal_destroyed"]["mean"] for t in names],
        [S[t]["dal_destroyed"]["ci95"][0] for t in names],
        [S[t]["dal_destroyed"]["ci95"][1] for t in names],
        "DAL value destroyed (weighted)",
        "DAL destroyed, mean ± 95% t-CI",
        (0, 1),
    )
    _bar_ci(
        axes[1],
        names,
        [S[t]["strike_leak_frac"]["mean"] for t in names],
        [S[t]["strike_leak_frac"]["lo"] for t in names],
        [S[t]["strike_leak_frac"]["hi"] for t in names],
        "Fraction of strikes reaching envelope",
        "Strike penetration fraction ± 95% CI",
        (0, 1.05),
    )
    _bar_ci(
        axes[2],
        names,
        [S[t]["leaker_rate"]["p"] for t in names],
        [S[t]["leaker_rate"]["ci95"][0] for t in names],
        [S[t]["leaker_rate"]["ci95"][1] for t in names],
        "P(≥1 strike penetrates)",
        "Episode leaker rate ± 95% Wilson CI",
        (0, 1.05),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "headline_ci.png", dpi=120)
    plt.close(fig)

    # Loss breakdown stacked bars (fate of every Red platform)
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(names))
    for c, col in zip(CAUSES, CAUSE_COLORS):
        vals = np.array([S[t]["loss_breakdown_frac"].get(c, 0.0) for t in names])
        ax.bar(names, vals, bottom=bottom, color=col, label=c)
        bottom += vals
    ax.set_ylabel("Fraction of Red platforms")
    ax.set_title("Fate of Red platforms (loss breakdown)", fontsize=10)
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.35, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "loss_breakdown.png", dpi=120)
    plt.close(fig)

    # Epistemic: per-LHS-point score per tactic
    pts = report["epistemic_points"]
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(pts))
    for t in names:
        ax.plot(xs, [p["scores"][t] for p in pts], "o-", color=COLORS.get(t), label=t)
    ax.set_xlabel("Epistemic LHS sample")
    ax.set_ylabel("red_score (mean of 2 CRN replicates)")
    ax.set_title("Epistemic robustness of tactic ranking", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "epistemic_scores.png", dpi=120)
    plt.close(fig)

    # Tuning traces
    fig, ax = plt.subplots(figsize=(7, 4))
    for t in names:
        p = out_dir / f"tune_{t}.json"
        if p.exists():
            tr = json.loads(p.read_text())["trials"]
            v = [r["value"] for r in tr]
            ax.plot(range(len(v)), v, "o", color=COLORS.get(t), alpha=0.5)
            ax.plot(
                range(len(v)), np.maximum.accumulate(v), "-", color=COLORS.get(t), label=f"{t} best-so-far"
            )
    ax.set_xlabel("Optuna trial (trial 0 = untuned midpoint)")
    ax.set_ylabel("Tuning objective (8 CRN seeds)")
    ax.set_title("Fair tuning traces (same objective + horizon as evaluation)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "tuning_traces.png", dpi=120)
    plt.close(fig)


def _fmt_ci(m, lo, hi, pct=False):
    if pct:
        return f"{100 * m:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def write_doe_report(out_dir: Path, report: dict, mechanisms: str | None = None) -> None:
    out_dir = Path(out_dir)
    write_charts(out_dir, report)
    S = report["aleatory_summary"]
    C = report["config"]
    names = list(S)
    L = []
    L.append("# M1 Trade Study — High-Dive vs NOE vs Bait+Split (revised)\n")
    L.append(
        "> **Framing (SPEC §1.2):** comparative evidence under the sensor, kinematic and doctrinal "
        'assumptions below — not proof, and not "emergent from physics alone". Tactics are scripted '
        "structures whose continuous parameters were tuned; the simulator decides outcomes.\n"
    )
    L.append("```\n" + report["validity_envelope"].rstrip() + "\n```\n")
    L.append(
        f"git `{report['git_sha']}` · wall {report.get('wall_s', 0):.0f} s · "
        f"{C['n_aleatory']} seeds × {C['n_blue']} Blue orders per tactic (N={S[names[0]]['n']}) · "
        f"{C['n_epistemic']} LHS epistemic points × 2 replicates · horizon {C['duration_s']:.0f} s\n"
    )
    L.append("## Definitions\n")
    L.append(
        f"- **Force package:** {C['force_package']}; common launch line x={C['start_line_x_m']:.0f} m; "
        f"aim points are noisy intel (σ={C['intel_sigma_m']:.0f} m per axis) on radar (strike A) and "
        "launcher (strike B)."
    )
    L.append(f"- **Leaker:** {C['leaker_definition']}.")
    L.append(f"- **DAL:** {C['dal_definition']}.")
    L.append(f"- **Objective (tuner = evaluation):** {C['objective']}.")
    L.append(
        "- **Blue:** distribution of 5 BlueDefenseOrders (site jitter, WCS free/tight, salvo 1–2, rails "
        "1–2) with "
        "ridge radar, interceptor launcher, valley SHORAD (organic FC tracker), comms/GNSS jammer, ESM, "
        "EO/IR.\n"
    )
    L.append("## Headline (aleatory CRN sweep, 95% CIs)\n")
    L.append(
        "| Tactic | DAL destroyed | Strike penetration frac | P(≥1 leaker) | red_score | worst Blue order "
        "score | "
        "interceptors / SHORAD bursts per ep |"
    )
    L.append("|---|---|---|---|---|---|---|")
    for t in names:
        s = S[t]
        L.append(
            f"| {t} | {_fmt_ci(s['dal_destroyed']['mean'], *s['dal_destroyed']['ci95'])} | "
            f"{
                _fmt_ci(
                    s['strike_leak_frac']['mean'], s['strike_leak_frac']['lo'], s['strike_leak_frac']['hi']
                )
            }"
            " | "
            f"{_fmt_ci(s['leaker_rate']['p'], *s['leaker_rate']['ci95'], pct=True)} | "
            f"{_fmt_ci(s['score']['mean'], *s['score']['ci95'])} | "
            f"{s['worst_blue_score']:.3f} (order {s['worst_blue_order']}) | "
            f"{s['interceptors_expended_mean']:.2f} / {s['shorad_bursts_mean']:.1f} |"
        )
    L.append("\n![headline](headline_ci.png)\n")
    L.append("## Loss breakdown (fate of every Red platform)\n")
    L.append("| Tactic | " + " | ".join(CAUSES) + " |")
    L.append("|---|" + "---|" * len(CAUSES))
    for t in names:
        lb = S[t]["loss_breakdown_frac"]
        L.append(f"| {t} | " + " | ".join(f"{100 * lb.get(c, 0):.1f}%" for c in CAUSES) + " |")
    L.append("\n![loss](loss_breakdown.png)\n")
    L.append("## Paired CRN differences (same seed, Blue order and intel draw)\n")
    L.append("| Comparison | mean diff | 95% CI |")
    L.append("|---|---|---|")
    for k, v in report["paired_crn"].items():
        sig = "" if v["ci95"][0] <= 0 <= v["ci95"][1] else " **(excludes 0)**"
        L.append(f"| {k} | {v['mean_diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{sig} |")
    L.append("\n## Fair tuning (Optuna TPE, CRN)\n")
    L.append("| Tactic | untuned midpoint | best | best params |")
    L.append("|---|---|---|---|")
    for t in names:
        tu = report["tuned"][t]
        bp = ", ".join(f"{k}={v:.3g}" for k, v in tu["best_params"].items())
        L.append(f"| {t} | {tu['untuned_value']:.3f} | {tu['best_value']:.3f} | {bp} |")
    L.append(
        f"\nEvery trial value is logged in `tune_<tactic>.json`. {C['n_tune_trials']} trials × "
        f"{C['n_tune_seeds']} seeds is a small budget: the best-trial value is optimistically biased "
        "(max over noisy estimates), so tuning gains below ~0.05 should be read as noise.\n"
    )
    L.append("![tuning](tuning_traces.png)\n")
    L.append("## Epistemic robustness (LHS over clutter_agl, notch, RCS, C2 latency, roughness, wind)\n")
    L.append("| Tactic | mean score | mean DAL (±sd) | LHS points won |")
    L.append("|---|---|---|---|")
    for t in names:
        e = report["epistemic_rank"][t]
        L.append(
            f"| {t} | {e['mean_score']:.3f} | {e['mean_dal']:.3f} ± {e['std_dal']:.3f} | "
            f"{e['lhs_points_won']}/{C['n_epistemic']} |"
        )
    L.append("\nSpearman ρ (epistemic parameter vs score; |ρ|<0.3 ≈ not resolvable at this sample size):\n")
    keys = list(next(iter(report["epistemic_sensitivity_spearman"].values())).keys())
    L.append("| Tactic | " + " | ".join(keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for t, d in report["epistemic_sensitivity_spearman"].items():
        L.append(f"| {t} | " + " | ".join(f"{d[k]:+.2f}" for k in keys) + " |")
    L.append("\n![epistemic](epistemic_scores.png)\n")
    if mechanisms:
        L.append("## Mechanisms (why the numbers look like this)\n")
        L.append(mechanisms.strip() + "\n")
    L.append("## What changed vs the first (degenerate) M1 DOE\n")
    L.append(
        "The first DOE (`runs/m1_doe_old/REPORT_first_degenerate.md`) reported leaker 0.000 for "
        "High-Dive/NOE, "
        "~0.94 for Bait+Split, DAL destroyed 0.0 everywhere and Optuna best 0.0. Root causes found:\n"
        "1. **Leaker = easting overflight** → now the terminal-envelope/warhead definition above.\n"
        "2. **No terminal attack existed:** High-Dive terminal waypoints were *below terrain* (495 m / 40 m "
        "ASL "
        "over a 600–1000 m surface → CFIT), and the fixed-wing cruise sink-rate limiter (8 m/s) made a dive "
        "impossible, so strikes orbited the target. Added an engine-side Red EO/IR terminal seeker "
        "(lock → committed geometric dive, airframe dive limit 60°) and a terminal flight-path command.\n"
        "3. **Warheads never damaged DAL:** the old fuze expended on 80 m-scale geometry with ~5% damage, "
        "ignored "
        "terrain impact, and DAL was effectively the hardened bunker. Now: contact / 4 m HOB proximity fuze "
        "(armed in terminal dive) / ground burst, blast applied to every asset in range by Hopkinson-Cranz, "
        "DAL "
        "weights on soft radar + launcher + hardened bunker (forced-geometry regression tests).\n"
        "4. **Policy fallback bug:** registry policies raised a swallowed TypeError (duplicate `start_xy`), "
        "silently replacing candidates with the baseline waypoint policy. Now fails loudly.\n"
        "5. **Tuner ≠ evaluation:** tuner now uses the identical horizon and `red_score` objective, "
        "deterministic "
        "seeds (no `hash()`), logs every trial, and trial 0 is the untuned midpoint.\n"
        "6. **Unfair start:** the old Bait+Split strike quad spawned 1 km from the SHORAD; all tactics now "
        "share "
        "one launch line and equal two-strike packages.\n"
        "7. **Blue kill chain was physically broken (found once Red could attack):** interceptor drag was "
        "16× "
        "too high (35 m/s terminal speed), a fixed 80 m terrain floor forbade reaching low targets, terminal "
        "ProNav used the lagged radar track instead of a seeker LOS-rate filter and gated on it (lock loss "
        "at "
        "short range), and SHORAD aimed at C2-delayed surveillance tracks (median burst miss ~50–130 m). "
        "Fixed "
        "with physical drag, a target-AGL-adaptive floor, a seeker α-β relative-state filter, and an organic "
        "SHORAD FC tracker (median burst miss now ~5–12 m).\n"
    )
    (out_dir / "REPORT.md").write_text("\n".join(L) + "\n")
