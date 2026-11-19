"""Write M1 DOE markdown report + PNG charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_doe_report(out_dir: Path, report: dict) -> None:
    out_dir = Path(out_dir)
    summary = report["aleatory_summary"]
    tactics = list(summary.keys())

    # Chart 1: leaker rate with Wilson CI
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(tactics))
    ps = [summary[t]["leaker_rate"]["p"] for t in tactics]
    los = [summary[t]["leaker_rate"]["ci95"][0] for t in tactics]
    his = [summary[t]["leaker_rate"]["ci95"][1] for t in tactics]
    yerr = np.array([np.array(ps) - np.array(los), np.array(his) - np.array(ps)])
    ax.bar(xs, ps, yerr=yerr, capsize=5, color=["#c44", "#4a4", "#48a"])
    ax.set_xticks(xs)
    ax.set_xticklabels(tactics)
    ax.set_ylabel("Leaker / penetration rate")
    ax.set_title("Aleatory CRN sweep — leaker rate with 95% Wilson CI")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / "leaker_ci.png", dpi=120)
    plt.close(fig)

    # Chart 2: epistemic mean leaker
    fig, ax = plt.subplots(figsize=(7, 4))
    er = report["epistemic_rank"]
    names = list(er.keys())
    means = [er[t]["mean_leaker"] for t in names]
    stds = [er[t]["std"] for t in names]
    ax.bar(np.arange(len(names)), means, yerr=stds, capsize=5, color=["#c44", "#4a4", "#48a"])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Mean leaker rate")
    ax.set_title("Epistemic LHS — mean ± std across uncertain params")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / "epistemic_leaker.png", dpi=120)
    plt.close(fig)

    lines = [
        "# Milestone 1 DOE Trade Study — High-Dive vs NOE vs Bait+Split",
        "",
        "> **Framing:** Comparative evidence under stated sensor, kinematic, and doctrinal",
        "> assumptions. Not unqualified proof. See Model Validity Envelope below.",
        "",
        f"Git SHA: `{report.get('git_sha')}`",
        "",
        "## Configuration",
        "```",
        str(report["config"]),
        "```",
        "",
        "## Tuned parameters (Optuna, fair budget)",
    ]
    for t, v in report["tuned"].items():
        lines.append(f"- **{t}**: value={v['best_value']:.3f}, params=`{v['best_params']}`")
    lines += ["", "## Aleatory results (95% CIs)", ""]
    for t, s in summary.items():
        lr = s["leaker_rate"]
        dal = s["dal_destroyed"]
        lines.append(
            f"- **{t}**: leaker={lr['p']:.3f} [{lr['ci95'][0]:.3f}, {lr['ci95'][1]:.3f}]; "
            f"DAL destroyed mean={dal['mean']:.3f} [{dal['ci95'][0]:.3f}, {dal['ci95'][1]:.3f}]; "
            f"CER={s['cer_mean']:.2f}; CFIT={s['cfit_rate_mean']:.3f}; "
            f"worst-Blue leaker={s['worst_blue_leaker_mean']}"
        )
    lines += ["", "## CRN paired differences (leaker − High-Dive)", ""]
    for k, v in report["paired_crn"].items():
        lines.append(f"- **{k}**: mean={v['mean_diff']:.3f}, 95% CI={v['ci95']}")
    lines += [
        "",
        "## Epistemic robustness",
        "",
    ]
    for t, v in report["epistemic_rank"].items():
        lines.append(f"- **{t}**: mean leaker={v['mean_leaker']:.3f} (std={v['std']:.3f})")
    lines += [
        "",
        f"**Ranking by mean aleatory leaker (higher = more penetrating):** {report['ranking_by_mean_leaker']}",
        "",
        "## Charts",
        "",
        "![Leaker CI](leaker_ci.png)",
        "",
        "![Epistemic](epistemic_leaker.png)",
        "",
        "## Model Validity Envelope",
        "",
        "```",
        report["validity_envelope"],
        "```",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines))
