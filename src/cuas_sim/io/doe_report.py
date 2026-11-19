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
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "leaker_ci.png", dpi=120)
    plt.close(fig)

    # Chart 2: DAL destroyed mean CI
    fig, ax = plt.subplots(figsize=(7, 4))
    means = [summary[t]["dal_destroyed"]["mean"] for t in tactics]
    dlos = [summary[t]["dal_destroyed"]["ci95"][0] for t in tactics]
    dhis = [summary[t]["dal_destroyed"]["ci95"][1] for t in tactics]
    yerr = np.array([np.array(means) - np.array(dlos), np.array(dhis) - np.array(means)])
    ax.bar(xs, means, yerr=yerr, capsize=5, color=["#c44", "#4a4", "#48a"])
    ax.set_xticks(xs)
    ax.set_xticklabels(tactics)
    ax.set_ylabel("DAL value destroyed (weighted)")
    ax.set_title("Aleatory CRN sweep — DAL destroyed with 95% CI")
    fig.tight_layout()
    fig.savefig(out_dir / "dal_ci.png", dpi=120)
    plt.close(fig)

    # Chart 3: epistemic mean leaker
    fig, ax = plt.subplots(figsize=(7, 4))
    er = report["epistemic_rank"]
    names = list(er.keys())
    emeans = [er[t]["mean_leaker"] for t in names]
    estds = [er[t].get("std_leaker", er[t].get("std", 0.0)) for t in names]
    ax.bar(np.arange(len(names)), emeans, yerr=estds, capsize=5, color=["#c44", "#4a4", "#48a"])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Mean leaker rate")
    ax.set_title("Epistemic LHS — mean ± std across uncertain params")
    ax.set_ylim(0, 1.05)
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
        "### Metric definitions (post M1 repair)",
        "",
        "- **Leaker / penetration:** strike entered a 200 m horizontal terminal attack envelope of a",
        "  DAL-weighted asset (radar / launcher / bunker) **or** a warhead applied ≥0.05 damage —",
        "  **not** mere easting overflight past a gate line.",
        "- **DAL destroyed:** weighted fraction of radar + launcher + hardened bunker damage using",
        "  `BlueDefenseOrder.dal_weights` (soft assets included; bunker is not the sole target).",
        "- **Warhead fuse:** SPEC §5.5 impact or short HOB (expend when d_xy≤8 m, impact, or damage≥0.45).",
        "",
        "## Tuned parameters (Optuna, fair budget, shared horizon/objective)",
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
        lb = s.get("loss_breakdown") or {}
        if lb:
            lines.append(f"  - AAR loss breakdown (counts): `{lb}`")
    lines += ["", "## Mechanism notes (AAR-style)", ""]
    lines += [
        "- **High-Dive:** high ASL ingress then terminal dive onto soft radar; two-ship wave stresses",
        "  1–2 rail magazines. Losses mix **WARHEAD_EXPENDED** (successful short-HOB detonations),",
        "  residual **CFIT** on the dive, and occasional **SHORAD**. Soft-radar hits drive DAL;",
        "  hardened bunker rarely reached.",
        "- **NOE:** low AGL valley route; typically reaches terminal envelope with fewer CFITs;",
        "  DAL from soft-radar warheads; SHORAD/IX less dominant in this parametric mountain setup.",
        "- **Bait+Split:** high-RCS bait draws sensors/fires while a delayed FPV-class quad closes on",
        "  soft radar. Lower DAL than High-Dive when SHORAD/time-to-go clips terminal closure;",
        "  leaker can still be high when the strike enters the 200 m envelope without a short-HOB kill.",
        "",
        "## CRN paired differences (vs High-Dive)",
        "",
    ]
    for k, v in report["paired_crn"].items():
        lines.append(f"- **{k}**: mean={v['mean_diff']:.3f}, 95% CI={v['ci95']}")
    lines += ["", "## Epistemic robustness", ""]
    for t, v in report["epistemic_rank"].items():
        std = v.get("std_leaker", v.get("std", 0.0))
        lines.append(
            f"- **{t}**: mean leaker={v['mean_leaker']:.3f} (std={std:.3f}); "
            f"mean DAL={v.get('mean_dal', float('nan')):.3f}"
        )
    lines += [
        "",
        f"**Ranking by mean aleatory leaker (higher = more penetrating):** {report['ranking_by_mean_leaker']}",
        "",
        "## Charts",
        "",
        "![Leaker CI](leaker_ci.png)",
        "",
        "![DAL CI](dal_ci.png)",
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
