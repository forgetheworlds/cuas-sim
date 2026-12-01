"""DOE Markdown report, JSON results, provenance, and console summary (SPEC §1.2, §8.3, §8.4)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cuas_sim import __version__
from cuas_sim.command.schemas import MODEL_VALIDITY_ENVELOPE
from cuas_sim.doe.runner import DoeStudyResult
from cuas_sim.io.metrics import SCIENTIFIC_FRAMING


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _git_info(cwd: Path | None = None) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return sha, bool(status)
    except Exception:
        return "unknown", False


def build_provenance(result: DoeStudyResult, repo_dir: Path | None = None) -> dict[str, Any]:
    """Build SPEC §7.2 / §8.3 provenance metadata dictionary."""
    git_sha, git_dirty = _git_info(repo_dir)
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "study_name": result.config.name,
        "config_path": result.config_path,
        "config_sha256": result.config_sha256,
        "base_scenario_sha256": result.base_scenario_sha256,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "cuas_sim": __version__,
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "pydantic": _pkg_version("pydantic"),
            "pyarrow": _pkg_version("pyarrow"),
            "pyyaml": _pkg_version("pyyaml"),
            "optuna": _pkg_version("optuna"),
        },
        "seeds": {
            "epistemic_seed": int(result.config.epistemic_seed),
            "aleatory_seeds": list(result.aleatory_seeds),
            "tuning_seed_start": int(result.config.tuning_seed_start),
            "tuning_blue_order_seed": int(result.config.tuning_blue_order_seed),
            "blue_order_seed": int(result.config.blue_order_seed),
        },
        "sampling_method": result.config.sampling_method,
        "n_epistemic": int(result.config.n_epistemic),
        "n_blue_orders": int(result.config.n_blue_orders),
        "n_aleatory_seeds": int(result.config.n_aleatory_seeds),
        "n_tuning_trials_per_tactic": (
            int(result.config.n_tuning_trials) if result.config.tuning_enabled else 0
        ),
        "compile_cache_stats": dict(result.compile_cache_stats),
        "scientific_framing": SCIENTIFIC_FRAMING,
        "model_validity_envelope": list(MODEL_VALIDITY_ENVELOPE),
    }


def render_doe_markdown(result: DoeStudyResult) -> str:
    """Render human-readable Markdown DOE report with mandatory §1.2 and §8.4 sections."""
    lines: list[str] = []
    cfg = result.config
    lines.append(f"# DOE Trade Study Report: {cfg.name}")
    lines.append("")
    if cfg.description:
        lines.append(cfg.description.strip())
        lines.append("")
    lines.append(f"> **Scientific Framing (SPEC §1.2):** {SCIENTIFIC_FRAMING}")
    lines.append("")
    lines.append("## 1. Experimental Design")
    lines.append(
        f"- **Sampling Method:** `{cfg.sampling_method.upper()}` "
        f"({cfg.n_epistemic} epistemic points, seed={cfg.epistemic_seed})"
    )
    lines.append(
        f"- **Unseen Blue Defense Orders:** {cfg.n_blue_orders} orders "
        f"(seed={cfg.blue_order_seed})"
    )
    lines.append(
        f"- **CRN Aleatory Seeds:** {cfg.n_aleatory_seeds} seeds "
        f"({result.aleatory_seeds[0]}..{result.aleatory_seeds[-1]})"
    )
    lines.append(
        f"- **Total Evaluation Episodes:** {len(result.episodes)} "
        f"(elapsed {result.elapsed_s:.2f} s)"
    )
    n_tune = cfg.n_tuning_trials if cfg.tuning_enabled else 0
    lines.append(
        f"- **Fair Optuna CRN Tuning Budget:** {n_tune} trials x "
        f"{cfg.n_tuning_seeds} CRN seeds per tactic"
    )
    lines.append(f"- **Primary Ranking MOE:** `{cfg.primary_moe}`")
    lines.append("")

    lines.append("## 2. Per-Tactic Fair Tuning Summary")
    lines.append("| Tactic | Policy | Trials | Default Obj | Tuned Obj | Best Parameters |")
    lines.append("|---|---|---:|---:|---:|---|")
    for tactic in cfg.tactics:
        tr = result.tuning_results[tactic.name]
        def_val = tr.default_metrics.get(cfg.primary_moe, 0.0)
        best_val = tr.best_metrics.get(cfg.primary_moe, def_val)
        p_str = (
            ", ".join(f"`{k}={v:.2f}`" for k, v in sorted(tr.best_params.items()))
            or "(default)"
        )
        lines.append(
            f"| {tactic.name} | `{tactic.policy}` | {tr.n_trials} | "
            f"{def_val:.3f} | {best_val:.3f} | {p_str} |"
        )
    lines.append("")

    lines.append("## 3. Tactic Comparison (Mean & 95% Confidence Intervals)")
    lines.append(
        "| Tactic | dV_DAL [95% CI] | P_pen (Wilson 95% CI) | CER [95% CI] | "
        "CFIT Rate | Worst-Case Blue Order (dV_DAL) | Int/ep | SHORAD/ep |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for tactic in cfg.tactics:
        s = result.tactic_summaries[tactic.name]
        dv = s["dal_value_destroyed"]
        pp = s["p_penetrate_wilson"]
        cer = s["cer"]
        cfit = s["cfit_rate_wilson"]
        wc = s["worst_case_blue_order"]
        wc_dv = wc["dal_value_destroyed"]
        lines.append(
            f"| {tactic.name} | "
            f"{dv['mean']:.3f} [{dv['low']:.3f}, {dv['high']:.3f}] | "
            f"{pp['p']:.3f} [{pp['low']:.3f}, {pp['high']:.3f}] | "
            f"{cer['mean']:.3f} [{cer['low']:.3f}, {cer['high']:.3f}] | "
            f"{cfit['p']:.3f} [{cfit['low']:.3f}, {cfit['high']:.3f}] | "
            f"Order #{wc['blue_order_idx']}: {wc_dv['mean']:.3f} "
            f"[{wc_dv['low']:.3f}, {wc_dv['high']:.3f}] | "
            f"{s['interceptors_launched']['mean']:.2f} | "
            f"{s['shorad_bursts']['mean']:.2f} |"
        )
    lines.append("")

    if result.paired_comparisons:
        lines.append("## 4. CRN Paired Differences (Tactic A - Tactic B, 95% t-CI)")
        lines.append(
            "| Pair (A - B) | N Pairs | dV_DAL Diff [95% CI] | "
            "P_pen Diff [95% CI] | CER Diff [95% CI] |"
        )
        lines.append("|---|---:|---|---|---|")
        for pc in result.paired_comparisons:
            dv_d = pc["diffs"]["dal_value_destroyed"]
            pp_d = pc["diffs"]["p_penetrate"]
            cer_d = pc["diffs"]["cer"]
            lines.append(
                f"| {pc['tactic_a']} - {pc['tactic_b']} | {pc['n_pairs']} | "
                f"{dv_d['mean_diff']:+.3f} [{dv_d['low']:+.3f}, {dv_d['high']:+.3f}] | "
                f"{pp_d['mean_diff']:+.3f} [{pp_d['low']:+.3f}, {pp_d['high']:+.3f}] | "
                f"{cer_d['mean_diff']:+.3f} [{cer_d['low']:+.3f}, {cer_d['high']:+.3f}] |"
            )
        lines.append("")

    lines.append("## 5. Rank Robustness Across Epistemic Space")
    rank_headers = " | ".join(f"Rank {r}" for r in range(1, len(cfg.tactics) + 1))
    rank_sep = "|".join("---:" for _ in cfg.tactics)
    lines.append(f"| Tactic | Mean Rank | {rank_headers} |")
    lines.append(f"|---|---:|{rank_sep}|")
    for row in result.rank_robustness:
        frac_cells = " | ".join(
            f"{100.0 * frac:.1f}% ({cnt}/{row['n_epistemic']})"
            for frac, cnt in zip(row["rank_fractions"], row["rank_counts"], strict=True)
        )
        lines.append(f"| {row['tactic_name']} | {row['mean_rank']:.2f} | {frac_cells} |")
    lines.append("")

    lines.append("## 6. Model Validity Envelope (SPEC §8.4)")
    for item in MODEL_VALIDITY_ENVELOPE:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def format_doe_console_summary(result: DoeStudyResult) -> str:
    """Format concise CLI summary of DOE results, worst-case Blue order, and rank robustness."""
    cfg = result.config
    out: list[str] = [
        (
            f"DOE '{cfg.name}' ({cfg.sampling_method.upper()} N_ep={cfg.n_epistemic}, "
            f"BlueOrders={cfg.n_blue_orders}, CRN={cfg.n_aleatory_seeds}, "
            f"Total={len(result.episodes)} eps) completed in {result.elapsed_s:.2f}s:"
        ),
        "",
        "Tactic Summary (95% CIs across epistemic x unseen Blue orders x CRN seeds):",
    ]
    for tactic in cfg.tactics:
        s = result.tactic_summaries[tactic.name]
        dv = s["dal_value_destroyed"]
        pp = s["p_penetrate_wilson"]
        cer = s["cer"]
        cfit = s["cfit_rate_wilson"]
        wc = s["worst_case_blue_order"]
        wc_moe = wc[cfg.primary_moe]
        tuned = result.tuning_results[tactic.name].best_params
        tuned_str = ", ".join(f"{k}={v:.2f}" for k, v in sorted(tuned.items())) or "default"
        out.append(
            f"  [{tactic.name}] (tuned: {tuned_str})\n"
            f"    dV_DAL={dv['mean']:.3f} [{dv['low']:.3f}, {dv['high']:.3f}] | "
            f"P_pen={pp['p']:.3f} [{pp['low']:.3f}, {pp['high']:.3f}] | "
            f"CER={cer['mean']:.3f} [{cer['low']:.3f}, {cer['high']:.3f}] | "
            f"CFIT={cfit['p']:.3f}\n"
            f"    Worst-case vs Blue Order #{wc['blue_order_idx']} ({cfg.primary_moe}): "
            f"{wc_moe['mean']:.3f} [{wc_moe['low']:.3f}, {wc_moe['high']:.3f}] | "
            f"Int/ep={s['interceptors_launched']['mean']:.2f}, "
            f"SHORAD/ep={s['shorad_bursts']['mean']:.2f}"
        )

    if result.paired_comparisons:
        out.append("")
        out.append("CRN Paired Differences (95% t-CI on primary MOE):")
        for pc in result.paired_comparisons:
            d = pc["diffs"][cfg.primary_moe]
            out.append(
                f"  {pc['tactic_a']} - {pc['tactic_b']} (N={pc['n_pairs']}): "
                f"{d['mean_diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
            )

    out.append("")
    out.append(
        f"Rank-Robustness Across {cfg.n_epistemic} Epistemic Samples (by {cfg.primary_moe}):"
    )
    for row in result.rank_robustness:
        ranks_str = ", ".join(
            f"#{r}={100.0 * frac:.0f}%"
            for r, frac in enumerate(row["rank_fractions"], start=1)
        )
        out.append(f"  {row['tactic_name']}: mean_rank={row['mean_rank']:.2f} ({ranks_str})")

    return "\n".join(out)


def write_doe_bundle(
    out_dir: str | Path,
    result: DoeStudyResult,
    *,
    repo_dir: Path | None = None,
) -> dict[str, Path]:
    """Write doe_report.md, doe_results.json, and provenance.json to out_dir."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    report_path = dest / "doe_report.md"
    results_path = dest / "doe_results.json"
    prov_path = dest / "provenance.json"

    report_path.write_text(render_doe_markdown(result), encoding="utf-8")

    results_payload = result.to_dict()
    results_payload["model_validity_envelope"] = list(MODEL_VALIDITY_ENVELOPE)
    results_path.write_text(
        json.dumps(results_payload, indent=2, sort_keys=False),
        encoding="utf-8",
    )

    prov_payload = build_provenance(result, repo_dir=repo_dir)
    prov_path.write_text(
        json.dumps(prov_payload, indent=2, sort_keys=False),
        encoding="utf-8",
    )

    return {
        "doe_report": report_path,
        "doe_results": results_path,
        "provenance": prov_path,
    }
