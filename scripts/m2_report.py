"""Write runs/m2_gauntlet/REPORT.md, per-generation chart and kernel-diff proof from a finished loop."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cuas_sim.io.metrics import VALIDITY_ENVELOPE  # noqa: E402
from cuas_sim.red_team.contract_gate import READ_ONLY_PATHS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def sh(*a: str) -> str:
    return subprocess.run(list(a), cwd=REPO, capture_output=True, text=True).stdout


# Requested kernel scope (SPEC §6.4). There is no separate `scoring` package: red_score/DAL live in
# src/cuas_sim/io/metrics.py and src/cuas_sim/red_team/aar.py, both covered below.
PROOF_PATHS = (
    "src/cuas_sim/core",
    "src/cuas_sim/systems",
    "src/cuas_sim/platforms",
    "src/cuas_sim/terrain",
    "src/cuas_sim/command",
    "src/cuas_sim/io",
    "scenarios/gauntlet",
    "src/cuas_sim/red_team",
)


def write_readonly_proof(od: Path, start: str) -> None:
    paths = list(dict.fromkeys([*PROOF_PATHS, *READ_ONLY_PATHS]))
    diff = sh("git", "diff", start, "--", *paths)
    status = sh("git", "status", "--porcelain", "--untracked-files=all", "--", *paths)
    status = "\n".join(ln for ln in status.splitlines() if "__pycache__" not in ln)
    manifest = subprocess.run(
        ["sha256sum", "-c", "MANIFEST.sha256"],
        cwd=REPO / "scenarios/gauntlet",
        capture_output=True,
        text=True,
    )
    ok = not diff.strip() and not status.strip() and manifest.returncode == 0
    lines = [
        f"# Read-only kernel proof — generated {sh('date', '-Iseconds').strip()}",
        f"loop start commit: {start}   working tree HEAD: "
        f"{sh('git', 'rev-parse', '--short', 'HEAD').strip()}",
        f"RESULT: {'PASS — zero bytes changed in read-only paths' if ok else 'FAIL — see below'}",
        "",
        f"$ git diff {start} -- {' '.join(paths)}",
        diff or "(empty)",
        "",
        f"$ git status --porcelain --untracked-files=all -- {' '.join(paths)}  (__pycache__ filtered)",
        status or "(empty)",
        "",
        "$ (cd scenarios/gauntlet && sha256sum -c MANIFEST.sha256)",
        manifest.stdout.strip(),
    ]
    (od / "readonly_proof.txt").write_text("\n".join(lines) + "\n")
    print("readonly proof:", "PASS" if ok else "FAIL")


def main(out: str = "runs/m2_gauntlet") -> None:
    od = REPO / out
    s = json.loads((od / "summary.json").read_text())
    rows = [json.loads(x) for x in (od / "leaderboard.jsonl").read_text().splitlines() if x]
    start = s["start_git_sha"]
    proof = [
        f"# Kernel diff proof (generated {sh('date', '-Iseconds').strip()})",
        f"loop start HEAD: {start}   current HEAD: {sh('git', 'rev-parse', '--short', 'HEAD').strip()}",
        "",
        f"$ git diff --stat {start} -- {' '.join(READ_ONLY_PATHS)}",
        sh("git", "diff", "--stat", start, "--", *READ_ONLY_PATHS)
        or "(empty: no committed read-only changes)",
        "",
        f"$ git status --porcelain -- {' '.join(READ_ONLY_PATHS)}",
        sh("git", "status", "--porcelain", "--", *READ_ONLY_PATHS)
        or "(empty: no uncommitted read-only changes)",
        "",
        "$ git status --porcelain --untracked-files=all  (everything the loop touched; runs/ is gitignored)",
        sh("git", "status", "--porcelain", "--untracked-files=all"),
        "",
        "$ sha256sum -c scenarios/gauntlet/MANIFEST.sha256",
        subprocess.run(
            ["sha256sum", "-c", "MANIFEST.sha256"],
            cwd=REPO / "scenarios/gauntlet",
            capture_output=True,
            text=True,
        ).stdout,
    ]
    (od / "kernel_diff_proof.txt").write_text("\n".join(proof) + "\n")
    write_readonly_proof(od, start)

    g = [r["generation"] for r in rows]
    m = [r["score_mean"] for r in rows]
    lo = [r["score_mean"] - r["score_ci95"][0] for r in rows]
    hi = [r["score_ci95"][1] - r["score_mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(g, m, yerr=[lo, hi], fmt="o", capsize=4, label="Held-Out Boss red_score (95% CI)")
    ax.plot(g, [r["champion_score"] for r in rows], "k--", drawstyle="steps-post", label="champion")
    ax.plot(g, [r["dev_score_mean"] for r in rows], "s", alpha=0.5, label="Dev eval score")
    for r in rows:
        ax.annotate(
            r["mutation"].replace("_", " ")[:22],
            (r["generation"], r["score_mean"]),
            fontsize=7,
            rotation=20,
            xytext=(4, 6),
            textcoords="offset points",
            color="g" if r["promoted"] else "r",
        )
    ax.set_xlabel("generation")
    ax.set_ylabel("red_score")
    ax.set_title("M2 Tier-3 gauntlet: autonomous heuristic Red agent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(od / "generations.png", dpi=130)

    L = [
        "# M2 Gauntlet — autonomous Red strategy loop (Tier 3 Boss)",
        "",
        f"Generated {sh('date', '+%Y-%m-%d %H:%M %Z').strip()} (America/Toronto). Loop start git SHA "
        f"`{start}`.",
        "",
        "## Model Validity Envelope",
        "",
        VALIDITY_ENVELOPE,
        "",
        "## Protocol",
        "",
        f"- Budgets: {s['budgets']}; Dev suite = 3 Blue orders, sealed Held-Out = 4 Blue orders (different "
        "terrain "
        "seed/roughness, larger site jitter, Tier-3 epistemic dicts). Held-Out seeds come from a sealed base "
        "inside the runner and are identical every generation (CRN).",
        "- Each generation: contract gate (<2 s) → CRN Optuna tuning over the candidate's declared ranges "
        "on Dev "
        "→ Dev eval (writes the only AAR the agent sees) → sealed Held-Out eval.",
        "- Promotion: paired mean difference vs the champion on the identical Held-Out (order, seed) grid > "
        "0. "
        "The paired 95% CI is reported; a promotion whose CI includes 0 is *not* statistically significant.",
        "- Strategy agent: deterministic rule-based (`red_team/strategy_agent.py`), not an LLM. It reads the "
        "champion's Dev `aar.json`, ranks a fixed catalogue of structural mutations by diagnosed failure "
        "mode, "
        "writes `scenarios/candidates/genNN_*.yaml` only.",
        "",
        "## Per-generation results (Held-Out Boss)",
        "",
        "| Gen | Candidate (mutation) | Cost | Held-Out score [95% CI] | DAL destroyed | Worst Blue order | "
        "Dev score | Δ vs champion [95% CI] | Promoted |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = r.get("paired_diff_vs_champion")
        ds = "—" if not d else f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
        L.append(
            f"| {r['generation']} | {r['candidate']} | {r['red_cost']:.0f} | {r['score_mean']:.3f} "
            f"[{r['score_ci95'][0]:.3f}, {r['score_ci95'][1]:.3f}] | {r['dal_mean']:.3f} | "
            f"{r['worst_case_blue_order']} {r['worst_case_blue_score']:.3f} | {r['dev_score_mean']:.3f} | "
            f"{ds} | "
            f"{'yes' if r['promoted'] else 'no'} |"
        )
    L += [
        "",
        "![generations](generations.png)",
        "",
        f"Champion: generation {s['champion_generation']} — Held-Out {s['champion_score']:.3f} vs Gen-1 "
        f"{s['gen1_score']:.3f}.",
        "",
        "## Held-Out loss breakdown per generation",
        "",
        "| Gen | "
        + " | ".join(["SHORAD", "INTERCEPTOR", "CFIT", "ENERGY", "WARHEAD_EXPENDED", "SURVIVED"])
        + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lf = r.get("loss_frac") or {}
        L.append(
            f"| {r['generation']} | "
            + " | ".join(
                f"{lf.get(k, 0):.2f}"
                for k in ["SHORAD", "INTERCEPTOR", "CFIT", "ENERGY", "WARHEAD_EXPENDED", "SURVIVED"]
            )
            + " |"
        )
    c = next(r for r in rows if r["generation"] == s["champion_generation"])
    lin = [r for r in rows if r["promoted"]]
    L += [
        "",
        "## Champion lineage (what changed)",
        "",
        " → ".join(
            f"gen{r['generation']:02d} `{r['mutation']}` ({r['score_mean']:.3f}, cost {r['red_cost']:.0f})"
            for r in lin
        ),
        "",
        f"Champion `{c['candidate']}` (cost {c['red_cost']:.0f} of the 50,000 Tier-3 budget; Gen-1 spent "
        f"{rows[0]['red_cost']:.0f}). Its tuned parameters: `{json.dumps(c['params'], default=float)}`.",
        "",
        "## Caveats (read before citing these numbers)",
        "",
        "- Comparative evidence only, under the Validity Envelope above; not proof of real-world tactic "
        "efficacy.",
        "- The Held-Out score rise is partly force mix, not just tactics: the champion fields two extra FPV "
        "quadcopters (+33% Red cost, still within the suite budget). `red_score` does not penalise cost.",
        "- Each promotion's paired 95% CI lower bound sits within ~0.003 of zero (gen04 straddles 0); with "
        "80 "
        "Held-Out episodes per generation, individual steps are marginal, though the cumulative "
        "gen01→champion "
        "gain is larger than either CI half-width.",
        "- Promotion re-uses the same sealed Held-Out grid every generation, so repeated selection on it "
        "carries "
        "some selection bias (the agent never sees it, but the harness selects on it).",
        "- The strategy agent is a deterministic rule-based mutation catalogue, not an LLM; tuning budget is "
        "10 Optuna trials per generation.",
        "- The two replays are single episodes (same sealed Held-Out Boss order + seed). One episode is not "
        "representative; check each replay's `aar.json` before narrating it as better or worse.",
        "",
    ]
    L += [
        "",
        "## Artifacts",
        "",
        "- `leaderboard.jsonl` (95% CI, worst-case Blue, git SHA, replay pointer, tuned params), "
        "`summary.json`",
        "- `genNN/aar.json` (agent-visible Dev AAR), `genNN/tune.json` (every trial), "
        "`genNN/contract_gate.json`, "
        "`genNN/sealed_heldout/` (never shown to the agent)",
        f"- Replays (50 Hz telemetry for the M3 viewer): `{s['gen1_replay']}`, `{s['champion_replay']}`",
        "- `champion_plan.yaml`, `readonly_proof.txt`, `kernel_diff_proof.txt`, `loop.log`",
        "",
    ]
    (od / "REPORT.md").write_text("\n".join(L))
    print("wrote", od / "REPORT.md")


if __name__ == "__main__":
    main(*sys.argv[1:])
