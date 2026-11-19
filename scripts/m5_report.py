"""M5 FOB evaluation report: runs/m5_fob_eval/REPORT.md + charts + provenance.json.

Reads doe_rows.jsonl / gauntlet_rows.jsonl (scripts/m5_fob_eval.py), siting.json (scripts/m5_siting.py) and
bench_{before,after}.txt.  All intervals are 95 %: paired Student-t on CRN-paired per-seed differences,
Student-t for
continuous arm means, Wilson for proportions.  Comparative evidence only (Model Validity Envelope printed).

Usage: .venv/bin/python scripts/m5_report.py [--run-sha <sha the episodes ran at>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cuas_sim.io.metrics import VALIDITY_ENVELOPE, mean_ci, paired_diff_ci, wilson_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/m5_fob_eval"
ARMS = ["simple", "fob", "fob_no_occlusion", "fob_passive", "fob_passive_sited"]
LABEL = {
    "simple": "Simple base",
    "fob": "FOB Valley",
    "fob_no_occlusion": "FOB, no occlusion",
    "fob_passive": "FOB + passive def.",
    "fob_passive_sited": "FOB + passive + siting",
}
CONTRASTS = [
    ("fob", "simple", "FOB − simple"),
    ("fob", "fob_no_occlusion", "occlusion on − off"),
    ("fob_passive", "fob", "passive − FOB"),
    ("fob_passive_sited", "fob_passive", "siting − passive"),
    ("fob_passive_sited", "fob", "passive+siting − FOB"),
]


def _rows(name: str) -> list[dict]:
    p = OUT / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(*a) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(t, nd=3):
    m, lo, hi = t
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _get(r, k):
    if k.startswith("rec_"):
        return (r.get("recovery_h") or {}).get(k[4:])
    v = r.get(k)
    return float(v) if isinstance(v, (bool, int, float)) else v


def by_arm_seed(rows):
    d = defaultdict(dict)
    for r in rows:
        d[r["arm"]][r["seed"]] = r
    return d


def paired(d, a, b, key):
    seeds = sorted(set(d[a]) & set(d[b]))
    xa = [_get(d[a][s], key) for s in seeds]
    xb = [_get(d[b][s], key) for s in seeds]
    ok = [(x, y) for x, y in zip(xa, xb) if x is not None and y is not None]
    if len(ok) < 3:
        return None
    x, y = np.array(ok, float).T
    return paired_diff_ci(x, y), len(ok)


def doe_section(rows, L, figs, tag: str = "", sec: str = "A", raid_desc: str | None = None):
    d = by_arm_seed(rows)
    arms = [a for a in ARMS if a in d]
    n = min(len(d[a]) for a in arms)
    L.append(
        f"## {sec}. CRN-paired DOE{(' — ' + tag + ' raid') if tag else ''}: "
        "simple base vs FOB Valley variants "
        f"(n = {n} paired seeds per arm)\n"
    )
    if raid_desc:
        L.append(raid_desc + "\n")
    L.append(
        "Raid: `scenarios/fob_m5.yaml` (10 airframes: 2 RF decoys, 4 fixed-wing 8 kg strikes, 4 quad 2 kg "
        "strikes "
        "vs C2, power, comms, POL, ASP, shelters and sensor sites), with a per-seed Red targeting error "
        "(N(0, 30 m) per axis, identical across arms). Every arm runs the same master seeds, so per-seed "
        "differences are paired (Common Random Numbers).\n"
    )
    cont = [
        ("dal_sites_destroyed", "Site-DAL destroyed (Blue static DAL sites only; comparable across arms)"),
        ("dal_value_destroyed", "DAL destroyed (arm's own DAL: sites ∪ weighted structures)"),
        ("strike_leak_frac_sites", "Strike leak fraction (site envelope)"),
        ("cer", "Cost-exchange ratio (Blue losses + munitions) / Red cost"),
        ("cer_sites", "CER, Blue static sites + munitions only"),
        ("structure_cost_lost", "Structure value destroyed [USD]"),
        ("rec_base_mission_capability", "Restore base mission capability [h]"),
        ("rec_airfield_ops", "Restore airfield ops [h]"),
    ]
    binary = [
        ("leaker_rate_sites", "P(≥1 leaker) — site envelope / warhead on a DAL site"),
        ("leaker_rate", "P(≥1 leaker) — any DAL object (sites ∪ structures)"),
        ("mk_power", "Mission kill: base power OFF (UPS exhausted)"),
        ("mk_c2_degraded", "Mission kill: primary C2 lost (handover / alternate / lost)"),
        ("mk_c2_lost", "Mission kill: all C2 lost"),
        ("mk_comms_lost", "Mission kill: comms lost (tower + SATCOM)"),
    ]
    L.append(f"### {sec}.1 Arm means (95 % CI: Student-t for continuous, Wilson for proportions)\n")
    L.append("| Metric | " + " | ".join(LABEL[a] for a in arms) + " |")
    L.append("|---" * (len(arms) + 1) + "|")
    summary = {}
    for k, nm in cont:
        cells = []
        for a in arms:
            v = [_get(r, k) for r in d[a].values()]
            v = [x for x in v if x is not None]
            if len(v) < 3:
                cells.append("n/a")
                continue
            t = mean_ci(np.array(v, float))
            summary[(a, k)] = t
            nd = 0 if "cost" in k else 3
            cells.append(_ci(t, nd) if nd else f"{t[0] / 1e6:.2f} M [{t[1] / 1e6:.2f}, {t[2] / 1e6:.2f}]")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    for k, nm in binary:
        cells = []
        for a in arms:
            v = [_get(r, k) for r in d[a].values()]
            v = [x for x in v if x is not None]
            if not v:
                cells.append("n/a")
                continue
            t = wilson_ci(int(np.sum(v)), len(v))
            summary[(a, k)] = t
            cells.append(_ci(t))
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    ev_keys = [
        "STRUCTURE_DESTROYED",
        "FIRE_START",
        "SECONDARY_DETONATION",
        "MAGAZINE_COOKOFF",
        "RED_DECOY_REJECTED",
        "SHORAD_BURST",
        "TRACK_CONFIRMED",
    ]
    for k in ev_keys:
        cells = [f"{np.mean([r['events'].get(k, 0) for r in d[a].values()]):.2f}" for a in arms]
        L.append(f"| mean # {k} events | " + " | ".join(cells) + " |")
    cells = [f"{np.mean([r.get('decoy_hits', 0) or 0 for r in d[a].values()]):.2f}" for a in arms]
    L.append("| mean # decoys hit (damage > 5 %) | " + " | ".join(cells) + " |")
    L.append("")
    L.append(
        f"### {sec}.2 Paired differences (row arm − column arm; 95 % paired-t CI on per-seed differences)\n"
    )
    keys = [
        "dal_sites_destroyed",
        "dal_value_destroyed",
        "strike_leak_frac_sites",
        "leaker_rate_sites",
        "cer",
        "mk_power",
        "mk_c2_degraded",
        "mk_comms_lost",
        "structure_cost_lost",
        "rec_base_mission_capability",
    ]
    L.append("| Contrast | " + " | ".join(keys) + " |")
    L.append("|---" * (len(keys) + 1) + "|")
    deltas = {}
    for a, b, nm in CONTRASTS:
        if a not in d or b not in d:
            continue
        cells = []
        for k in keys:
            r = paired(d, a, b, k)
            if r is None:
                cells.append("n/a")
                continue
            (m, lo, hi), _ = r
            deltas[(nm, k)] = (m, lo, hi)
            sig = " **" if (lo > 0 or hi < 0) else ""
            if "cost" in k:
                cells.append(f"{m / 1e6:+.2f} M [{lo / 1e6:+.2f}, {hi / 1e6:+.2f}]{sig}")
            else:
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{sig}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L.append("\n`**` = 95 % CI excludes 0.  Binary MOEs are differenced per seed (paired risk difference).\n")

    # --- charts
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, (k, nm) in zip(
        axes,
        [
            ("dal_sites_destroyed", "Site-DAL destroyed"),
            ("dal_value_destroyed", "DAL destroyed (own DAL)"),
            ("strike_leak_frac_sites", "Strike leak frac (sites)"),
            ("cer", "Cost-exchange ratio"),
        ],
    ):
        xs = np.arange(len(arms))
        m = [summary[(a, k)][0] for a in arms]
        lo = [summary[(a, k)][0] - summary[(a, k)][1] for a in arms]
        hi = [summary[(a, k)][2] - summary[(a, k)][0] for a in arms]
        ax.bar(xs, m, yerr=[lo, hi], capsize=4, color=["#999", "#3a6", "#8c8", "#36c", "#a5d"][: len(arms)])
        ax.set_xticks(xs, [LABEL[a].replace(" + ", "\n+ ").replace(", ", ",\n") for a in arms], fontsize=7)
        ax.set_title(nm, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"M5 DOE: arm means, 95 % CI (n = {n} CRN seeds) — comparative evidence, see Validity Envelope",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"doe_arms{('_' + tag) if tag else ''}.png", dpi=130)
    plt.close(fig)
    figs.append(f"doe_arms{('_' + tag) if tag else ''}.png")

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    con = [nm for _, _, nm in CONTRASTS]
    for ax, (k, nm) in zip(
        axes,
        [
            ("dal_sites_destroyed", "Δ site-DAL destroyed"),
            ("leaker_rate_sites", "Δ P(leaker, sites)"),
            ("mk_power", "Δ P(power mission kill)"),
            ("mk_c2_degraded", "Δ P(primary C2 lost)"),
        ],
    ):
        for i, c in enumerate(con):
            if (c, k) not in deltas:
                continue
            m, lo, hi = deltas[(c, k)]
            col = "#c33" if lo > 0 else ("#36c" if hi < 0 else "#777")
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=4)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(con)), con, fontsize=8)
        ax.set_title(nm, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(
        "M5 DOE: CRN-paired differences (95 % paired-t CI); red = worse for Blue, blue = better", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(OUT / f"doe_paired_deltas{('_' + tag) if tag else ''}.png", dpi=130)
    plt.close(fig)
    figs.append(f"doe_paired_deltas{('_' + tag) if tag else ''}.png")

    # per-structure damage FOB vs passive
    agg = {a: defaultdict(float) for a in ("fob", "fob_passive")}
    for a in agg:
        for r in d.get(a, {}).values():
            for k, v in (r.get("per_structure") or {}).items():
                agg[a][k] += v / max(len(d[a]), 1)
    names = sorted(
        set(agg["fob"]) | set(agg["fob_passive"]), key=lambda k: -(agg["fob"][k] + agg["fob_passive"][k])
    )
    names = names[:22]
    if names:
        fig, ax = plt.subplots(figsize=(11, 5))
        xs = np.arange(len(names))
        ax.bar(xs - 0.2, [agg["fob"][k] for k in names], 0.4, label="FOB Valley", color="#3a6")
        ax.bar(
            xs + 0.2, [agg["fob_passive"][k] for k in names], 0.4, label="FOB + passive defence", color="#36c"
        )
        ax.set_xticks(xs, names, rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("mean damage fraction per episode")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(
            "Where the damage lands: per-structure mean damage (decoys absorb strikes in the passive arm)"
        )
        fig.tight_layout()
        fig.savefig(OUT / f"structure_damage{('_' + tag) if tag else ''}.png", dpi=130)
        plt.close(fig)
        figs.append(f"structure_damage{('_' + tag) if tag else ''}.png")
    return {
        "n": n,
        "summary": {f"{a}|{k}": v for (a, k), v in summary.items()},
        "deltas": {f"{c}|{k}": v for (c, k), v in deltas.items()},
    }


def gauntlet_section(rows, L, figs):
    if not rows:
        return {}
    bases = [b for b in ("simple", "fob", "fob_passive") if any(r["base"] == b for r in rows)]
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["base"], r["plan"])][(r["order"], r["seed"])] = r
    n = min(len(v) for v in idx.values())
    m2 = json.loads((ROOT / "runs/m2_gauntlet/summary.json").read_text())
    hist = {h["generation"]: h for h in m2["history"]}
    champ_gen = max((h for h in m2["history"] if h["promoted"]), key=lambda h: h["generation"])
    L.append(f"## B. M2 champion vs Gen-1 on a FOB scenario variant (n = {n} order×seed episodes per cell)\n")
    L.append(
        "Blue orders: the three Tier-3 **Dev** orders (wcs / salvo / rails / epistemic / DAL weights "
        "unchanged), "
        "sites moved to the FOB positions of `fob_m5` (+ the FOB's organic base SHORAD), 200 s horizon (the "
        "base "
        "is ~1.5 km further east than the gauntlet base). Red plans resolve their class targets from noisy "
        "Tier-3 intel exactly as in the gauntlet. The sealed Held-Out suites / checksums / seeds are not "
        "used "
        "(`verify_manifest()` passes before every load).\n"
    )
    L.append(
        f"M2 reference (sealed Tier-3 Held-Out): Gen-1 {hist[1]['heldout_score']:.3f} "
        f"[{hist[1]['heldout_ci95'][0]:.3f}, {hist[1]['heldout_ci95'][1]:.3f}], champion "
        f"({champ_gen['candidate']}) {champ_gen['heldout_score']:.3f} "
        f"[{champ_gen['heldout_ci95'][0]:.3f}, {champ_gen['heldout_ci95'][1]:.3f}].\n"
    )
    L.append(
        "| Base | Gen-1 red_score | Champion red_score | Champion − Gen-1 (paired) | Δ red_score_sites "
        "(paired) "
        "| Δ site-DAL (paired) | Δ structure value lost (paired) |"
    )
    L.append("|---|---|---|---|---|---|---|")
    out = {}
    for b in bases:
        g, c = idx[(b, "gen01")], idx[(b, "champion")]
        keys = sorted(set(g) & set(c))

        def arr(dct, k, keys=keys):
            return np.array([float(dct[x].get(k) or 0.0) for x in keys])

        sg, sc = mean_ci(arr(g, "red_score")), mean_ci(arr(c, "red_score"))
        dd = paired_diff_ci(arr(c, "red_score"), arr(g, "red_score"))
        ds = paired_diff_ci(arr(c, "red_score_sites"), arr(g, "red_score_sites"))
        dsd = paired_diff_ci(arr(c, "dal_sites_destroyed"), arr(g, "dal_sites_destroyed"))
        dcost = paired_diff_ci(arr(c, "structure_cost_lost"), arr(g, "structure_cost_lost"))
        out[b] = {
            "gen01": sg,
            "champion": sc,
            "diff": dd,
            "diff_sites": ds,
            "diff_site_dal": dsd,
            "diff_struct_cost": dcost,
            "n": len(keys),
        }
        L.append(
            f"| {b} | {_ci(sg)} | {_ci(sc)} | {_ci(dd)} | {_ci(ds)} | {_ci(dsd)} | "
            f"{dcost[0] / 1e6:+.2f} M [{dcost[1] / 1e6:+.2f}, {dcost[2] / 1e6:+.2f}] |"
        )
    po = defaultdict(lambda: defaultdict(list))
    for (b, pl), dct in idx.items():
        for (o, _), r in dct.items():
            po[(b, o)][pl].append(r["red_score"])
    L.append("\nPer Blue order (mean red_score, Gen-1 → champion):\n")
    for (b, o), v in sorted(po.items()):
        L.append(f"- {b} / {o}: {np.mean(v['gen01']):.3f} → {np.mean(v['champion']):.3f}")
    L.append("")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labels = ["M2 Held-Out\n(gauntlet base)"] + [b.replace("_", " ") for b in bases]
    d0 = None
    for h in m2["history"]:
        if h["generation"] == champ_gen["generation"] and h.get("paired_diff_vs_champion"):
            d0 = h["paired_diff_vs_champion"]
    ref = champ_gen["heldout_score"] - hist[1]["heldout_score"]
    ax.errorbar(
        [0], [ref], fmt="s", color="#777", capsize=4, label="M2 held-out (unpaired difference of means)"
    )
    for i, b in enumerate(bases, start=1):
        m, lo, hi = out[b]["diff"]
        ax.errorbar(
            [i - 0.08],
            [m],
            yerr=[[m - lo], [hi - m]],
            fmt="o",
            color="#c33",
            capsize=4,
            label="red_score (paired)" if i == 1 else None,
        )
        m, lo, hi = out[b]["diff_sites"]
        ax.errorbar(
            [i + 0.08],
            [m],
            yerr=[[m - lo], [hi - m]],
            fmt="^",
            color="#36c",
            capsize=4,
            label="red_score_sites (paired)" if i == 1 else None,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("champion − Gen-1")
    ax.set_title("Does the M2 champion's edge survive on the FOB? (95 % CI)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "champion_vs_gen01_fob.png", dpi=130)
    plt.close(fig)
    figs.append("champion_vs_gen01_fob.png")
    _ = d0
    return {b: {k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items()} for b, o in out.items()}


def siting_section(L, figs):
    p = OUT / "siting.json"
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    L.append("## C. Structure masking and masking-aware sensor siting\n")
    L.append(
        "Coverage = fraction of cells 0.3–5 km from the site (all azimuths) where a target at the given AGL "
        "is "
        "visible (terrain + structures/walls; the same `ViewshedGrid` the engine uses). Layout: FOB + "
        "passive "
        "posture. Siting searches ±150 m (25 m lattice, ≥ 6 m clear of every footprint, inside the berm) "
        "and a "
        "+4 m mast option (penalised 0.002 / m).\n"
    )
    L.append(
        "| Site | role | 30 m AGL: no structures → with structures → sited | 60 m AGL: same | moved to (x, "
        "y, mast) |"
    )
    L.append("|---|---|---|---|---|")
    names = []
    for nm, r in s.items():
        a, b, c = r["nominal_coverage_no_structures"], r["nominal_coverage"], r["coverage"]
        L.append(
            f"| {nm} | {r['role']} | {a['30.0']:.3f} → {b['30.0']:.3f} → {c['30.0']:.3f} | "
            f"{a['60.0']:.3f} → {b['60.0']:.3f} → {c['60.0']:.3f} | ({r['x']:.0f}, {r['y']:.0f}, "
            f"{r['mast_m']:.0f} m) |"
        )
        names.append(nm)
    L.append("")
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(names))
    for j, (key, lab, col) in enumerate(
        [
            ("nominal_coverage_no_structures", "no structures", "#aaa"),
            ("nominal_coverage", "with structures (nominal site)", "#c33"),
            ("coverage", "masking-aware site", "#36c"),
        ]
    ):
        ax.bar(xs + (j - 1) * 0.27, [s[n][key]["30.0"] for n in names], 0.27, label=lab, color=col)
    ax.set_xticks(xs, names)
    ax.set_ylabel("coverage @ 30 m AGL (0.3–5 km)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Structure masking of low-level coverage and recovery by re-siting")
    fig.tight_layout()
    fig.savefig(OUT / "siting_coverage.png", dpi=130)
    plt.close(fig)
    figs.append("siting_coverage.png")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-sha", default=None)
    a = ap.parse_args()
    doe, gau = _rows("doe_rows.jsonl"), _rows("gauntlet_rows.jsonl")
    L = [
        "# M5 FOB Valley evaluation — base realism, passive defence, champion re-evaluation\n",
        "> **Comparative evidence under the stated sensor, kinematic, doctrinal and damage-model "
        "assumptions — "
        "not proof.** All numbers below are conditional on the Model Validity Envelope (end of report) and "
        "on "
        "illustrative, engagement-level hardness / fire / repair parameters.\n",
    ]
    figs: list[str] = []
    res = {"doe": doe_section(doe, L, figs) if doe else {}}
    dec = _rows("doe_rows_decap.jsonl")
    if dec:
        res["doe_decap"] = doe_section(
            dec,
            L,
            figs,
            tag="decap",
            sec="A′",
            raid_desc="Same 10 airframes re-tasked onto C2 / power / comms (TOC ×2, generator B ×2, "
            "generator A, comms tower, SATCOM ×2) so that the mission-kill MOEs are exercised; "
            "same CRN design.",
        )
    res["gauntlet"] = gauntlet_section(gau, L, figs)
    res["siting"] = siting_section(L, figs)
    bench = {
        k: (OUT / f"bench_{k}.txt").read_text()
        for k in ("before", "after")
        if (OUT / f"bench_{k}.txt").exists()
    }
    L.append("## D. Performance (`sim bench`, single core, telemetry off, full horizon)\n")
    for k, txt in bench.items():
        lines = [ln for ln in txt.splitlines() if "real-time" in ln or "=== Single" in ln]
        L.append(f"- **{k}**: " + "; ".join(ln.strip("= ") for ln in lines))
    L.append(
        "\n`before` = commit 1c6a326; `after` = this branch incl. merged main "
        "(m5-scale `capacity=auto` WorldState sizing) plus this branch's bit-identical hot-path "
        "changes (scalar bilinear DEM lookup, jammer-LOS-last, `math.sqrt` norms) on top of the "
        "extra M5 work (decoys, camo, structure-LOS seeker, site shielding). "
        "The FOB speed-up is therefore a combined effect; the simple base is unchanged within noise."
    )
    L.append("")
    L.append("## Charts\n")
    for f in figs:
        L.append(f"![{f}]({f})")
    L.append("")
    notes = ROOT / "scripts/m5_report_notes.md"
    if notes.exists():
        L.append(notes.read_text())
    L.append("## Model Validity Envelope\n")
    L.append("```\n" + VALIDITY_ENVELOPE + "```\n")
    L.append(
        "M5 additions to the envelope: (6) structures are oriented boxes, LOS occlusion is computed on the "
        "terrain grid (50 m) with bilinear lookup, so near-field (< ~100 m) shadows are smeared and "
        "destroyed "
        "structures keep occluding; (7) blast is Hopkinson-Cranz on box-surface distance with hardness-class "
        "probits and a height-weighted wall shadow (no reflection / channelling / fragments / structural "
        "response); (8) fires, cook-off, firefighting and repair times are illustrative engagement-level "
        "parameters; recovery hours are an analytic MOE, not simulated; (9) decoys / camouflage act only on "
        "the Red EO/IR terminal seeker (designated-object logic + recognition range), not on Red pre-mission "
        "intel, which is a fixed aim point ± N(0, 30 m).\n"
    )
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    files = [
        "scenarios/fob_m5.yaml",
        "scenarios/bases/fob_valley.yaml",
        "scenarios/bases/postures/passive_defense.yaml",
        "scenarios/m5/siting_overrides.yaml",
        "scenarios/gauntlet/MANIFEST.sha256",
        "scenarios/gauntlet/tier3_dev.yaml",
        "runs/m5_fob_eval/inputs/champion_plan.yaml",
        "runs/m5_fob_eval/inputs/gen01_tune.json",
    ]
    import numpy
    import scipy

    prov = {
        "git_sha_report": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_sha_episodes": a.run_sha,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "inputs_sha256": {f: _sha(ROOT / f) for f in files if (ROOT / f).exists()},
        "doe": {
            "episodes": len(doe),
            "seed_base": 51_000,
            "arms": ARMS,
            "aim_sigma_m": 30.0,
            "wall_s_total": float(sum(r.get("wall_s", 0) for r in doe)),
        },
        "gauntlet_variant": {
            "episodes": len(gau),
            "seed_base": 52_000,
            "orders_from": "tier3_dev (read-only)",
            "sealed_heldout_used": False,
            "wall_s_total": float(sum(r.get("wall_s", 0) for r in gau)),
        },
        "ci_methods": {
            "paired": "Student-t on CRN-paired per-seed differences (io.metrics.paired_diff_ci)",
            "continuous": "Student-t (io.metrics.mean_ci)",
            "proportion": "Wilson (io.metrics.wilson_ci)",
        },
        "commands": [
            "python scripts/m5_siting.py",
            "python scripts/m5_fob_eval.py doe --seeds 160 --workers 8",
            "python scripts/m5_fob_eval.py gauntlet --seeds 50 --workers 8",
            "python scripts/m5_report.py",
        ],
        "figures": figs,
        "results": res,
        "validity_envelope": "io.metrics.VALIDITY_ENVELOPE (printed in REPORT.md)",
    }
    (OUT / "provenance.json").write_text(
        json.dumps(prov, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    )
    print(VALIDITY_ENVELOPE)
    print(f"wrote {OUT / 'REPORT.md'} ({len(figs)} charts)")


if __name__ == "__main__":
    _ = yaml
    main()
