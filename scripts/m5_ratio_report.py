"""Build runs/m5_scale/REPORT.md: Blue sized to the raid (defense_scaling ratio) vs the fixed fob_m5 laydown.

Inputs (scripts/m5_scale_eval.py, CRN seeds 1..30 shared by every arm):
  runs/m5_scale/eval_ratio.jsonl   --arm ratio  (scenario defaults: 2 interceptors / threat, 30 gun rounds / threat)
  runs/m5_scale/eval_fixed.jsonl   --arm fixed  (defense_scaling.mode=fixed: 2 guns x 252 rds, 4 interceptor rails)
  runs/m5_scale/sweep_ipt.jsonl    --arm ipt0.5 --sizes 60
  runs/m5_scale/sweep_ipt1.jsonl   --arm ipt1.0 --sizes 60
Usage: .venv/bin/python scripts/m5_ratio_report.py
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cuas_sim.io.metrics import VALIDITY_ENVELOPE, mean_ci, paired_diff_ci  # noqa: E402

D = "runs/m5_scale"
SIZES = (30, 60, 120)


def load(path):
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[r["size"]][r["seed"]] = r
    return by


ARMS = {"ratio": load(f"{D}/eval_ratio.jsonl"), "fixed": load(f"{D}/eval_fixed.jsonl")}
SWEEP = {0.5: load(f"{D}/sweep_ipt.jsonl")[60], 1.0: load(f"{D}/sweep_ipt1.jsonl")[60], 2.0: ARMS["ratio"][60]}
seeds = sorted(set.intersection(*[set(ARMS[a][n]) for a in ARMS for n in SIZES], *[set(v) for v in SWEEP.values()]))
NS = len(seeds)


def val(r, k):
    if k == "shot_frac":
        return r["red_shot_down"] / r["n_red"]
    if k == "alive_frac":
        return r["red_alive"] / r["n_red"]
    if k == "detonations":
        return r["n_events"]["WARHEAD_DETONATION"]
    if k == "ix_fired":
        return r["n_events"]["INTERCEPTOR_LAUNCH"]
    if k == "rounds_per_kill":
        kills = sum(v["shot"] for v in r["per_type"].values())
        return r["gun_rounds_fired"] / max(kills, 1)
    return float(r[k])


def arr(rows, k):
    return np.array([val(rows[s], k) for s in seeds], float)


METRICS = [
    ("dal_value_destroyed", "DAL value destroyed (fraction)", "{:.3f}"),
    ("strike_leak_frac", "Strike leak fraction (reached terminal envelope)", "{:.3f}"),
    ("detonations", "Warhead detonations (count)", "{:.1f}"),
    ("shot_frac", "Fraction of Red shot down", "{:.3f}"),
    ("alive_frac", "Fraction of Red alive at end", "{:.3f}"),
    ("ix_fired", "Interceptors launched", "{:.1f}"),
    ("interceptor_magazine_frac", "Interceptors expended / inventory", "{:.2f}"),
    ("gun_rounds_fired", "Gun rounds fired", "{:,.0f}"),
    ("gun_magazine_frac", "Gun rounds fired / ready rounds", "{:.2f}"),
    ("blue_munitions_cost", "Blue munitions spent (USD)", "{:,.0f}"),
    ("munitions_exchange_ratio", "Munitions exchange ratio (Blue $ spent / Red $ shot down)", "{:.2f}"),
    ("cer", "CER ((Blue assets lost + munitions) / Red raid cost)", "{:.2f}"),
]


def cell(x, fmt):
    m, lo, hi = mean_ci(x)
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def inv_line(rows):
    r = rows[seeds[0]]["inventory"]
    return f"{r['interceptors']} interceptors, {r['guns']} guns ({r['gun_ready_rounds']:,} ready rds), {r['jammers']} jammers"


sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
L = [
    "# M5-scale: saturation raids against the FOB, with Blue sized to the raid",
    "",
    "**Framing.** Comparative evidence under the Model Validity Envelope below and the open-source calibration in "
    "[`docs/CALIBRATION.md`](../../docs/CALIBRATION.md), not proof and not a prediction for any real site. The FOB "
    "is fictional.",
    "",
    f"Provenance: git `{sha}`, scenarios `scenarios/saturation_{{30,60,120}}.yaml` (`scripts/m5_scale_build.py`), "
    f"CRN master seeds 1..{NS} shared by every arm and raid size, 300 s episodes, 50 Hz, `calibration: osint_2026`. "
    "Rows: `eval_ratio.jsonl`, `eval_fixed.jsonl`, `sweep_ipt*.jsonl`; rebuild with `scripts/m5_scale_eval.py --arm "
    "ratio|fixed|ipt<x>` then `.venv/bin/python scripts/m5_ratio_report.py`.",
    "",
    "Raid mix per size: ~40% Shahed-136-class OWA (half high with a steep terminal dive, half low), ~35% Gerbera-class "
    "decoys, ~20% FPV (1/3 fiber-optic), Lancet-class LM from N=60; 3 axes, waves at 0/40/80 s.",
    "",
    "## What changed",
    "",
    "Before, Blue had the same inventory at every raid size: 2 × 35 mm guns with 252 ready rounds each and 4 "
    "Coyote-class interceptors. That is 1 interceptor per 7.5 attackers at N=30 and 1 per 30 at N=120. Now the "
    "saturation scenarios carry a `defense_scaling` block (`mode: ratio`) that sizes Blue to the raid. The defaults "
    "are:",
    "- 2 interceptors per fixed-wing threat, with decoys counted as threats (the planning baseline of two "
    "interceptors per Shahed).",
    "- FS-LIDS 4-round launchers, each holding 5 reloads (24 rounds per launcher), with a 120 s reload.",
    "- 30 gun rounds per air threat (Gepard reporting gives 20–40 rounds per Shahed), on 252-round guns.",
    "- 1 jammer per 40 threats.",
    "",
    "Sources and caps are in [`docs/CALIBRATION.md`](../../docs/CALIBRATION.md#defence-sizing-ratios-defense_scaling). "
    "Every value can be changed in the YAML or with `--set defense_scaling.<key>=<value>`. "
    "Added launchers, guns and jammers are sited deterministically on the base, off structure footprints.",
    "",
    "| Raid | Ratio inventory | Fixed inventory |",
    "|---|---|---|",
]
for n in SIZES:
    L.append(f"| N={n} | {inv_line(ARMS['ratio'][n])} | {inv_line(ARMS['fixed'][n])} |")
L += ["", f"## Ratio defaults vs fixed inventory (mean [95% CI], n = {NS} CRN seeds)", ""]
L += ["| Metric | " + " | ".join(f"N={n} ratio | N={n} fixed" for n in SIZES) + " |",
      "|---|" + "---|" * (2 * len(SIZES))]
for k, lab, fmt in METRICS:
    cells = []
    for n in SIZES:
        cells += [cell(arr(ARMS["ratio"][n], k), fmt), cell(arr(ARMS["fixed"][n], k), fmt)]
    L.append(f"| {lab} | " + " | ".join(cells) + " |")
L += ["", "### Paired differences, ratio − fixed (same seeds)", "",
      "| Metric | " + " | ".join(f"N={n}" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
HEAD = [("dal_value_destroyed", "{:+.3f}"), ("strike_leak_frac", "{:+.3f}"), ("detonations", "{:+.1f}"),
        ("shot_frac", "{:+.3f}"), ("munitions_exchange_ratio", "{:+.2f}"), ("cer", "{:+.2f}")]
labels = dict((k, lab) for k, lab, _ in METRICS)
diffs = {}
for k, fmt in HEAD:
    cells = []
    for n in SIZES:
        d = paired_diff_ci(arr(ARMS["ratio"][n], k), arr(ARMS["fixed"][n], k))
        diffs[(k, n)] = d
        cells.append(f"{fmt.format(d[0])} [{fmt.format(d[1])}, {fmt.format(d[2])}]")
    L.append(f"| {labels[k]} | " + " | ".join(cells) + " |")

# per-class kills
L += ["", "### By attacker class (pooled over seeds: shot down / launched; ratio vs fixed)", "",
      "| Class | " + " | ".join(f"N={n}" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
classes = sorted({c for n in SIZES for s in seeds for c in ARMS["ratio"][n][s]["per_type"]})
for c in classes:
    cells = []
    for n in SIZES:
        out = []
        for a in ("ratio", "fixed"):
            tot = sum(ARMS[a][n][s]["per_type"].get(c, {}).get("n", 0) for s in seeds)
            sh = sum(ARMS[a][n][s]["per_type"].get(c, {}).get("shot", 0) for s in seeds)
            out.append(f"{sh / tot:.2f}" if tot else "—")
        cells.append(f"{out[0]} vs {out[1]}")
    L.append(f"| `{c}` | " + " | ".join(cells) + " |")

# sweep
L += ["", f"## Interceptors-per-threat sweep at N=60 (gun / jammer ratios at defaults; n = {NS} CRN seeds)", "",
      "| interceptors_per_threat | Inventory | DAL destroyed | Strike leak | Red shot down | Interceptors launched | "
      "Interceptors expended / inventory | Munitions exchange | Δ DAL vs 2.0 (paired) |",
      "|---|---|---|---|---|---|---|---|---|"]
ref = arr(SWEEP[2.0], "dal_value_destroyed")
for ipt in sorted(SWEEP):
    rows = SWEEP[ipt]
    d = paired_diff_ci(arr(rows, "dal_value_destroyed"), ref)
    dd = "—" if ipt == 2.0 else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    L.append(f"| {ipt:g} | {rows[seeds[0]]['inventory']['interceptors']} interceptors | "
             f"{cell(arr(rows, 'dal_value_destroyed'), '{:.3f}')} | {cell(arr(rows, 'strike_leak_frac'), '{:.3f}')} | "
             f"{cell(arr(rows, 'shot_frac'), '{:.3f}')} | {cell(arr(rows, 'ix_fired'), '{:.1f}')} | "
             f"{cell(arr(rows, 'interceptor_magazine_frac'), '{:.2f}')} | "
             f"{cell(arr(rows, 'munitions_exchange_ratio'), '{:.2f}')} | {dd} |")
fx = ARMS["fixed"][60]
L.append(f"| fixed (4 rails) | 4 interceptors, 2 guns | {cell(arr(fx, 'dal_value_destroyed'), '{:.3f}')} | "
         f"{cell(arr(fx, 'strike_leak_frac'), '{:.3f}')} | {cell(arr(fx, 'shot_frac'), '{:.3f}')} | "
         f"{cell(arr(fx, 'ix_fired'), '{:.1f}')} | {cell(arr(fx, 'interceptor_magazine_frac'), '{:.2f}')} | "
         f"{cell(arr(fx, 'munitions_exchange_ratio'), '{:.2f}')} | — |")
L += ["", "Rows with ratio < 2 still carry the default gun and jammer scaling (8 guns and 2 jammers at N=60), so the "
      "sweep isolates the interceptor ratio.", ""]

# ---------------- charts
C = {"ratio": "#1f77b4", "fixed": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for i, (k, lab) in enumerate([("dal_value_destroyed", "DAL value destroyed"), ("shot_frac", "Fraction of Red shot down"),
                              ("strike_leak_frac", "Strike leak fraction")]):
    for j, a in enumerate(("fixed", "ratio")):
        ms = [mean_ci(arr(ARMS[a][n], k)) for n in SIZES]
        x = np.array(SIZES) + (j - 0.5) * 4
        ax[i].errorbar(x, [m[0] for m in ms], yerr=[[m[0] - m[1] for m in ms], [m[2] - m[0] for m in ms]],
                       marker="o", capsize=4, color=C[a],
                       label="fixed inventory (2 guns, 4 interceptors)" if a == "fixed" else "sized to raid (defaults)")
    ax[i].set_xticks(SIZES)
    ax[i].set_xlabel("Raid size (attackers)")
    ax[i].set_title(lab)
    ax[i].grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.suptitle(f"Fixed vs raid-sized Blue inventory (mean, 95% CI, {NS} CRN seeds). Comparative, not proof.", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/ratio_vs_fixed.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
xs = sorted(SWEEP)
for i, (k, lab) in enumerate([("dal_value_destroyed", "DAL value destroyed"), ("shot_frac", "Fraction of Red shot down"),
                              ("interceptor_magazine_frac", "Interceptors expended / inventory")]):
    ms = [mean_ci(arr(SWEEP[x], k)) for x in xs]
    ax[i].errorbar(xs, [m[0] for m in ms], yerr=[[m[0] - m[1] for m in ms], [m[2] - m[0] for m in ms]], marker="o",
                   capsize=4, color=C["ratio"], label="sized to raid")
    m, lo, hi = mean_ci(arr(ARMS["fixed"][60], k))
    ax[i].axhspan(lo, hi, color=C["fixed"], alpha=0.15)
    ax[i].axhline(m, color=C["fixed"], ls="--", label="fixed inventory")
    ax[i].set_xticks(xs)
    ax[i].set_xlabel("interceptors_per_threat (N=60)")
    ax[i].set_title(lab)
    ax[i].grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.suptitle(f"Interceptor ratio sweep at N=60 (mean, 95% CI, {NS} CRN seeds). Comparative, not proof.", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/ratio_sweep_n60.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for j, a in enumerate(("fixed", "ratio")):
    x = np.array(SIZES) + (j - 0.5) * 4
    g = [mean_ci(arr(ARMS[a][n], "gun_magazine_frac")) for n in SIZES]
    ix = [mean_ci(arr(ARMS[a][n], "interceptor_magazine_frac")) for n in SIZES]
    ax[0].plot(x, [m[0] for m in g], "o-", color=C[a], label=f"{a}: gun rounds / ready")
    ax[0].plot(x, [m[0] for m in ix], "s--", color=C[a], label=f"{a}: interceptors / inventory")
    me = [mean_ci(arr(ARMS[a][n], "munitions_exchange_ratio")) for n in SIZES]
    ax[1].errorbar(x, [m[0] for m in me], yerr=[[m[0] - m[1] for m in me], [m[2] - m[0] for m in me]], marker="o",
                   capsize=4, color=C[a], label=a)
ax[0].set_title("Magazine use (1.0 = ran dry)")
ax[1].set_title("Blue munitions $ / Red $ shot down")
for a_ in ax:
    a_.set_xticks(SIZES)
    a_.set_xlabel("Raid size")
    a_.grid(alpha=0.3)
    a_.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{D}/ratio_magazine_cost.png", dpi=120)
plt.close(fig)

L += ["![Fixed vs raid-sized inventory](ratio_vs_fixed.png)", "", "![Interceptor ratio sweep](ratio_sweep_n60.png)", "",
      "![Magazine use and cost exchange](ratio_magazine_cost.png)", ""]
L += ["## Findings (comparative, this laydown only)", "", "FINDINGS_PLACEHOLDER", ""]
old = open(f"{D}/REPORT_fixed_inventory.md").read()
a, b = old.index("## Results"), old.index("## Scale benchmark")
L += ["## Previous fixed-inventory results (as first published)", "",
      "These were produced before `defense_scaling` existed (git `34589a3`), with the fixed fob_m5 laydown at "
      "every raid size. The archived report is [REPORT_fixed_inventory.md](REPORT_fixed_inventory.md). "
      "The `fixed` arm above re-runs that laydown on the current code with the same seeds.", ""]
L += ["#" + ln if ln.startswith("#") else ln for ln in old[a:b].splitlines()]
prev = load(f"{D}/eval.jsonl")
same = [prev[n][s]["dal_value_destroyed"] == ARMS["fixed"][n][s]["dal_value_destroyed"]
        for n in SIZES for s in seeds if s in prev[n]]
L += [f"Reproduction check: the `fixed` arm on the current code matches the published per-seed DAL value on "
      f"{sum(same)}/{len(same)} (size, seed) pairs.", ""]
L += ["## Model Validity Envelope", "", "```", VALIDITY_ENVELOPE.strip(), "```", "",
      "Additional caveats:",
      "1. Airframe and effector parameters are open-source *class* values, and several are assumptions "
      "(docs/CALIBRATION.md).",
      "2. The sizing ratios are planning heuristics. Launcher reload time, jammer density, caps and siting are "
      "assumptions.",
      "3. Red's raid is scripted and does not adapt to the larger defence.",
      "4. Blue fire control assigns one interceptor per track (shoot-look-shoot). There is no operator saturation, "
      "and the gun fire-control radars are independent per gun.",
      "5. Results come from one fictional FOB laydown, so they compare arms on this laydown only.",
      "6. Inventory cost (launchers and guns bought) is not in CER; only munitions spent and assets lost are."]
open(f"{D}/REPORT.md", "w").write("\n".join(L) + "\n")
json.dump({f"{k}@{n}": v for (k, n), v in diffs.items()}, open(f"{D}/ratio_summary.json", "w"), indent=1)
print("wrote", f"{D}/REPORT.md")
