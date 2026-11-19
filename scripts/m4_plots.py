"""M4 plots: PPO learning curve (rolling mean red_score with the scripted / no-evasion eval means as
references)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/m4/ppo")
rows = list(csv.DictReader((out / "learning_curve.csv").open()))
ts = np.array([float(r["timesteps"]) for r in rows])
sc = np.array([float(r["red_score"]) for r in rows])
w = 40
roll = np.convolve(sc, np.ones(w) / w, mode="valid") if len(sc) >= w else sc
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(ts, sc, s=4, alpha=0.25, color="grey", label="training episode (Tier-3 Dev, stochastic policy)")
ax.plot(ts[w - 1 :] if len(sc) >= w else ts, roll, color="C3", lw=2, label=f"rolling mean ({w} episodes)")
dev = out / "eval_dev.json"
if dev.exists():
    d = json.loads(dev.read_text())["metrics"]["red_score"]
    for k, c in (("none", "C0"), ("scripted", "C2"), ("ppo", "C1")):
        lab = "final PPO (deterministic)" if k == "ppo" else f"{k} evasion"
        ax.axhline(d[k][0], color=c, ls="--", label=f"{lab}, Dev eval seeds: {d[k][0]:.3f}")
ax.set_xlabel("agent timesteps (5 Hz decisions, parameter-shared over 4 Red platforms)")
ax.set_ylabel("episode red_score")
ax.set_title("M4 PPO local evasion — learning curve (comparative evidence under the Model Validity Envelope)")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(out / "learning_curve.png", dpi=130)
print("wrote", out / "learning_curve.png")
