"""Fast 2D Matplotlib elevation / trajectory diagnostics (Milestone 0)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectories(
    terrain, trajectories: dict[int, np.ndarray], out_path: Path, title: str = "M0 trajectories"
) -> Path:
    """``trajectories``: entity_id -> (T,3) ENU positions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs, ys = terrain.grid_coords()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    im = ax.imshow(
        terrain.z.T,
        origin="lower",
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap="terrain",
        aspect="equal",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, label="elev ASL [m]")
    for eid, traj in trajectories.items():
        ax.plot(traj[:, 0], traj[:, 1], lw=1.5, label=f"id {eid}")
        ax.scatter(traj[0, 0], traj[0, 1], marker="o", s=20)
        ax.scatter(traj[-1, 0], traj[-1, 1], marker="x", s=30)
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(title + " — plan view")
    ax.legend(fontsize=7, loc="upper right")

    ax2 = axes[1]
    for eid, traj in trajectories.items():
        ground = np.array([terrain.elevation(x, y) for x, y in traj[:, :2]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))])
        ax2.plot(s, traj[:, 2], label=f"id {eid} ASL")
        ax2.plot(s, ground, ls="--", alpha=0.5, label=f"id {eid} terrain")
    ax2.set_xlabel("ground-track distance [m]")
    ax2.set_ylabel("altitude ASL [m]")
    ax2.set_title("Elevation profile")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
