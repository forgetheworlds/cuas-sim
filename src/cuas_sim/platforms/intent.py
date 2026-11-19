"""Platform-agnostic tactical intent issued by policies (SPEC §4)."""

from __future__ import annotations

from dataclasses import dataclass

from cuas_sim.core.enums import AltMode


@dataclass
class Intent:
    desired_heading_rad: float = 0.0
    desired_alt_m: float = 1000.0
    alt_mode: int = int(AltMode.ASL)
    desired_speed_mps: float = 40.0
    maneuver_mode: str = "cruise"
    # Optional commanded flight-path angle (rad, +up) used in terminal "dive" mode so a
    # strike can commit to a geometric dive instead of the cruise climb/sink-rate limiter.
    gamma_cmd_rad: float | None = None
