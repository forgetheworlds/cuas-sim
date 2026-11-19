"""Unit cost table (USD / budget points) — SPEC §6.2."""

from __future__ import annotations

DEFAULT_COSTS: dict[str, float] = {
    "AIR_FIXED_WING": 18_000.0,
    "AIR_QUADCOPTER": 8_000.0,
    "AIR_INTERCEPTOR": 25_000.0,
    "RADAR_SITE": 250_000.0,
    "LAUNCHER_SITE": 180_000.0,
    "SHORAD_SITE": 320_000.0,
    "ESM_SITE": 90_000.0,
    "EO_IR_SITE": 70_000.0,
    "JAMMER_SITE": 120_000.0,
    "DEFENDED_ASSET": 500_000.0,
    "SHORAD_BURST": 500.0,
    "DECOY": 3_000.0,
}
