"""Shared integer enums for slot metadata (importable by policies; contains no state)."""

from __future__ import annotations

from enum import IntEnum


class Team(IntEnum):
    BLUE = 0
    RED = 1


class PlatformType(IntEnum):
    NONE = -1
    FIXED_WING = 0
    QUAD = 1
    INTERCEPTOR = 2
    STATIC = 3
    UGV_W = 4
    UGV_T = 5


class Role(IntEnum):
    NONE = 0
    STRIKE = 1
    ISR = 2
    DECOY = 3
    RADAR_SITE = 10
    LAUNCHER_SITE = 11
    DEFENDED_ASSET = 12
    SHORAD_SITE = 13
    ESM_SITE = 14
    EO_IR_SITE = 15
    JAMMER_SITE = 16
    INTERCEPTOR = 20


class Mode(IntEnum):
    """Per-slot ``active_mode`` (telemetry)."""

    INACTIVE = 0
    STOWED = 1  # interceptor in magazine
    CRUISE = 2
    TERMINAL_DIVE = 3
    MIDCOURSE = 4  # interceptor guided by Blue EKF track
    SEEKER = 5  # interceptor on terminal seeker
    DESTROYED = 9


class AltMode(IntEnum):
    ASL = 0
    AGL = 1


class WCS(IntEnum):
    WEAPONS_HOLD = 0
    WEAPONS_TIGHT = 1
    WEAPONS_FREE = 2
