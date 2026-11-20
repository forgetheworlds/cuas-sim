"""Truth-isolated perception, observation, effector, and intent contracts.

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EsmBearing:
    """Passive RF ESM line-of-bearing measurement."""

    t: float
    receiver_slot: int
    bearing_rad: float
    elevation_rad: float
    sigma_rad: float
    signal_strength: float


@dataclass(frozen=True)
class TacticalPicture:
    """Double-buffered team tactical picture published by tracker, read 1 tick later."""

    t_published: float
    track_id: NDArray[np.int32]  # (n,)
    pos: NDArray[np.float64]  # (n, 3) estimates at t_update
    vel: NDArray[np.float64]  # (n, 3) estimates at t_update
    cov_pos: NDArray[np.float64]  # (n, 3, 3)
    t_update: NDArray[np.float64]  # (n,)
    t_authorized: NDArray[np.float64]  # (n,) inf if not yet authorized
    confirmed: NDArray[np.bool_]  # (n,)
    is_false_track: NDArray[np.bool_] | None = None
    assigned_effector: NDArray[np.int32] | None = None
    est_rcs_m2: NDArray[np.float64] | None = None
    confidence: NDArray[np.float64] | None = None
    is_decoy: NDArray[np.bool_] | None = None
    esm_bearings: tuple[EsmBearing, ...] = ()

    def __post_init__(self) -> None:
        n = int(self.track_id.shape[0])
        if self.is_false_track is None:
            object.__setattr__(self, "is_false_track", np.zeros(n, dtype=np.bool_))
        if self.assigned_effector is None:
            object.__setattr__(self, "assigned_effector", np.full(n, -1, dtype=np.int32))
        if self.est_rcs_m2 is None:
            object.__setattr__(self, "est_rcs_m2", np.zeros(n, dtype=np.float64))
        if self.confidence is None:
            object.__setattr__(self, "confidence", np.ones(n, dtype=np.float64))
        if self.is_decoy is None:
            object.__setattr__(self, "is_decoy", np.zeros(n, dtype=np.bool_))

    @classmethod
    def empty(cls, t: float = 0.0) -> TacticalPicture:
        """Create an empty TacticalPicture at timestamp t."""
        return cls(
            t_published=float(t),
            track_id=np.zeros(0, dtype=np.int32),
            pos=np.zeros((0, 3), dtype=np.float64),
            vel=np.zeros((0, 3), dtype=np.float64),
            cov_pos=np.zeros((0, 3, 3), dtype=np.float64),
            t_update=np.zeros(0, dtype=np.float64),
            t_authorized=np.zeros(0, dtype=np.float64),
            confirmed=np.zeros(0, dtype=np.bool_),
            is_false_track=np.zeros(0, dtype=np.bool_),
            assigned_effector=np.zeros(0, dtype=np.int32),
            est_rcs_m2=np.zeros(0, dtype=np.float64),
            confidence=np.zeros(0, dtype=np.float64),
            is_decoy=np.zeros(0, dtype=np.bool_),
            esm_bearings=(),
        )

    def extrapolate(self, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Constant-velocity extrapolation of track positions and velocities to time t."""
        if self.track_id.shape[0] == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
            )
        dt = np.maximum(0.0, float(t) - self.t_update)[:, None]
        return self.pos + self.vel * dt, self.vel.copy()


@dataclass(frozen=True)
class OwnshipObs:
    """Truth-isolated ownship observation table built strictly from nav_state & receivers."""

    slots: NDArray[np.int32]
    nav_pos: NDArray[np.float64]
    nav_vel: NDArray[np.float64]
    energy: NDArray[np.float32]
    rwr_state: NDArray[np.int8]
    rwr_bearing_rad: NDArray[np.float32]
    comms_linked: NDArray[np.bool_]
    t: float
    agl_m: NDArray[np.float32] | None = None  # (n,)
    terrain_ahead_m: NDArray[np.float32] | None = None  # (n, 2) rel. elev +150m/+350m
    role: NDArray[np.int8] | None = None  # (n,)


@dataclass(frozen=True)
class SwarmOrder:
    """Swarm leader order broadcast to followers."""

    issuer_slot: int
    target_xy: tuple[float, float]
    flank_offset_m: float = 0.0
    posture: int = 2  # 0=HOLD, 1=FLANK, 2=ATTACK
    t_issued: float = 0.0
    valid: bool = True


@dataclass(frozen=True)
class EffectorView:
    """Perception-side view of an effector passed to can_engage and fire control."""

    slot: int
    kind: str
    pos: NDArray[np.float64]
    ammo: int
    cooldown_s: float
    r_min_m: float
    r_max_m: float
    alt_min_m: float
    alt_max_m: float
    in_flight_by_track: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Intent:
    """Immutable snapshot of platform-agnostic tactical intent arrays."""

    heading_rad: NDArray[np.float64]
    alt_m: NDArray[np.float64]
    alt_mode: NDArray[np.int8]
    speed_mps: NDArray[np.float64]
    maneuver_mode: NDArray[np.int8]


@dataclass
class IntentBuffers:
    """Preallocated mutable intent arrays written by policies at 10 Hz."""

    heading_rad: NDArray[np.float64]
    alt_m: NDArray[np.float64]
    alt_mode: NDArray[np.int8]
    speed_mps: NDArray[np.float64]
    maneuver_mode: NDArray[np.int8]

    @classmethod
    def create(cls, n_slots: int = 64) -> IntentBuffers:
        return cls(
            heading_rad=np.zeros(n_slots, dtype=np.float64),
            alt_m=np.zeros(n_slots, dtype=np.float64),
            alt_mode=np.zeros(n_slots, dtype=np.int8),
            speed_mps=np.zeros(n_slots, dtype=np.float64),
            maneuver_mode=np.zeros(n_slots, dtype=np.int8),
        )

    def reset(self) -> None:
        self.heading_rad.fill(0.0)
        self.alt_m.fill(0.0)
        self.alt_mode.fill(0)
        self.speed_mps.fill(0.0)
        self.maneuver_mode.fill(0)

    def snapshot(self) -> Intent:
        return Intent(
            heading_rad=self.heading_rad.copy(),
            alt_m=self.alt_m.copy(),
            alt_mode=self.alt_mode.copy(),
            speed_mps=self.speed_mps.copy(),
            maneuver_mode=self.maneuver_mode.copy(),
        )


@dataclass(frozen=True)
class GateResult:
    """Output of unified engagement gate can_engage(...)."""

    ok: bool
    reason: str
    range_m: float


@dataclass(frozen=True)
class LaunchOrder:
    """Fire control effector assignment command."""

    effector_slot: int
    track_id: int
