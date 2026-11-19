"""Preallocated WorldState (default 64 slots, capacity configurable since M5-scale) and deterministic reset (SPEC §7.1).

Ground-truth kinematics live here.  Policies and Blue fire control must never import this
module (import-linter contract in pyproject.toml).

Fields beyond the SPEC §7.1 table are explicit, documented extensions needed by M0 models:
``throttle`` (fixed-wing throttle lag state), ``accel_lat`` (achieved interceptor lateral
acceleration, autopilot-lag state), ``mode`` (telemetry ``active_mode``), ``alt_agl_cmd``; M1 adds
``dal_weight`` (BlueDefenseOrder DAL weights per site).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from cuas_sim.core.enums import Mode, PlatformType

MAX_SLOTS = 64  # default capacity (M0-M5 scenarios); large raids size the pool via ScenarioConfig.capacity

_SHAPES: dict[str, tuple] = {}


def _z(shape, dtype):
    """Slot-indexed array field: ``shape`` uses MAX_SLOTS as the slot axis; re-sized to ``capacity`` at init."""
    tail = tuple(shape[1:]) if isinstance(shape, tuple) else ()
    return field(default=None, metadata={"tail": tail, "dtype": dtype, "fill": 0})


@dataclass
class WorldState:
    capacity: int = MAX_SLOTS
    t: float = 0.0
    step_idx: int = 0
    # Ground truth kinematics (ENU m, rad) -- NEVER imported by policies
    pos: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    vel: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    rpy: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    speed: np.ndarray = _z(MAX_SLOTS, np.float64)
    load_factor_g: np.ndarray = _z(MAX_SLOTS, np.float64)
    # Ownship navigation estimate
    nav_pos: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    nav_vel: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    gnss_jammed: np.ndarray = _z(MAX_SLOTS, bool)
    # Status / resources
    allocated: np.ndarray = _z(MAX_SLOTS, bool)
    alive: np.ndarray = _z(MAX_SLOTS, bool)
    hp: np.ndarray = _z(MAX_SLOTS, np.float32)
    energy: np.ndarray = _z(MAX_SLOTS, np.float32)
    ammo: np.ndarray = _z(MAX_SLOTS, np.int32)
    cooldown_s: np.ndarray = _z(MAX_SLOTS, np.float32)
    burn_time_s: np.ndarray = _z(MAX_SLOTS, np.float32)
    # Receivers / links
    rwr_state: np.ndarray = _z(MAX_SLOTS, np.int8)
    rwr_bearing_rad: np.ndarray = _z(MAX_SLOTS, np.float32)
    comms_linked: np.ndarray = _z(MAX_SLOTS, bool)
    emitting_rf: np.ndarray = _z(MAX_SLOTS, bool)
    # Fixed episode metadata
    team: np.ndarray = _z(MAX_SLOTS, np.int8)
    platform_type: np.ndarray = field(default=None, metadata={"tail": (), "dtype": np.int8, "fill": -1})
    role: np.ndarray = _z(MAX_SLOTS, np.int8)
    base_rcs_m2: np.ndarray = _z(MAX_SLOTS, np.float32)
    micro_doppler_rcs: np.ndarray = _z(MAX_SLOTS, np.float32)
    bounding_radius_m: np.ndarray = _z(MAX_SLOTS, np.float32)
    warhead_mass_kg: np.ndarray = _z(MAX_SLOTS, np.float32)
    unit_cost: np.ndarray = _z(MAX_SLOTS, np.float32)
    vuln_class: np.ndarray = _z(MAX_SLOTS, np.int8)  # 0=soft, 1=hardened
    # --- documented M0 extensions ---
    throttle: np.ndarray = _z(MAX_SLOTS, np.float64)
    accel_lat: np.ndarray = _z((MAX_SLOTS, 3), np.float64)
    mode: np.ndarray = _z(MAX_SLOTS, np.int8)
    flight_time_s: np.ndarray = _z(MAX_SLOTS, np.float32)
    # M1 extension: Defended Asset List weight per Blue static site (0 = not a DAL asset)
    dal_weight: np.ndarray = _z(MAX_SLOTS, np.float32)

    def __post_init__(self) -> None:
        n = int(self.capacity)
        if n < 1:
            raise ValueError("WorldState capacity must be >= 1")
        for f in fields(self):
            md = f.metadata
            if "tail" in md and getattr(self, f.name) is None:
                setattr(self, f.name, np.full((n, *md["tail"]), md["fill"], dtype=md["dtype"]))

    def reset(self) -> None:
        """Zero every array in place (no reallocation) and restore sentinel defaults."""
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray):
                v[...] = 0
        self.platform_type[:] = PlatformType.NONE
        self.mode[:] = Mode.INACTIVE
        self.t = 0.0
        self.step_idx = 0

    def array_fields(self) -> list[str]:
        return [f.name for f in fields(self) if isinstance(getattr(self, f.name), np.ndarray)]

    def allocate_slot(self) -> int:
        free = np.flatnonzero(~self.allocated)
        if free.size == 0:
            raise RuntimeError(f"WorldState slot pool exhausted (capacity={self.capacity})")
        i = int(free[0])
        self.allocated[i] = True
        return i
