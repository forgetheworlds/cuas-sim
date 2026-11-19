"""Preallocated 64-slot ground-truth WorldState and enum contracts (SPEC §7.1).

TRUTH ISOLATION: Policy, Blue fire control, observation, metric, picture, and
guidance modules MUST NEVER import this module (enforced by import-linter).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

MAX_SLOTS: int = 64


class Team(IntEnum):
    BLUE = 0
    RED = 1


class PlatformType(IntEnum):
    AIR_FIXED_WING = 0
    AIR_QUADCOPTER = 1
    AIR_INTERCEPTOR = 2
    STATIC_SITE = 3
    GROUND_WHEELED = 4
    GROUND_TRACKED = 5


class Role(IntEnum):
    NONE = 0
    ISR = 1
    RELAY = 2
    STRIKE = 3
    DECOY = 4
    INTERCEPTOR = 5
    RADAR_SITE = 6
    ESM_SITE = 7
    EOIR_SITE = 8
    JAMMER_SITE = 9
    LAUNCHER_SITE = 10
    SHORAD_SITE = 11
    COMMAND_BUNKER = 12


class AltMode(IntEnum):
    ASL = 0
    AGL = 1


class ManeuverMode(IntEnum):
    CRUISE = 0
    NOE = 1
    DIVING = 2
    EVADE = 3
    ORBIT = 4
    HOLD = 5
    TERMINAL = 6


class RwrState(IntEnum):
    NONE = 0
    SEARCH = 1
    TRACK_LOCK = 2


class VulnClass(IntEnum):
    NONE = 0
    SOFT_RADAR_TRUCK = 1
    MEDIUM_VEHICLE = 2
    HARDENED_COMMAND_BUNKER = 3


@dataclass
class WorldState:
    """Contiguous preallocated 64-slot ground-truth simulation state (SPEC §7.1)."""

    t: float
    step_idx: int
    # Ground Truth Kinematics (ENU meters, radians; NEVER imported by policies)
    pos: NDArray[np.float64]  # (64, 3) float64
    vel: NDArray[np.float64]  # (64, 3) float64
    rpy: NDArray[np.float64]  # (64, 3) float64 [roll, pitch, yaw_ccw_from_east]
    speed: NDArray[np.float64]  # (64,) float64
    load_factor_g: NDArray[np.float64]  # (64,) float64
    # Ownship Navigation Estimate (drifts under GNSS jamming; readable by ownship only)
    nav_pos: NDArray[np.float64]  # (64, 3) float64
    nav_vel: NDArray[np.float64]  # (64, 3) float64
    gnss_jammed: NDArray[np.bool_]  # (64,) bool
    # Status, Resources & Kinematics Phase
    allocated: NDArray[np.bool_]  # (64,) bool
    alive: NDArray[np.bool_]  # (64,) bool
    hp: NDArray[np.float32]  # (64,) float32 [0..1]
    energy: NDArray[np.float32]  # (64,) float32 [0..1]
    ammo: NDArray[np.int32]  # (64,) int32
    cooldown_s: NDArray[np.float32]  # (64,) float32
    burn_time_s: NDArray[np.float32]  # (64,) float32
    # Receiver / Link States
    rwr_state: NDArray[np.int8]  # (64,) int8
    rwr_bearing_rad: NDArray[np.float32]  # (64,) float32
    comms_linked: NDArray[np.bool_]  # (64,) bool
    emitting_rf: NDArray[np.bool_]  # (64,) bool
    # Fixed Episode Metadata
    team: NDArray[np.int8]  # (64,) int8
    platform_type: NDArray[np.int8]  # (64,) int8
    role: NDArray[np.int8]  # (64,) int8
    base_rcs_m2: NDArray[np.float32]  # (64,) float32
    micro_doppler_rcs: NDArray[np.float32]  # (64,) float32
    bounding_radius_m: NDArray[np.float32]  # (64,) float32
    warhead_mass_kg: NDArray[np.float32]  # (64,) float32
    unit_cost: NDArray[np.float32]  # (64,) float32
    # Auxiliary Kernel State
    active: NDArray[np.bool_]  # (64,) bool
    prev_pos: NDArray[np.float64]  # (64, 3) float64
    terrain_contact: NDArray[np.bool_]  # (64,) bool
    vuln_class: NDArray[np.int8]  # (64,) int8
    dal_weight: NDArray[np.float32]  # (64,) float32
    owner_slot: NDArray[np.int32]  # (64,) int32
    launch_time_s: NDArray[np.float32]  # (64,) float32
    name: list[str]  # length MAX_SLOTS

    @classmethod
    def create(cls) -> WorldState:
        """Allocate a fresh zeroed WorldState with MAX_SLOTS = 64."""
        return cls(
            t=0.0,
            step_idx=0,
            pos=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            vel=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            rpy=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            speed=np.zeros(MAX_SLOTS, dtype=np.float64),
            load_factor_g=np.zeros(MAX_SLOTS, dtype=np.float64),
            nav_pos=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            nav_vel=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            gnss_jammed=np.zeros(MAX_SLOTS, dtype=np.bool_),
            allocated=np.zeros(MAX_SLOTS, dtype=np.bool_),
            alive=np.zeros(MAX_SLOTS, dtype=np.bool_),
            hp=np.zeros(MAX_SLOTS, dtype=np.float32),
            energy=np.zeros(MAX_SLOTS, dtype=np.float32),
            ammo=np.zeros(MAX_SLOTS, dtype=np.int32),
            cooldown_s=np.zeros(MAX_SLOTS, dtype=np.float32),
            burn_time_s=np.zeros(MAX_SLOTS, dtype=np.float32),
            rwr_state=np.zeros(MAX_SLOTS, dtype=np.int8),
            rwr_bearing_rad=np.zeros(MAX_SLOTS, dtype=np.float32),
            comms_linked=np.zeros(MAX_SLOTS, dtype=np.bool_),
            emitting_rf=np.zeros(MAX_SLOTS, dtype=np.bool_),
            team=np.zeros(MAX_SLOTS, dtype=np.int8),
            platform_type=np.zeros(MAX_SLOTS, dtype=np.int8),
            role=np.zeros(MAX_SLOTS, dtype=np.int8),
            base_rcs_m2=np.zeros(MAX_SLOTS, dtype=np.float32),
            micro_doppler_rcs=np.zeros(MAX_SLOTS, dtype=np.float32),
            bounding_radius_m=np.zeros(MAX_SLOTS, dtype=np.float32),
            warhead_mass_kg=np.zeros(MAX_SLOTS, dtype=np.float32),
            unit_cost=np.zeros(MAX_SLOTS, dtype=np.float32),
            active=np.zeros(MAX_SLOTS, dtype=np.bool_),
            prev_pos=np.zeros((MAX_SLOTS, 3), dtype=np.float64),
            terrain_contact=np.zeros(MAX_SLOTS, dtype=np.bool_),
            vuln_class=np.zeros(MAX_SLOTS, dtype=np.int8),
            dal_weight=np.zeros(MAX_SLOTS, dtype=np.float32),
            owner_slot=np.full(MAX_SLOTS, -1, dtype=np.int32),
            launch_time_s=np.zeros(MAX_SLOTS, dtype=np.float32),
            name=[""] * MAX_SLOTS,
        )

    def reset(self) -> None:
        """Deterministically zero all slot arrays and reset simulation time/names."""
        self.t = 0.0
        self.step_idx = 0
        self.pos.fill(0.0)
        self.vel.fill(0.0)
        self.rpy.fill(0.0)
        self.speed.fill(0.0)
        self.load_factor_g.fill(0.0)
        self.nav_pos.fill(0.0)
        self.nav_vel.fill(0.0)
        self.gnss_jammed.fill(False)
        self.allocated.fill(False)
        self.alive.fill(False)
        self.hp.fill(0.0)
        self.energy.fill(0.0)
        self.ammo.fill(0)
        self.cooldown_s.fill(0.0)
        self.burn_time_s.fill(0.0)
        self.rwr_state.fill(0)
        self.rwr_bearing_rad.fill(0.0)
        self.comms_linked.fill(False)
        self.emitting_rf.fill(False)
        self.team.fill(0)
        self.platform_type.fill(0)
        self.role.fill(0)
        self.base_rcs_m2.fill(0.0)
        self.micro_doppler_rcs.fill(0.0)
        self.bounding_radius_m.fill(0.0)
        self.warhead_mass_kg.fill(0.0)
        self.unit_cost.fill(0.0)
        self.active.fill(False)
        self.prev_pos.fill(0.0)
        self.terrain_contact.fill(False)
        self.vuln_class.fill(0)
        self.dal_weight.fill(0.0)
        self.owner_slot.fill(-1)
        self.launch_time_s.fill(0.0)
        self.name[:] = [""] * MAX_SLOTS

    def allocate(
        self,
        *,
        team: Team | int,
        platform_type: PlatformType | int,
        role: Role | int = Role.NONE,
        name: str = "",
        active: bool = True,
        pos: NDArray[np.float64] | tuple[float, float, float] | None = None,
        vel: NDArray[np.float64] | tuple[float, float, float] | None = None,
        rpy: NDArray[np.float64] | tuple[float, float, float] | None = None,
        speed: float = 0.0,
        hp: float = 1.0,
        energy: float = 1.0,
        ammo: int = 0,
        base_rcs_m2: float = 0.05,
        micro_doppler_rcs: float = 0.0,
        bounding_radius_m: float = 0.5,
        warhead_mass_kg: float = 0.0,
        unit_cost: float = 0.0,
        vuln_class: VulnClass | int = VulnClass.NONE,
        dal_weight: float = 0.0,
        owner_slot: int = -1,
        launch_time_s: float = 0.0,
        emitting_rf: bool = False,
        comms_linked: bool = True,
    ) -> int:
        """Allocate the lowest free slot in [0, MAX_SLOTS) and initialize fields."""
        free = np.flatnonzero(~self.allocated)
        if free.size == 0:
            raise RuntimeError(f"WorldState slot pool exhausted (MAX_SLOTS={MAX_SLOTS})")
        slot = int(free[0])

        self.allocated[slot] = True
        self.alive[slot] = True
        self.active[slot] = active
        self.team[slot] = int(team)
        self.platform_type[slot] = int(platform_type)
        self.role[slot] = int(role)
        self.name[slot] = name

        if pos is not None:
            p = np.asarray(pos, dtype=np.float64)
            self.pos[slot] = p
            self.prev_pos[slot] = p
            self.nav_pos[slot] = p
        if vel is not None:
            v = np.asarray(vel, dtype=np.float64)
            self.vel[slot] = v
            self.nav_vel[slot] = v
        if rpy is not None:
            self.rpy[slot] = np.asarray(rpy, dtype=np.float64)

        self.speed[slot] = float(speed)
        self.load_factor_g[slot] = 1.0
        self.hp[slot] = np.float32(hp)
        self.energy[slot] = np.float32(energy)
        self.ammo[slot] = int(ammo)
        self.cooldown_s[slot] = np.float32(0.0)
        self.burn_time_s[slot] = np.float32(0.0)
        self.rwr_state[slot] = int(RwrState.NONE)
        self.rwr_bearing_rad[slot] = np.float32(0.0)
        self.comms_linked[slot] = bool(comms_linked)
        self.emitting_rf[slot] = bool(emitting_rf)
        self.gnss_jammed[slot] = False
        self.terrain_contact[slot] = False
        self.base_rcs_m2[slot] = np.float32(base_rcs_m2)
        self.micro_doppler_rcs[slot] = np.float32(micro_doppler_rcs)
        self.bounding_radius_m[slot] = np.float32(bounding_radius_m)
        self.warhead_mass_kg[slot] = np.float32(warhead_mass_kg)
        self.unit_cost[slot] = np.float32(unit_cost)
        self.vuln_class[slot] = int(vuln_class)
        self.dal_weight[slot] = np.float32(dal_weight)
        self.owner_slot[slot] = int(owner_slot)
        self.launch_time_s[slot] = np.float32(launch_time_s)
        return slot

    @property
    def active_mask(self) -> NDArray[np.bool_]:
        """Boolean mask (64,) of slots that are allocated, alive, and currently active."""
        return self.allocated & self.alive & self.active
