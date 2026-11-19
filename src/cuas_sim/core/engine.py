"""Canonical 8-stage 50 Hz lockstep simulation Engine (SPEC §2.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from cuas_sim.command.picture import EsmBearing, IntentBuffers, LaunchOrder, TacticalPicture
from cuas_sim.core.events import EventLog
from cuas_sim.core.rng import RngStreams
from cuas_sim.core.scenario import CompiledScenario
from cuas_sim.core.state import WorldState

STAGES: tuple[str, ...] = (
    "sensors",
    "comms_ew",
    "tracker",
    "command",
    "policies",
    "platforms",
    "endgame",
    "telemetry",
)


class Stage(Protocol):
    """Protocol implemented by each of the 8 canonical simulation stages."""

    name: str

    def reset(self, ctx: EpisodeContext) -> None: ...

    def step(self, ctx: EpisodeContext) -> None: ...


@dataclass
class PlotBuffer:
    """Transient same-tick measurement buffer written by sensors, consumed by tracker."""

    radar_plots: list[Any] = field(default_factory=list)
    esm_bearings: list[EsmBearing] = field(default_factory=list)
    eoir_plots: list[Any] = field(default_factory=list)

    def clear(self) -> None:
        self.radar_plots.clear()
        self.esm_bearings.clear()
        self.eoir_plots.clear()


@dataclass
class EpisodeContext:
    """Mutable per-episode workspace owned by Engine and passed through STAGES."""

    state: WorldState
    rng: RngStreams
    compiled: CompiledScenario
    intent: IntentBuffers
    plots: PlotBuffer
    picture_visible: TacticalPicture
    picture_pending: TacticalPicture | None
    launch_orders: list[LaunchOrder]
    events: EventLog
    tick: int
    t: float
    done: bool = False
    telemetry_buffer: Any = None


@dataclass
class EpisodeResult:
    """Summary returned at the end of Engine.run_episode()."""

    master_seed: int
    scenario_hash: str
    ticks: int
    t_end: float
    events: list[dict[str, Any]]
    metrics: dict[str, Any]
    telemetry: Any = None


class _NoopStage:
    """Default no-op stub stage used until subsystem implementations are wired."""

    def __init__(self, name: str) -> None:
        self.name = name

    def reset(self, ctx: EpisodeContext) -> None:
        return None

    def step(self, ctx: EpisodeContext) -> None:
        return None


class Engine:
    """Canonical 50 Hz lockstep simulation loop with double-buffered perception."""

    def __init__(
        self,
        compiled: CompiledScenario,
        record_telemetry: bool | None = None,
        stages: dict[str, Stage] | None = None,
    ) -> None:
        self.compiled = compiled
        sim_cfg = compiled.scenario.sim
        self.dt: float = float(sim_cfg.dt)
        self.t_max: float = float(sim_cfg.t_max)
        self.max_ticks: int = int(math.ceil(self.t_max / self.dt - 1e-12))
        self.record_telemetry: bool = (
            bool(sim_cfg.record_telemetry) if record_telemetry is None else bool(record_telemetry)
        )

        self.state = WorldState.create()
        self.intent = IntentBuffers.create()
        self.plots = PlotBuffer()
        self.events = EventLog(record_verbose=self.record_telemetry)

        provided = stages or {}
        unknown = set(provided.keys()) - set(STAGES)
        if unknown:
            raise ValueError(f"Unknown stage names: {sorted(unknown)}")
        self._stages: list[Stage] = [
            provided.get(name, _NoopStage(name)) for name in STAGES
        ]

        self._master_seed: int = 0
        self.ctx = EpisodeContext(
            state=self.state,
            rng=RngStreams(0),
            compiled=self.compiled,
            intent=self.intent,
            plots=self.plots,
            picture_visible=TacticalPicture.empty(0.0),
            picture_pending=None,
            launch_orders=[],
            events=self.events,
            tick=0,
            t=0.0,
            done=False,
        )

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Registered stages in canonical execution order."""
        return tuple(self._stages)

    @property
    def rng(self) -> RngStreams:
        """Active episode RNG streams."""
        return self.ctx.rng

    def reset(self, master_seed: int) -> None:
        """Deterministically reset WorldState, RNG streams, buffers, and all stages."""
        self._master_seed = int(master_seed)
        rng = RngStreams(self._master_seed)
        self.compiled.populate_world(self.state, rng)
        self.intent.reset()
        self.plots.clear()
        self.events.reset()
        self.ctx = EpisodeContext(
            state=self.state,
            rng=rng,
            compiled=self.compiled,
            intent=self.intent,
            plots=self.plots,
            picture_visible=TacticalPicture.empty(0.0),
            picture_pending=None,
            launch_orders=[],
            events=self.events,
            tick=0,
            t=0.0,
            done=False,
            telemetry_buffer=None,
        )
        for stage in self._stages:
            stage.reset(self.ctx)

    def step(self) -> bool:
        """Execute one 50 Hz tick strictly across STAGES and swap double buffers."""
        if self.ctx.done:
            return True

        for stage in self._stages:
            stage.step(self.ctx)

        # Double-buffered 1-tick perception swap (SPEC §2.2):
        # tracker writes picture_pending; consumers read picture_visible next tick.
        if self.ctx.picture_pending is not None:
            self.ctx.picture_visible = self.ctx.picture_pending
            self.ctx.picture_pending = None

        self.ctx.plots.clear()
        self.ctx.launch_orders.clear()

        self.ctx.tick += 1
        self.ctx.t = round(self.ctx.tick * self.dt, 10)
        self.state.step_idx = self.ctx.tick
        self.state.t = self.ctx.t

        if self.ctx.tick >= self.max_ticks:
            self.ctx.done = True
        return self.ctx.done

    def run_episode(self, master_seed: int) -> EpisodeResult:
        """Reset with master_seed and execute until episode termination."""
        self.reset(master_seed)
        while not self.step():
            pass
        return EpisodeResult(
            master_seed=self._master_seed,
            scenario_hash=self.compiled.scenario_hash,
            ticks=self.ctx.tick,
            t_end=self.ctx.t,
            events=self.events.to_list(),
            metrics={},
            telemetry=self.ctx.telemetry_buffer,
        )
