"""Discrete combat and telemetry event schema & logger (SPEC §7.2)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    DETECT = "DETECT"
    FALSE_PLOT = "FALSE_PLOT"
    TRACK_CONFIRMED = "TRACK_CONFIRMED"
    ESM_BEARING = "ESM_BEARING"
    RWR_LOCK = "RWR_LOCK"
    JAM_LINK_CUT = "JAM_LINK_CUT"
    GNSS_DRIFT_ACTIVE = "GNSS_DRIFT_ACTIVE"
    COMMAND_NEGATION = "COMMAND_NEGATION"
    INTERCEPTOR_LAUNCH = "INTERCEPTOR_LAUNCH"
    SEEKER_HANDOFF = "SEEKER_HANDOFF"
    SHORAD_BURST = "SHORAD_BURST"
    PROX_DETONATE = "PROX_DETONATE"
    DIRECT_IMPACT = "DIRECT_IMPACT"
    CFIT = "CFIT"
    ENTITY_DESTROYED = "ENTITY_DESTROYED"


VERBOSE_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.DETECT,
        EventType.FALSE_PLOT,
        EventType.ESM_BEARING,
    }
)


class EventLog:
    """In-memory discrete event accumulator with verbose telemetry gating."""

    def __init__(self, record_verbose: bool = False) -> None:
        self.record_verbose = record_verbose
        self._events: list[dict[str, Any]] = []

    def emit(
        self,
        event_type: EventType | str,
        t: float,
        tick: int,
        slot: int | None = None,
        other: int | None = None,
        verbose: bool | None = None,
        **payload: Any,
    ) -> None:
        """Record a discrete event; verbose events are skipped when record_verbose=False."""
        et = EventType(event_type) if not isinstance(event_type, EventType) else event_type
        is_verbose = (et in VERBOSE_EVENT_TYPES) if verbose is None else verbose
        if is_verbose and not self.record_verbose:
            return
        record: dict[str, Any] = {
            "t": float(t),
            "tick": int(tick),
            "type": et.value,
            "slot": slot,
            "other": other,
        }
        if payload:
            record.update(payload)
        self._events.append(record)

    def to_list(self) -> list[dict[str, Any]]:
        """Return a shallow copy of recorded event dictionaries."""
        return list(self._events)

    def reset(self) -> None:
        """Clear all recorded events."""
        self._events.clear()

    def __len__(self) -> int:
        return len(self._events)
