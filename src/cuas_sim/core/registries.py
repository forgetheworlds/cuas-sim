"""Decorator registries: @register_platform, @register_payload, @register_policy (SPEC §4)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PLATFORMS: dict[str, Any] = {}
PAYLOADS: dict[str, Any] = {}
POLICIES: dict[str, Any] = {}


def _make(reg: dict[str, Any], kind: str) -> Callable[[str], Callable[[Any], Any]]:
    def register(name: str) -> Callable[[Any], Any]:
        def deco(obj: Any) -> Any:
            if name in reg and reg[name] is not obj:
                raise KeyError(f"{kind} '{name}' already registered")
            reg[name] = obj
            return obj

        return deco

    return register


register_platform = _make(PLATFORMS, "platform")
register_payload = _make(PAYLOADS, "payload")
register_policy = _make(POLICIES, "policy")
