"""Plugin registries for platforms, payloads, and policies (SPEC §4)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

_PLATFORM_REGISTRY: dict[Any, Any] = {}
_PAYLOAD_REGISTRY: dict[str, Any] = {}
_POLICY_REGISTRY: dict[str, Any] = {}


def register_platform(platform_type: Any) -> Callable[[T], T]:
    """Register a platform mobility model under its PlatformType key."""

    def decorator(obj: T) -> T:
        if platform_type in _PLATFORM_REGISTRY:
            raise ValueError(f"Duplicate platform registration for {platform_type!r}")
        _PLATFORM_REGISTRY[platform_type] = obj
        return obj

    return decorator


def register_payload(name: str) -> Callable[[T], T]:
    """Register a modular payload handler under its string identifier."""

    def decorator(obj: T) -> T:
        if name in _PAYLOAD_REGISTRY:
            raise ValueError(f"Duplicate payload registration for {name!r}")
        _PAYLOAD_REGISTRY[name] = obj
        return obj

    return decorator


def register_policy(name: str) -> Callable[[T], T]:
    """Register a tactical policy class or factory under its string identifier."""

    def decorator(obj: T) -> T:
        if name in _POLICY_REGISTRY:
            raise ValueError(f"Duplicate policy registration for {name!r}")
        _POLICY_REGISTRY[name] = obj
        return obj

    return decorator


def get_platform(platform_type: Any) -> Any:
    """Lookup a registered platform model."""
    return _PLATFORM_REGISTRY[platform_type]


def list_platforms() -> list[Any]:
    """List all registered platform keys."""
    return list(_PLATFORM_REGISTRY.keys())


def get_payload(name: str) -> Any:
    """Lookup a registered payload handler."""
    return _PAYLOAD_REGISTRY[name]


def list_payloads() -> list[str]:
    """List all registered payload names."""
    return list(_PAYLOAD_REGISTRY.keys())


def get_policy(name: str) -> Any:
    """Lookup a registered tactical policy."""
    return _POLICY_REGISTRY[name]


def list_policies() -> list[str]:
    """List all registered policy names."""
    return list(_POLICY_REGISTRY.keys())
