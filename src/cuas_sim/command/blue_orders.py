"""Distribution sampling for unseen BlueDefenseOrder generalization (SPEC §6.3, §8.3).

TRUTH ISOLATION: This module MUST NEVER import cuas_sim.core.state.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field, model_validator

from cuas_sim.command.schemas import BlueDefenseOrder, SiteConfig, WcsMode, _StrictModel


def _wrap_pi_scalar(angle_rad: float) -> float:
    w = (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


class BlueOrderDistributionConfig(_StrictModel):
    """Configuration for sampling randomized BlueDefenseOrder variants."""

    site_jitter_m: float = Field(default=150.0, ge=0.0)
    xy_bounds_m: tuple[float, float, float, float] = (-3500.0, 3500.0, -3500.0, 3500.0)
    jitter_command_bunker: bool = False
    jammer_azimuth_jitter_rad: float = Field(default=0.25, ge=0.0)
    wcs_interceptor_choices: tuple[WcsMode, ...] = (
        WcsMode.WEAPONS_FREE,
        WcsMode.WEAPONS_TIGHT,
    )
    wcs_interceptor_weights: tuple[float, ...] = (0.6, 0.4)
    wcs_shorad_choices: tuple[WcsMode, ...] = (
        WcsMode.WEAPONS_FREE,
        WcsMode.WEAPONS_TIGHT,
    )
    wcs_shorad_weights: tuple[float, ...] = (0.7, 0.3)
    salvo_cap_choices: tuple[int, ...] = (1, 2)
    salvo_cap_weights: tuple[float, ...] = (0.7, 0.3)
    shoot_look_shoot_prob: float = Field(default=0.75, ge=0.0, le=1.0)
    decoy_rcs_threshold_choices: tuple[float, ...] = (0.15, 0.25, 0.35)
    decoy_rcs_threshold_weights: tuple[float, ...] = (0.3, 0.4, 0.3)
    ew_priority_choices: tuple[str, ...] = ("comms_first", "gnss_first", "balanced")
    ew_priority_weights: tuple[float, ...] = (0.4, 0.35, 0.25)

    @model_validator(mode="after")
    def _validate_choices_and_weights(self) -> BlueOrderDistributionConfig:
        xmin, xmax, ymin, ymax = self.xy_bounds_m
        if xmin >= xmax or ymin >= ymax:
            raise ValueError(f"Invalid xy_bounds_m: {self.xy_bounds_m}")

        pairs = (
            ("wcs_interceptor", self.wcs_interceptor_choices, self.wcs_interceptor_weights),
            ("wcs_shorad", self.wcs_shorad_choices, self.wcs_shorad_weights),
            ("salvo_cap", self.salvo_cap_choices, self.salvo_cap_weights),
            (
                "decoy_rcs_threshold",
                self.decoy_rcs_threshold_choices,
                self.decoy_rcs_threshold_weights,
            ),
            ("ew_priority", self.ew_priority_choices, self.ew_priority_weights),
        )
        for name, choices, weights in pairs:
            if len(choices) == 0:
                raise ValueError(f"{name}_choices must be non-empty")
            if len(choices) != len(weights):
                raise ValueError(
                    f"{name}_choices ({len(choices)}) and {name}_weights ({len(weights)}) "
                    "must have identical length"
                )
            if any(float(w) < 0.0 for w in weights) or sum(float(w) for w in weights) <= 0.0:
                raise ValueError(f"{name}_weights must be non-negative with positive sum")
        return self


def _weighted_choice[T](
    rng: np.random.Generator,
    choices: tuple[T, ...],
    weights: tuple[float, ...],
) -> T:
    probs = np.asarray(weights, dtype=np.float64)
    probs = probs / float(np.sum(probs))
    idx = int(rng.choice(len(choices), p=probs))
    return choices[idx]


def sample_blue_defense_order(
    base: BlueDefenseOrder,
    rng: np.random.Generator,
    dist_cfg: BlueOrderDistributionConfig | None = None,
) -> BlueDefenseOrder:
    """Sample a single perturbed BlueDefenseOrder preserving site terrain-elevation lookup."""
    cfg = dist_cfg if dist_cfg is not None else BlueOrderDistributionConfig()
    xmin, xmax, ymin, ymax = cfg.xy_bounds_m
    sigma = float(cfg.site_jitter_m)
    max_shift = 2.5 * sigma

    sampled_sites: list[SiteConfig] = []
    for site in base.sites:
        sx, sy = float(site.pos_xy_m[0]), float(site.pos_xy_m[1])
        if sigma > 0.0 and (cfg.jitter_command_bunker or site.role != "COMMAND_BUNKER"):
            dx = float(np.clip(rng.normal(0.0, sigma), -max_shift, max_shift))
            dy = float(np.clip(rng.normal(0.0, sigma), -max_shift, max_shift))
            sx = float(np.clip(sx + dx, xmin, xmax))
            sy = float(np.clip(sy + dy, ymin, ymax))

        updates: dict[str, object] = {"pos_xy_m": (sx, sy)}
        if site.jammer is not None and cfg.jammer_azimuth_jitter_rad > 0.0:
            d_az = float(
                np.clip(
                    rng.normal(0.0, cfg.jammer_azimuth_jitter_rad),
                    -2.5 * cfg.jammer_azimuth_jitter_rad,
                    2.5 * cfg.jammer_azimuth_jitter_rad,
                )
            )
            updates["jammer"] = site.jammer.model_copy(
                update={"azimuth_rad": _wrap_pi_scalar(site.jammer.azimuth_rad + d_az)}
            )
        sampled_sites.append(site.model_copy(update=updates))

    wcs_interceptor = _weighted_choice(
        rng, cfg.wcs_interceptor_choices, cfg.wcs_interceptor_weights
    )
    wcs_shorad = _weighted_choice(rng, cfg.wcs_shorad_choices, cfg.wcs_shorad_weights)
    salvo_cap = int(_weighted_choice(rng, cfg.salvo_cap_choices, cfg.salvo_cap_weights))
    shoot_look_shoot = bool(float(rng.random()) < float(cfg.shoot_look_shoot_prob))
    decoy_thresh = float(
        _weighted_choice(
            rng, cfg.decoy_rcs_threshold_choices, cfg.decoy_rcs_threshold_weights
        )
    )
    ew_priority = str(_weighted_choice(rng, cfg.ew_priority_choices, cfg.ew_priority_weights))

    return base.model_copy(
        update={
            "sites": sampled_sites,
            "wcs_interceptor": wcs_interceptor,
            "wcs_shorad": wcs_shorad,
            "salvo_cap": salvo_cap,
            "shoot_look_shoot": shoot_look_shoot,
            "decoy_rcs_threshold_m2": decoy_thresh,
            "ew_priority": ew_priority,
        }
    )


def sample_blue_order_suite(
    base: BlueDefenseOrder,
    n: int,
    seed: int,
    dist_cfg: BlueOrderDistributionConfig | None = None,
) -> list[BlueDefenseOrder]:
    """Deterministically sample a suite of ``n`` unseen BlueDefenseOrder configurations."""
    count = int(n)
    if count < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    rng = np.random.default_rng(int(seed))
    cfg = dist_cfg if dist_cfg is not None else BlueOrderDistributionConfig()
    return [sample_blue_defense_order(base, rng, cfg) for _ in range(count)]


__all__ = [
    "BlueOrderDistributionConfig",
    "sample_blue_defense_order",
    "sample_blue_order_suite",
]
