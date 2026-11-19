"""CommandByNegation processing (SPEC §2.2 stage 4): delayed human C2 overrides on the automated Blue layers.

An order becomes *effective* at ``issue_t + cognitive_delay_s`` (human cognitive latency); until then
automation
runs unchanged.  The processor never reads truth: it only rewrites the defense-order dict handed to fire
control /
SHORAD and exposes radar-EMCON and jammer-bearing switches to the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cuas_sim.core.enums import WCS


@dataclass
class NegationProcessor:
    orders: list = field(default_factory=list)  # NegationOrder models or dicts
    fired: set = field(default_factory=set)
    # active windows: (t_start, t_end, layer, wcs)
    wcs_windows: list = field(default_factory=list)
    radar_dark: list = field(default_factory=list)  # (t_start, t_end)
    salvo: int | None = None
    ew_bearing: float | None = None

    def reset(self, orders) -> None:
        self.orders = [o if isinstance(o, dict) else o.model_dump() for o in (orders or [])]
        self.fired = set()
        self.wcs_windows = []
        self.radar_dark = []
        self.salvo = None
        self.ew_bearing = None

    def step(self, t: float, events: list[dict]) -> None:
        for k, o in enumerate(self.orders):
            t_eff = float(o.get("issue_t", 0.0)) + float(o.get("cognitive_delay_s", 8.0))
            if k in self.fired or t < t_eff:
                continue
            self.fired.add(k)
            kind, pl = o["kind"], dict(o.get("payload") or {})
            dur = float(pl.get("duration_s", 1e9))
            if kind == "ENGAGE_HOLD":
                self.wcs_windows.append((t_eff, t_eff + dur, "all", int(WCS.WEAPONS_HOLD)))
            elif kind == "SET_WCS":
                self.wcs_windows.append((t_eff, t_eff + dur, str(pl.get("layer", "all")), int(pl["wcs"])))
            elif kind == "SET_SALVO":
                self.salvo = int(pl["max_salvo"])
            elif kind == "SHIFT_EW_SECTOR":
                self.ew_bearing = float(pl["bearing_rad"])
            elif kind == "TOGGLE_RADAR_EMCON":
                self.radar_dark.append((t_eff, t_eff + dur))
            events.append(
                {
                    "t": float(t),
                    "type": "NEGATION_EFFECTIVE",
                    "kind": kind,
                    "issue_t": float(o.get("issue_t", 0.0)),
                    "payload": pl,
                }
            )

    def _wcs(self, t: float, layer: str, base: int) -> int:
        w = base
        for t0, t1, lay, val in self.wcs_windows:  # later orders override earlier ones
            if t0 <= t < t1 and lay in ("all", layer):
                w = val
        return w

    def order_for(self, t: float, base: dict, layer: str) -> dict:
        if not self.orders:
            return base
        out = dict(base)
        out["wcs"] = self._wcs(t, layer, int(base.get("wcs", WCS.WEAPONS_FREE)))
        if self.salvo is not None:
            out["max_salvo"] = self.salvo
        return out

    def radar_is_dark(self, t: float) -> bool:
        return any(t0 <= t < t1 for t0, t1 in self.radar_dark)
