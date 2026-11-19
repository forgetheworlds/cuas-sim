"""MOEs, Model Validity Envelope, and report helpers (SPEC §1.2, §8.4)."""

from __future__ import annotations

VALIDITY_ENVELOPE = """\
Model Validity Envelope (SPEC §8.4)
-----------------------------------
(1) 3-DOF point-mass + actuator/autopilot lag (no 6-DOF aero / stall / spin).
(2) Analytical 1/R^3 clutter + bounded grazing factor (no coherent two-ray rough-surface multipath).
(3) Analytical EO/IR & passive ESM (no computer-vision / pixel sensing) — EO/IR & ESM activate in M1.
(4) Discrete-time 50 Hz swept-segment CPA (no continuous-time event queue).
(5) DEM resolution vs. flight AGL caveat: parametric / 30 m tiles are coarse relative to 20–80 m AGL NOE.

Results are comparative evidence under these sensor, kinematic, and doctrinal assumptions —
not unqualified proof, and not "emergence from physics alone."
"""


def print_validity_envelope(file=None) -> None:
    print(VALIDITY_ENVELOPE, file=file)


def summarize_events(events: list[dict]) -> dict:
    from collections import Counter

    c = Counter(e["type"] for e in events)
    return dict(c)
