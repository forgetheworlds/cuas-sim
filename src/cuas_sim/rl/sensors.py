"""Red ownship threat-warning sensors for the M4 RL observation builder (SPEC §2.3 truth isolation).

This is the *sensor model* layer (like ``command/observation.py``): it reads engine truth to synthesise what
an
on-board sensor would report, and returns only noisy measurements.  Policies (``rl/evasion.py``) never see
truth.

* MAWS (passive UV/IR missile-approach warner): nearest airborne Blue interceptor within ``maws_range_m`` with
  terrain line-of-sight; reports bearing / elevation (sigma 2 deg), range (15 % multiplicative error) and
  closing
  speed (sigma 5 m/s).
* Under-fire / RWR fire-control lock: a SHORAD has fired in the last ``fire_window_s`` at a track lying within
  ``fire_gate_m`` of the platform (tracer / airburst cue + FC-radar lock tone); reports the gun bearing (sigma
  3 deg).
  (A pure "inside FC range and viewshed" rule was tried first: it is active ~95 % of the mission and carries
  no
  engagement information.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cuas_sim.core.enums import Mode, PlatformType, Team
from cuas_sim.systems.red_terminal import terrain_los


@dataclass
class ThreatReport:
    maws: bool = False
    maws_az: float = 0.0  # world azimuth (CCW from East) from ownship to threat
    maws_el: float = 0.0
    maws_range: float = 0.0
    maws_closing: float = 0.0
    rwr_lock: bool = False
    rwr_az: float = 0.0


@dataclass
class MawsParams:
    maws_range_m: float = 2000.0
    az_sigma: float = float(np.deg2rad(2.0))
    range_rel_sigma: float = 0.15
    closing_sigma: float = 5.0
    rwr_az_sigma: float = float(np.deg2rad(3.0))
    fire_window_s: float = 1.5
    fire_gate_m: float = 250.0


def threat_reports(eng, ids, p: MawsParams | None = None) -> dict[int, ThreatReport]:
    p = p or MawsParams()
    st = eng.state
    rng = eng.rng["red_maws"]
    ix = np.flatnonzero(
        st.allocated
        & st.alive
        & (st.team == Team.BLUE)
        & (st.platform_type == PlatformType.INTERCEPTOR)
        & ((st.mode == Mode.MIDCOURSE) | (st.mode == Mode.SEEKER))
    )
    # recent SHORAD fire commands -> (aimed track position, gun position)
    t_now = float(st.t)
    picture = {tr["slot"]: tr["pos"] for tr in getattr(eng, "_track_picture", [])}
    fire = []
    for e in reversed(eng.events):
        if t_now - float(e.get("t", 0.0)) > p.fire_window_s:
            break
        if e.get("type") == "SHORAD_BURST" and "track_id" in e and "pk" not in e:
            tp = picture.get(int(e["track_id"]))
            if tp is not None:
                fire.append((np.asarray(tp, float), st.pos[int(e["entity_id"])]))
    out: dict[int, ThreatReport] = {}
    for i in ids:
        r = ThreatReport()
        if not st.alive[i]:
            out[i] = r
            continue
        own = st.pos[i]
        if ix.size:
            rel = st.pos[ix] - own
            d = np.linalg.norm(rel, axis=1)
            for k in np.argsort(d):
                if d[k] > p.maws_range_m:
                    break
                j = ix[k]
                if not terrain_los(eng.terrain, own, st.pos[j], n=8, clearance_m=1.0):
                    continue
                v = rel[k]
                closing = -float(np.dot(st.vel[j] - st.vel[i], v) / max(d[k], 1e-6))
                r.maws = True
                r.maws_az = float(np.arctan2(v[1], v[0]) + rng.normal(0, p.az_sigma))
                r.maws_el = float(
                    np.arcsin(np.clip(v[2] / max(d[k], 1e-6), -1, 1)) + rng.normal(0, p.az_sigma)
                )
                r.maws_range = float(d[k] * max(0.1, 1.0 + rng.normal(0, p.range_rel_sigma)))
                r.maws_closing = float(closing + rng.normal(0, p.closing_sigma))
                break
        for tr_pos, gun in fire:
            if np.linalg.norm(tr_pos - own) <= p.fire_gate_m:
                r.rwr_lock = True
                r.rwr_az = float(np.arctan2(gun[1] - own[1], gun[0] - own[0]) + rng.normal(0, p.rwr_az_sigma))
                break
        out[i] = r
    return out
