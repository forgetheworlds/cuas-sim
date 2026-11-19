"""Static installation layout: structures, protective walls, earthworks (M5 base-realism layer).

This module is *map data* (like the DEM): oriented-box structures with footprint, height, hardness class, DAL
weight,
cost and provided services; linear protective works (berms / HESCO / T-walls) and viewer-only fences and
roads.
It never imports WorldState, the engine or any system (import-linter contract), so it is safe for both the
truth-side models (blast, viewshed) and for Red planning (static, surveyed map intelligence).

Geometry conventions: ENU metres; ``yaw`` rotates the structure's long (L) axis from +East, CCW positive; the
box spans [z0, z0 + H] where ``z0`` is the (graded) terrain elevation at the centroid.

Sim effects (see ``cuas_sim.systems.installation`` for damage/fire/dependency dynamics):
* line-of-sight: occluding structures and walls are added to the static viewsheds (``occlusion_min_alt``);
* blast: Hopkinson-Cranz on the box surface distance with a hardness-class probit and an area factor;
* walls between a burst and a structure attenuate blast (scaled-distance multiplier, ``WALL_Z_FACTOR``);
* earthworks: ``grade_terrain`` flattens the DEM to a best-fit plane inside each pad (smooth blend outside).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# Hopkinson-Cranz probit per hardness class: damage = Phi((z50 - Z) / sigma), Z = R / W^(1/3) [m/kg^(1/3)].
# soft/hardened match systems.endgame (soft radar truck / hardened command bunker); the rest are interpolated
# engagement-level classes (illustrative, comparative only -- Model Validity Envelope).
HARDNESS = {
    "soft": (4.0, 1.5),  # tents, containerised housing, vehicles, lattice towers, antennas
    "light": (3.0, 1.2),  # pre-engineered metal buildings, hangars, gensets in enclosures
    "tank": (3.5, 1.4),  # above-ground steel fuel tanks (puncture -> fire)
    "medium": (2.2, 1.0),  # reinforced CMU / concrete, T-wall protected TOC, control tower
    "hardened": (1.5, 0.8),  # hardened aircraft shelters, bunkers
    "earth_covered": (1.0, 0.6),  # earth-covered magazines (igloos)
    "pavement": (1.2, 0.6),  # runway / taxiway cratering (needs a close ground burst)
}
# Fire susceptibility per hardness class: multiplies self-burn and radiant hp loss and gates ignition by
# spread.
# Non-combustible / earth-covered construction does not burn down and is not cooked off by an adjacent fire
# (UFC 3-340-02 / DoD 6055.09-M design intent for earth-covered magazines); illustrative engagement-level
# values.
FIRE_SUSCEPTIBILITY = {
    "soft": 1.0,
    "light": 0.8,
    "tank": 1.0,
    "medium": 0.25,
    "hardened": 0.05,
    "earth_covered": 0.0,
    "pavement": 0.0,
}
# P(mass / sympathetic detonation | magazine functionally destroyed).  Earth-covered magazines are designed to
# contain or vent an internal event and are rarely mass-detonated by a small external charge; open storage is
# not.
P_SECONDARY = {
    "earth_covered": 0.25,
    "hardened": 0.35,
    "medium": 0.6,
    "light": 0.8,
    "soft": 0.9,
    "tank": 0.9,
    "pavement": 0.0,
}
# Mean time to restore function after functional kill [h] (rapid-repair doctrine, illustrative; restoration is
# reported as a post-strike MOE because it is far longer than an engagement window).
REPAIR_H = {
    "runway": 4.0,
    "taxiway": 3.0,
    "apron": 3.0,
    "helipad": 1.0,
    "aircraft_shelter": 720.0,
    "hangar": 168.0,
    "atc_tower": 24.0,
    "fire_station": 48.0,
    "fuel_tank": 72.0,
    "fuel_pump": 8.0,
    "ammo_magazine": 720.0,
    "toc": 12.0,
    "comms_tower": 8.0,
    "satcom": 4.0,
    "generator": 2.0,
    "radar_shelter": 6.0,
    "barracks": 48.0,
    "dfac": 72.0,
    "medical": 24.0,
    "water_tower": 24.0,
    "bunker": 24.0,
    "maintenance": 72.0,
    "vehicle_park": 24.0,
    "warehouse": 72.0,
    "ecp": 12.0,
    "guard_tower": 12.0,
    "decoy": 0.5,
}
# Camouflage / concealment (nets, LCSS, thermal blankets): EO/IR seeker acquisition-range multiplier.
CAMO_ACQ_FACTOR = 0.45
WALL_TOP_MARGIN_M = (
    1.0  # blast diffraction: structure parts more than this above the wall top are not shielded
)
AREA_REF_M2 = (
    250.0  # one small warhead's functional-kill footprint; larger buildings take proportionally less
)
WALL_Z_FACTOR = (
    1.6  # scaled-distance multiplier when a protective wall/berm masks the burst from the structure
)

# Per-kind defaults (overridable per structure in YAML)
KIND_DEFAULTS: dict[str, dict] = {
    "runway": {"hardness": "pavement", "occludes": False, "area_factor": 0.35, "contact": False},
    "taxiway": {"hardness": "pavement", "occludes": False, "area_factor": 0.35, "contact": False},
    "apron": {"hardness": "pavement", "occludes": False, "area_factor": 0.2, "contact": False},
    "helipad": {"hardness": "pavement", "occludes": False, "contact": False},
    "aircraft_shelter": {"hardness": "hardened", "occludes": True},
    "hangar": {"hardness": "light", "occludes": True, "ignite": 0.5},
    "atc_tower": {"hardness": "medium", "occludes": True},
    "fire_station": {"hardness": "light", "occludes": True},
    "fuel_tank": {"hardness": "tank", "occludes": True, "ignite": 2.0},
    "fuel_pump": {"hardness": "soft", "occludes": False, "ignite": 1.0},
    "ammo_magazine": {"hardness": "earth_covered", "occludes": True},
    "toc": {"hardness": "medium", "occludes": True},
    "comms_tower": {"hardness": "soft", "occludes": False},
    "satcom": {"hardness": "soft", "occludes": False},
    "generator": {"hardness": "light", "occludes": True, "ignite": 0.6},
    "radar_shelter": {"hardness": "soft", "occludes": False},
    "barracks": {"hardness": "soft", "occludes": True, "ignite": 0.3},
    "dfac": {"hardness": "light", "occludes": True},
    "medical": {"hardness": "light", "occludes": True},
    "water_tower": {"hardness": "soft", "occludes": False},
    "bunker": {"hardness": "hardened", "occludes": True},
    "maintenance": {"hardness": "light", "occludes": True, "ignite": 0.4},
    "vehicle_park": {"hardness": "soft", "occludes": False, "ignite": 0.5},
    "warehouse": {"hardness": "light", "occludes": True, "ignite": 0.3},
    "ecp": {"hardness": "soft", "occludes": True},
    "guard_tower": {"hardness": "soft", "occludes": False},
    # inflatable / timber-and-tarp decoys of high-value objects (no DAL value; attract Red terminal seekers)
    "decoy": {"hardness": "soft", "occludes": False, "decoy": True, "dal_weight": 0.0},
}


@dataclass
class Structure:
    name: str
    kind: str
    cx: float
    cy: float
    L: float
    W: float
    yaw_deg: float
    H: float
    dal_weight: float = 0.0
    unit_cost: float = 0.0
    hardness: str = "soft"
    occludes: bool = True
    contact: bool = True  # can a Red airframe physically strike it (pavement: ground burst only)
    ignite: float = 0.0  # ignition propensity (P(ignite) = clip(ignite * damage, 0, 1))
    area_factor: float | None = None
    provides: list[str] = field(default_factory=list)
    net_explosive_kg: float = 0.0  # ammunition stored (sympathetic detonation when destroyed)
    p_secondary: float | None = None  # P(mass detonation | destroyed); default from the hardness class
    camo: bool = False  # camouflage / concealment (EO/IR acquisition range x CAMO_ACQ_FACTOR)
    decoy: bool = False  # decoy object (no value; a Red seeker may lock it instead of the real target)
    mimics: str | None = None  # decoy: kind it imitates (viewer / reporting only)
    repair_h: float | None = None  # mean time to restore [h]; default REPAIR_H[kind]
    z0: float = 0.0


@dataclass
class Wall:
    name: str
    kind: str
    pts: np.ndarray  # (K, 2) polyline
    H: float
    T: float
    z0: np.ndarray = None  # per-segment base elevation


class InstallationLayout:
    """Vectorised oriented-box geometry for N structures + M wall segments."""

    def __init__(self, data: dict):
        self.data = data
        self.name = str(data.get("name", "installation"))
        self.services = dict(data.get("services") or {})
        self.pads = list(data.get("pads") or [])
        self.fences = list(data.get("fences") or [])
        self.roads = list(data.get("roads") or [])
        self.structures: list[Structure] = []
        for s in data.get("structures") or []:
            kd = dict(KIND_DEFAULTS.get(s["kind"], {}))
            kd.update({k: v for k, v in s.items()})
            kw = {k: v for k, v in kd.items() if k in Structure.__dataclass_fields__}
            for f in (
                "cx",
                "cy",
                "L",
                "W",
                "yaw_deg",
                "H",
                "dal_weight",
                "unit_cost",
                "ignite",
                "net_explosive_kg",
                "p_secondary",
                "repair_h",
            ):
                if f in kw and kw[f] is not None:
                    kw[f] = float(kw[f])  # YAML 1.1 reads "2.0e6" as a string
            self.structures.append(Structure(**kw))
        self.walls: list[Wall] = [
            Wall(
                w["name"],
                w.get("kind", "berm"),
                np.asarray(w["pts"], float),
                float(w["H"]),
                float(w.get("T", 1.0)),
            )
            for w in data.get("walls") or []
        ]
        names = [s.name for s in self.structures]
        if len(set(names)) != len(names):
            raise ValueError("duplicate structure names in installation layout")
        self._build_arrays()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_yaml(cls, path: str | Path) -> InstallationLayout:
        return cls(yaml.safe_load(Path(path).read_text()))

    def _build_arrays(self) -> None:
        S = self.structures
        self.n = len(S)
        self.cx = np.array([s.cx for s in S], float)
        self.cy = np.array([s.cy for s in S], float)
        self.hl = np.array([s.L / 2 for s in S], float)
        self.hw = np.array([s.W / 2 for s in S], float)
        yaw = np.deg2rad(np.array([s.yaw_deg for s in S], float))
        self.c, self.s = np.cos(yaw), np.sin(yaw)
        self.H = np.array([s.H for s in S], float)
        self.z0 = np.zeros(self.n)
        self.weight = np.array([s.dal_weight for s in S], float)
        self.cost = np.array([s.unit_cost for s in S], float)
        self.occludes = np.array([s.occludes for s in S], bool)
        self.contact = np.array([s.contact for s in S], bool)
        self.ignite = np.array([s.ignite for s in S], float)
        self.nek = np.array([s.net_explosive_kg for s in S], float)
        self.fire_susc = np.array([FIRE_SUSCEPTIBILITY[s.hardness] for s in S], float)
        self.p_secondary = np.array(
            [s.p_secondary if s.p_secondary is not None else P_SECONDARY[s.hardness] for s in S], float
        )
        self.camo = np.array([s.camo for s in S], bool)
        self.decoy = np.array([s.decoy for s in S], bool)
        self.repair_h = np.array(
            [s.repair_h if s.repair_h is not None else REPAIR_H.get(s.kind, 24.0) for s in S], float
        )
        self.occlusion_enabled = bool(self.data.get("occlusion", True))
        self.z50 = np.array([HARDNESS[s.hardness][0] for s in S], float)
        self.zsig = np.array([HARDNESS[s.hardness][1] for s in S], float)
        area = 4.0 * self.hl * self.hw
        af = np.minimum(1.0, np.sqrt(AREA_REF_M2 / np.maximum(area, 1.0)))
        self.area_factor = np.array(
            [s.area_factor if s.area_factor is not None else af[k] for k, s in enumerate(S)]
        )
        self.index = {s.name: k for k, s in enumerate(S)}
        # wall segments
        segs = []
        for w in self.walls:
            for a, b in zip(w.pts[:-1], w.pts[1:]):
                segs.append((a[0], a[1], b[0], b[1], w.H, w.T))
        self.wseg = np.array(segs, float).reshape(-1, 6)
        self.wz0 = np.zeros(len(self.wseg))
        self._cache()

    def place_on(self, terrain) -> None:
        """Set structure / wall base elevations from the (graded) terrain."""
        if self.n:
            self.z0 = np.asarray(terrain.elevation(self.cx, self.cy), float).reshape(-1)
            for k, s in enumerate(self.structures):
                s.z0 = float(self.z0[k])
        self._cache()
        if len(self.wseg):
            mx = 0.5 * (self.wseg[:, 0] + self.wseg[:, 2])
            my = 0.5 * (self.wseg[:, 1] + self.wseg[:, 3])
            self.wz0 = np.asarray(terrain.elevation(mx, my), float).reshape(-1)

    # ------------------------------------------------------------------ earthworks
    def grade_terrain(self, terrain) -> None:
        """Flatten the DEM to a least-squares plane inside each pad (smooth cosine blend over ``blend_m``).

        Modifies ``terrain.z`` (and its gradients) in place; only called for scenarios that declare an
        installation.
        """
        if not self.pads:
            return
        xs, ys = terrain.grid_coords()
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        z = terrain.z.copy()
        for p in self.pads:
            yaw = np.deg2rad(float(p.get("yaw_deg", 0.0)))
            c, s = np.cos(yaw), np.sin(yaw)
            u = (X - p["cx"]) * c + (Y - p["cy"]) * s
            v = -(X - p["cx"]) * s + (Y - p["cy"]) * c
            hl, hw, bl = 0.5 * float(p["L"]), 0.5 * float(p["W"]), float(p.get("blend_m", 80.0))
            du = np.maximum(np.abs(u) - hl, 0.0)
            dv = np.maximum(np.abs(v) - hw, 0.0)
            d_out = np.hypot(du, dv)
            inside = d_out <= 0.0
            if not np.any(inside):
                continue
            A = np.column_stack([np.ones(inside.sum()), u[inside], v[inside]])
            coef, *_ = np.linalg.lstsq(A, z[inside], rcond=None)
            max_grade = float(p.get("max_grade", 0.015))  # runway-class longitudinal / transverse grade
            coef[1] = np.clip(coef[1], -max_grade, max_grade)
            coef[2] = np.clip(coef[2], -max_grade, max_grade)
            coef[0] = float(np.mean(z[inside] - coef[1] * u[inside] - coef[2] * v[inside]))
            plane = coef[0] + coef[1] * u + coef[2] * v
            w = np.where(d_out <= 0, 1.0, np.where(d_out < bl, 0.5 * (1 + np.cos(np.pi * d_out / bl)), 0.0))
            z = z * (1 - w) + plane * w
        terrain.z = np.ascontiguousarray(z)
        gx, gy = np.gradient(terrain.z, terrain.res)
        terrain._gx, terrain._gy = gx, gy

    # ------------------------------------------------------------------ geometry queries
    def to_local(self, x, y):
        """World (..., ) -> per-structure local (u, v) of shape (..., N)."""
        dx = np.asarray(x, float)[..., None] - self.cx
        dy = np.asarray(y, float)[..., None] - self.cy
        return dx * self.c + dy * self.s, -dx * self.s + dy * self.c

    def box_distance(self, p: np.ndarray) -> np.ndarray:
        """Euclidean distance from points ``p`` (M, 3) to every structure box -> (M, N); 0 inside."""
        p = np.atleast_2d(np.asarray(p, float))
        u, v = self.to_local(p[:, 0], p[:, 1])
        du = np.maximum(np.abs(u) - self.hl, 0.0)
        dv = np.maximum(np.abs(v) - self.hw, 0.0)
        z = p[:, 2:3]
        dz = np.maximum(np.maximum(self.z0 - z, z - (self.z0 + self.H)), 0.0)
        return np.sqrt(du * du + dv * dv + dz * dz)

    def aim_points(self) -> np.ndarray:
        """(N, 3) roof-centre aim points (EO/IR terminal seeker aimpoint for structure targets)."""
        return np.column_stack([self.cx, self.cy, self.z0 + self.H])

    def _cache(self) -> None:
        self.aim = self.aim_points()
        self.max_half_diag = float(np.max(np.hypot(self.hl, self.hw))) if self.n else 0.0

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> np.ndarray:
        u, v = self.to_local(np.array([x]), np.array([y]))
        return ((np.abs(u) <= self.hl + margin) & (np.abs(v) <= self.hw + margin)).reshape(-1)

    def wall_shield_top(self, a: np.ndarray, B: np.ndarray, z_burst: float) -> np.ndarray:
        """Top elevation of the highest protective wall whose segment crosses the 2D line burst ``a`` ->
        target
        ``B`` (N, 2), considering only walls the burst is not well above (z_burst <= wall top + 2 m: a wall
        cannot
        shield against an airburst well above it).  -inf where no wall intervenes."""
        out = np.full(len(B), -np.inf)
        if not len(self.wseg) or not len(B):
            return out
        p = np.asarray(a[:2], float)
        r = np.asarray(B, float) - p  # (N, 2)
        q = self.wseg[:, 0:2]
        sv = self.wseg[:, 2:4] - q  # (M, 2)
        rxs = r[:, None, 0] * sv[None, :, 1] - r[:, None, 1] * sv[None, :, 0]  # (N, M)
        qp = q[None, :, :] - p[None, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qp[..., 0] * sv[None, :, 1] - qp[..., 1] * sv[None, :, 0]) / rxs
            u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
        hit = (np.abs(rxs) > 1e-9) & (t > 0.02) & (t < 0.98) & (u >= 0) & (u <= 1)
        wtop = self.wz0 + self.wseg[:, 4]
        tall = z_burst <= (wtop + 2.0)
        hit &= tall[None, :]
        return np.max(np.where(hit, wtop[None, :], -np.inf), axis=1)

    def walls_between(self, a: np.ndarray, B: np.ndarray, z_burst: float) -> np.ndarray:
        """Boolean form of ``wall_shield_top`` (True where an intervening wall masks the burst)."""
        return np.isfinite(self.wall_shield_top(a, B, z_burst))

    def shielded_fraction(self, a: np.ndarray, idx: np.ndarray, z_burst: float) -> np.ndarray:
        """Fraction of each structure ``idx``'s height inside the blast shadow of an intervening wall.

        A wall shields the part of a structure below its top (+ ``WALL_TOP_MARGIN_M`` diffraction allowance);
        the
        part above is exposed to the free-field blast.  0 = fully exposed, 1 = fully shielded."""
        idx = np.asarray(idx, int)
        top = self.wall_shield_top(a, np.column_stack([self.cx[idx], self.cy[idx]]), z_burst)
        frac = (top + WALL_TOP_MARGIN_M - self.z0[idx]) / np.maximum(self.H[idx], 0.1)
        return np.where(np.isfinite(top), np.clip(frac, 0.0, 1.0), 0.0)

    def segment_blocked(self, a: np.ndarray, b: np.ndarray, exclude: int = -1) -> bool:
        """True if the 3D segment a -> b passes through any occluding structure box (except ``exclude``).

        Slab test in each box's local frame (z slab [z0, z0 + H]); used by the Red EO/IR seeker for target
        LOS."""
        if not self.n or not self.occlusion_enabled:
            return False
        a = np.asarray(a, float)
        d = np.asarray(b, float) - a
        dx, dy = a[0] - self.cx, a[1] - self.cy
        au, av = dx * self.c + dy * self.s, -dx * self.s + dy * self.c
        du, dv = d[0] * self.c + d[1] * self.s, -d[0] * self.s + d[1] * self.c
        lo = np.zeros(self.n)
        hi = np.ones(self.n)
        for o, dd, h in ((au, du, self.hl), (av, dv, self.hw)):
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-h - o) / dd, (h - o) / dd
            par = np.abs(dd) < 1e-12
            lo = np.where(par, np.where(np.abs(o) <= h, lo, np.inf), np.maximum(lo, np.minimum(t1, t2)))
            hi = np.where(par, hi, np.minimum(hi, np.maximum(t1, t2)))
        oz = a[2]
        if abs(d[2]) < 1e-12:
            inz = (oz >= self.z0) & (oz <= self.z0 + self.H)
            lo = np.where(inz, lo, np.inf)
        else:
            t1, t2 = (self.z0 - oz) / d[2], (self.z0 + self.H - oz) / d[2]
            lo = np.maximum(lo, np.minimum(t1, t2))
            hi = np.minimum(hi, np.maximum(t1, t2))
        blk = self.occludes & (hi > lo + 1e-9) & (hi > 1e-6) & (lo < 1.0 - 1e-6)
        if 0 <= exclude < self.n:
            blk[exclude] = False
        return bool(np.any(blk))

    # ------------------------------------------------------------------ line of sight
    def occlusion_min_alt(self, terrain, eye_xyz, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Minimum visible altitude over grid points (X, Y) due to occluding structures and walls.

        For each occluder box (axis-aligned in its local frame, top at z0 + H) the eye->cell ray is clipped
        with a
        2D slab test giving entry/exit fractions s_in < s_out of the horizontal path; the box masks every
        target
        below z_eye + (top - z_eye) / s at both clip points (same similar-triangles construction as the
        terrain
        viewshed).  Boxes containing the eye (sensor on/in that structure) are skipped.
        """
        ex, ey, ez = (float(v) for v in eye_xyz)
        out = np.full(X.shape, -np.inf)
        if not self.occlusion_enabled:
            return out
        boxes = []
        for k in np.flatnonzero(self.occludes):
            boxes.append(
                (self.cx[k], self.cy[k], self.hl[k], self.hw[k], self.c[k], self.s[k], self.z0[k] + self.H[k])
            )
        for x0, y0, x1, y1, h, t in self.wseg:
            L = float(np.hypot(x1 - x0, y1 - y0))
            if L < 1e-6:
                continue
            c, s = (x1 - x0) / L, (y1 - y0) / L
            zb = float(terrain.elevation(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            boxes.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * L, 0.5 * t, c, s, zb + h))
        for cx, cy, hl, hw, c, s, top in boxes:
            if top <= ez - 200.0:
                continue
            eu = (ex - cx) * c + (ey - cy) * s
            ev = -(ex - cx) * s + (ey - cy) * c
            if abs(eu) <= hl and abs(ev) <= hw:
                continue
            tu = (X - cx) * c + (Y - cy) * s
            tv = -(X - cx) * s + (Y - cy) * c
            du, dv = tu - eu, tv - ev
            with np.errstate(divide="ignore", invalid="ignore"):
                a1, a2 = (-hl - eu) / du, (hl - eu) / du
                b1, b2 = (-hw - ev) / dv, (hw - ev) / dv
            su_lo = np.where(np.abs(du) < 1e-9, np.where(abs(eu) <= hl, -np.inf, np.inf), np.minimum(a1, a2))
            su_hi = np.where(np.abs(du) < 1e-9, np.where(abs(eu) <= hl, np.inf, -np.inf), np.maximum(a1, a2))
            sv_lo = np.where(np.abs(dv) < 1e-9, np.where(abs(ev) <= hw, -np.inf, np.inf), np.minimum(b1, b2))
            sv_hi = np.where(np.abs(dv) < 1e-9, np.where(abs(ev) <= hw, np.inf, -np.inf), np.maximum(b1, b2))
            s_in = np.maximum(su_lo, sv_lo)
            s_out = np.minimum(su_hi, sv_hi)
            hit = (s_out > s_in) & (s_in < 1.0) & (s_out > 0.0)
            if not np.any(hit):
                continue
            s_a = np.clip(s_in, 1e-3, 1.0)
            s_b = np.clip(s_out, 1e-3, 1.0)
            need = ez + (top - ez) / np.minimum(s_a, s_b)  # nearer clip point dominates when top > eye
            need = np.maximum(need, ez + (top - ez) / np.maximum(s_a, s_b))
            out = np.where(hit, np.maximum(out, need), out)
        return out

    # ------------------------------------------------------------------ export
    def to_viewer(self) -> dict:
        """Static layout for the viewer sidecar (structures with base elevation, walls, fences, roads,
        pads)."""
        sts = []
        for k, s in enumerate(self.structures):
            sts.append(
                {
                    "id": k,
                    "name": s.name,
                    "kind": s.kind,
                    "cx": s.cx,
                    "cy": s.cy,
                    "z0": float(self.z0[k]),
                    "L": s.L,
                    "W": s.W,
                    "yaw_deg": s.yaw_deg,
                    "H": s.H,
                    "hardness": s.hardness,
                    "dal_weight": s.dal_weight,
                    "unit_cost": s.unit_cost,
                    "provides": list(s.provides),
                    "occludes": bool(s.occludes),
                    "net_explosive_kg": s.net_explosive_kg,
                    "camo": bool(s.camo),
                    "decoy": bool(s.decoy),
                    "mimics": s.mimics,
                }
            )
        walls = [
            {"name": w.name, "kind": w.kind, "pts": w.pts.tolist(), "H": w.H, "T": w.T} for w in self.walls
        ]
        return {
            "name": self.name,
            "structures": sts,
            "walls": walls,
            "fences": self.fences,
            "roads": self.roads,
            "pads": self.pads,
            "services": self.services,
        }


def apply_posture(data: dict, posture: dict) -> dict:
    """Overlay a Blue passive-defence posture on a layout dict (returns a new dict; the base is not modified).

    Keys (all optional): ``camo`` [names] (concealment), ``harden`` {name: hardness class} (revetted /
    bunkered),
    ``move`` {name: [cx, cy]} (dispersal), ``add_structures`` [structure dicts] (e.g. extra dispersed gensets,
    ``kind: decoy`` objects), ``add_walls`` [wall dicts], ``services`` {key: value} merge.
    """
    import copy

    out = copy.deepcopy(data)
    by_name = {s["name"]: s for s in out.get("structures") or []}
    for nm in posture.get("camo") or []:
        by_name[nm]["camo"] = True
    for nm, hc in (posture.get("harden") or {}).items():
        if hc not in HARDNESS:
            raise ValueError(f"unknown hardness class {hc!r}")
        by_name[nm]["hardness"] = hc
    for nm, xy in (posture.get("move") or {}).items():
        by_name[nm]["cx"], by_name[nm]["cy"] = float(xy[0]), float(xy[1])
    out.setdefault("structures", []).extend(copy.deepcopy(posture.get("add_structures") or []))
    out.setdefault("walls", []).extend(copy.deepcopy(posture.get("add_walls") or []))
    sv = dict(out.get("services") or {})
    sv.update(posture.get("services") or {})
    out["services"] = sv
    out["posture"] = str(posture.get("name", "custom"))
    return out


def _find_yaml(spec, base_dir, sub: str = "bases") -> Path:
    p = Path(spec)
    cands = [p]
    if base_dir is not None:
        cands.append(Path(base_dir) / p)
    root = Path(__file__).resolve().parents[3]
    cands += [root / p, root / "scenarios" / sub / p, root / "scenarios" / sub / f"{p}.yaml"]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"installation file not found: {spec}")


def load_installation(spec, base_dir: str | Path | None = None) -> InstallationLayout | None:
    """``spec``: None, a path (absolute, cwd-relative, or relative to ``scenarios/bases``), an inline layout
    dict,
    or a composite dict ``{base: <path>, posture: <path under scenarios/bases/postures | dict>, occlusion:
    bool}``."""
    if spec is None:
        return None
    if isinstance(spec, dict) and "base" in spec:
        data = yaml.safe_load(_find_yaml(spec["base"], base_dir).read_text())
        post = spec.get("posture")
        if post is not None:
            if not isinstance(post, dict):
                post = yaml.safe_load(_find_yaml(post, base_dir, "bases/postures").read_text())
            data = apply_posture(data, post)
        if "occlusion" in spec:
            data["occlusion"] = bool(spec["occlusion"])
        return InstallationLayout(data)
    if isinstance(spec, dict):
        return InstallationLayout(spec)
    return InstallationLayout.from_yaml(_find_yaml(spec, base_dir))
