"""Static installation layout: structures, protective walls, earthworks (M5 base-realism layer).

This module is *map data* (like the DEM): oriented-box structures with footprint, height, hardness class, DAL weight,
cost and provided services; linear protective works (berms / HESCO / T-walls) and viewer-only fences and roads.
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
    "soft": (4.0, 1.5),            # tents, containerised housing, vehicles, lattice towers, antennas
    "light": (3.0, 1.2),           # pre-engineered metal buildings, hangars, gensets in enclosures
    "tank": (3.5, 1.4),            # above-ground steel fuel tanks (puncture -> fire)
    "medium": (2.2, 1.0),          # reinforced CMU / concrete, T-wall protected TOC, control tower
    "hardened": (1.5, 0.8),        # hardened aircraft shelters, bunkers
    "earth_covered": (1.0, 0.6),   # earth-covered magazines (igloos)
    "pavement": (1.2, 0.6),        # runway / taxiway cratering (needs a close ground burst)
}
AREA_REF_M2 = 250.0   # one small warhead's functional-kill footprint; larger buildings take proportionally less
WALL_Z_FACTOR = 1.6   # scaled-distance multiplier when a protective wall/berm masks the burst from the structure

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
    contact: bool = True          # can a Red airframe physically strike it (pavement: ground burst only)
    ignite: float = 0.0           # ignition propensity (P(ignite) = clip(ignite * damage, 0, 1))
    area_factor: float | None = None
    provides: list[str] = field(default_factory=list)
    net_explosive_kg: float = 0.0  # ammunition stored (sympathetic detonation when destroyed)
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
            for f in ("cx", "cy", "L", "W", "yaw_deg", "H", "dal_weight", "unit_cost", "ignite", "net_explosive_kg"):
                if f in kw:
                    kw[f] = float(kw[f])  # YAML 1.1 reads "2.0e6" as a string
            self.structures.append(Structure(**kw))
        self.walls: list[Wall] = [
            Wall(w["name"], w.get("kind", "berm"), np.asarray(w["pts"], float), float(w["H"]), float(w.get("T", 1.0)))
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
        self.z50 = np.array([HARDNESS[s.hardness][0] for s in S], float)
        self.zsig = np.array([HARDNESS[s.hardness][1] for s in S], float)
        area = 4.0 * self.hl * self.hw
        af = np.minimum(1.0, np.sqrt(AREA_REF_M2 / np.maximum(area, 1.0)))
        self.area_factor = np.array([s.area_factor if s.area_factor is not None else af[k] for k, s in enumerate(S)])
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

        Modifies ``terrain.z`` (and its gradients) in place; only called for scenarios that declare an installation.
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

    def walls_between(self, a: np.ndarray, B: np.ndarray, z_burst: float) -> np.ndarray:
        """For burst ``a`` (3,) and targets ``B`` (N, 2): True where a wall segment crosses the 2D line a->B and
        the burst is below that wall's top + 2 m (a wall cannot shield against an airburst well above it)."""
        if not len(self.wseg):
            return np.zeros(len(B), bool)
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
        tall = z_burst <= (self.wz0 + self.wseg[:, 4] + 2.0)
        return np.any(hit & tall[None, :], axis=1)

    # ------------------------------------------------------------------ line of sight
    def occlusion_min_alt(self, terrain, eye_xyz, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Minimum visible altitude over grid points (X, Y) due to occluding structures and walls.

        For each occluder box (axis-aligned in its local frame, top at z0 + H) the eye->cell ray is clipped with a
        2D slab test giving entry/exit fractions s_in < s_out of the horizontal path; the box masks every target
        below z_eye + (top - z_eye) / s at both clip points (same similar-triangles construction as the terrain
        viewshed).  Boxes containing the eye (sensor on/in that structure) are skipped.
        """
        ex, ey, ez = (float(v) for v in eye_xyz)
        out = np.full(X.shape, -np.inf)
        boxes = []
        for k in np.flatnonzero(self.occludes):
            boxes.append((self.cx[k], self.cy[k], self.hl[k], self.hw[k], self.c[k], self.s[k], self.z0[k] + self.H[k]))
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
        """Static layout for the viewer sidecar (structures with base elevation, walls, fences, roads, pads)."""
        sts = []
        for k, s in enumerate(self.structures):
            sts.append({"id": k, "name": s.name, "kind": s.kind, "cx": s.cx, "cy": s.cy, "z0": float(self.z0[k]),
                        "L": s.L, "W": s.W, "yaw_deg": s.yaw_deg, "H": s.H, "hardness": s.hardness,
                        "dal_weight": s.dal_weight, "unit_cost": s.unit_cost, "provides": list(s.provides),
                        "occludes": bool(s.occludes), "net_explosive_kg": s.net_explosive_kg})
        walls = [{"name": w.name, "kind": w.kind, "pts": w.pts.tolist(), "H": w.H, "T": w.T} for w in self.walls]
        return {"name": self.name, "structures": sts, "walls": walls, "fences": self.fences, "roads": self.roads,
                "pads": self.pads, "services": self.services}


def load_installation(spec, base_dir: str | Path | None = None) -> InstallationLayout | None:
    """``spec``: None, a dict (inline layout) or a path (absolute, cwd-relative, or relative to ``scenarios/bases``)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        return InstallationLayout(spec)
    p = Path(spec)
    cands = [p]
    if base_dir is not None:
        cands.append(Path(base_dir) / p)
    root = Path(__file__).resolve().parents[3]
    cands += [root / p, root / "scenarios" / "bases" / p, root / "scenarios" / "bases" / f"{p}.yaml"]
    for c in cands:
        if c.is_file():
            return InstallationLayout.from_yaml(c)
    raise FileNotFoundError(f"installation layout not found: {spec}")
