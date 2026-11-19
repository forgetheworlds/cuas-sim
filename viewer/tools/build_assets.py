"""Build the viewer's .glb asset set (run with any Python that has trimesh + pycollada + fast-simplification;
NOT the sim .venv — this is an offline asset-ingest tool):

    uv venv /workspace/tools-venv && uv pip install --python /workspace/tools-venv trimesh pycollada lxml \
        networkx pillow scipy fast-simplification
    /workspace/tools-venv/bin/python viewer/tools/build_assets.py /workspace/m3_assets_src viewer/public/assets/models

Real meshes (BSD-3-Clause, PX4/PX4-gazebo-models, see public/assets/LICENSES.md):
  uav_fixed_wing.glb <- models/rc_cessna/meshes/{body,ailerons,flaps,elevators,rudder,propeller_ccw}.dae
  uav_quad.glb       <- models/x500_base/meshes/{NXP-HGD-CF (decimated), 5010Base, 5010Bell}.dae + 1345_prop_*.stl
Procedural low-poly stand-ins (authored here, no external source):
  interceptor, radar, launcher, shorad, bunker, jammer, esm, eo_ir

Every model is authored/ingested in the sim body frame FLU (+X fwd, +Y left, +Z up, metres) and converted ONCE to the
glTF 2.0 asset frame (+Z fwd, +Y up, +X left) with the proper rotation A = [[0,1,0],[0,0,1],[1,0,0]] (det +1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

A = np.eye(4)
A[:3, :3] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]  # FLU -> glTF (X_gltf = left, Y_gltf = up, Z_gltf = fwd)
assert abs(np.linalg.det(A[:3, :3]) - 1) < 1e-12


def mat(rgb, metal=0.2, rough=0.6, name="m"):
    return PBRMaterial(name=name, baseColorFactor=[*rgb, 1.0], metallicFactor=metal, roughnessFactor=rough)


def paint(m: trimesh.Trimesh, material) -> trimesh.Trimesh:
    m = m.copy()
    m.visual = trimesh.visual.TextureVisuals(material=material)
    return m


def tf(xyz=(0, 0, 0), rpy=(0, 0, 0), s=1.0):
    T = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
    T[:3, :3] *= s
    T[:3, 3] = xyz
    return T


def load_dae(path, T, material, decimate_to=None):
    sc = trimesh.load(path, force="scene")
    out = []
    for name, g in sc.geometry.items():
        for node in sc.graph.geometry_nodes.get(name, [None]):
            M = sc.graph.get(node)[0] if node else np.eye(4)
            m = g.copy()
            m.apply_transform(M)
            if decimate_to and len(m.faces) > decimate_to:
                m = m.simplify_quadric_decimation(face_count=decimate_to)
            m.apply_transform(T)
            out.append(paint(m, material))
    return out


def export(parts: dict[str, list | trimesh.Trimesh], path: Path):
    scene = trimesh.Scene()
    for name, ms in parts.items():
        ms = ms if isinstance(ms, list) else [ms]
        for k, m in enumerate(ms):
            m = m.copy()
            m.apply_transform(A)
            scene.add_geometry(m, node_name=f"{name}_{k}" if len(ms) > 1 else name, geom_name=f"{name}_{k}")
    path.write_bytes(scene.export(file_type="glb"))
    b = scene.bounds
    print(f"{path.name:22s} faces={sum(len(g.faces) for g in scene.geometry.values()):6d} "
          f"bounds(gltf)={np.round(b, 2).tolist()}")


def fixed_wing(src: Path):
    d = src / "rc_cessna"
    body = trimesh.util.concatenate([g for g in trimesh.load(d / "body.dae", force="scene").dump()])
    # native units: nose at +x (~53), tail at -263; normalise fuselage length to 1.6 m (18 kg-class strike UAV)
    lo, hi = body.bounds
    s = 1.6 / (hi[0] - lo[0] + 15.0)
    c = np.array([(hi[0] + lo[0]) / 2, 0.0, (hi[2] + lo[2]) / 2])
    T = tf(-c * s, s=s)
    camo, dark = mat((0.42, 0.44, 0.40), 0.1, 0.7, "camo"), mat((0.12, 0.12, 0.13), 0.3, 0.5, "dark")
    parts = {"airframe": load_dae(d / "body.dae", T, camo)}
    for n in ["left_aileron", "right_aileron", "left_flap", "right_flap", "elevators", "rudder"]:
        parts[n] = load_dae(d / f"{n}.dae", T, camo)
    nose_x = (hi[0] - c[0]) * s
    parts["propeller"] = load_dae(d / "propeller_ccw.dae", tf((nose_x + 0.02, 0, 0), (0, np.pi / 2, 0), s=0.18), dark)
    return parts


def quad(src: Path):
    d = src / "x500"
    s = 1.4  # x500 (0.5 m) scaled to a ~0.7 m strike quad (6 kg class)
    carbon, metal = mat((0.10, 0.10, 0.11), 0.2, 0.4, "carbon"), mat((0.55, 0.55, 0.58), 0.8, 0.3, "metal")
    prop = mat((0.05, 0.05, 0.05), 0.0, 0.5, "prop")
    S = tf(s=s)
    parts = {"frame": load_dae(d / "NXP-HGD-CF.dae", S @ tf((0, 0, 0.025), (0, 0, np.pi)), carbon, decimate_to=2500)}
    motors, bells, props = [], [], []
    for i, (x, y) in enumerate([(0.174, -0.174), (-0.174, 0.174), (0.174, 0.174), (-0.174, -0.174)]):
        motors += load_dae(d / "5010Base.dae", S @ tf((x, y, 0.032), (0, 0, -0.45)), metal, decimate_to=300)
        bells += load_dae(d / "5010Bell.dae", S @ tf((x, y, 0.06 - 0.032)), metal, decimate_to=300)
        stl = "1345_prop_ccw.stl" if i < 2 else "1345_prop_cw.stl"
        pm = trimesh.load(d / stl)
        pm.apply_transform(S @ tf((x, y, 0.06)) @ tf((-0.022, -0.14638, -0.016), s=0.84615))
        props.append(paint(pm.simplify_quadric_decimation(face_count=1200), prop))
    parts.update(motors=motors, bells=bells, props=props)
    return parts


def cyl(r, h, xyz=(0, 0, 0), rpy=(0, 0, 0), sections=16):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_transform(tf(xyz, rpy))
    return m


def box(ext, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    m = trimesh.creation.box(extents=ext)
    m.apply_transform(tf(xyz, rpy))
    return m


def interceptor():
    white, red, grey = mat((0.85, 0.86, 0.84), 0.3, 0.35, "white"), mat((0.7, 0.1, 0.08), 0.2, 0.5, "band"), mat((0.3, 0.32, 0.34), 0.6, 0.4, "grey")
    body = cyl(0.06, 1.0, (0, 0, 0), (0, np.pi / 2, 0))  # axis along +X
    cone = trimesh.creation.cone(radius=0.06, height=0.25, sections=16)
    cone.apply_transform(tf((0.5, 0, 0), (0, np.pi / 2, 0)))
    band = cyl(0.062, 0.06, (0.3, 0, 0), (0, np.pi / 2, 0))
    fins = [box((0.18, 0.005, 0.14), (-0.42, 0, 0), (a, 0, 0)) for a in (0, np.pi / 2)]
    canards = [box((0.06, 0.004, 0.08), (0.28, 0, 0), (a + np.pi / 4, 0, 0)) for a in (0, np.pi / 2)]
    nozzle = cyl(0.045, 0.06, (-0.53, 0, 0), (0, np.pi / 2, 0))
    return {"body": paint(body, white), "nose": paint(cone, white), "band": paint(band, red),
            "fins": [paint(f, grey) for f in fins + canards], "nozzle": paint(nozzle, grey)}


OLIVE = (0.29, 0.33, 0.24)


def radar():
    olive, grey = mat(OLIVE, 0.2, 0.7, "olive"), mat((0.55, 0.57, 0.55), 0.5, 0.4, "panel")
    return {"trailer": paint(box((5.0, 2.4, 1.2), (0, 0, 0.9)), olive),
            "mast": paint(cyl(0.18, 6.0, (0, 0, 4.5)), grey),
            "antenna": paint(box((0.25, 3.2, 1.8), (0, 0, 7.6), (0, -0.25, 0)), grey)}


def launcher():
    olive, dark = mat(OLIVE, 0.2, 0.7, "olive"), mat((0.2, 0.22, 0.2), 0.4, 0.5, "dark")
    rails = [paint(box((2.6, 0.3, 0.3), (0.2, y, 2.4), (0, -0.6, 0)), dark) for y in (-0.35, 0.35)]
    return {"truck": paint(box((6.0, 2.4, 1.6), (0, 0, 1.1)), olive), "cab": paint(box((1.6, 2.4, 1.2), (2.4, 0, 2.4)), olive),
            "rails": rails}


def shorad():
    olive, dark = mat(OLIVE, 0.2, 0.7, "olive"), mat((0.15, 0.15, 0.16), 0.7, 0.35, "gun")
    turret = [paint(cyl(1.2, 0.9, (0, 0, 2.0), sections=8), olive),
              paint(box((0.8, 1.6, 0.9), (0.2, 0, 2.7)), olive)]
    barrels = [paint(cyl(0.07, 2.6, (1.6, y, 2.9), (0, np.pi / 2 - 0.35, 0), sections=10), dark) for y in (-0.45, 0.45)]
    return {"base": paint(box((5.0, 2.8, 1.5), (0, 0, 0.75)), olive), "turret": turret + barrels}


def bunker():
    conc, earth = mat((0.55, 0.54, 0.5), 0.0, 0.9, "concrete"), mat((0.36, 0.30, 0.22), 0.0, 1.0, "earth")
    berm = trimesh.creation.cone(radius=9.0, height=3.0, sections=12)
    return {"berm": paint(berm, earth), "shelter": paint(box((8.0, 5.0, 2.6), (0, 0, 1.3)), conc),
            "door": paint(box((0.2, 2.2, 1.8), (4.05, 0, 0.9)), mat((0.2, 0.2, 0.2), 0.5, 0.5, "door"))}


def mast_site(head: str):
    olive, grey = mat(OLIVE, 0.2, 0.7, "olive"), mat((0.6, 0.62, 0.6), 0.5, 0.4, "grey")
    parts = {"shelter": paint(box((3.0, 2.2, 2.2), (0, 0, 1.1)), olive), "mast": paint(cyl(0.12, 7.0, (0, 0, 5.0), sections=8), grey)}
    if head == "jammer":
        parts["head"] = [paint(box((0.2, 1.4, 1.0), (0.3, 0, 8.4)), grey), paint(box((0.2, 1.0, 0.8), (-0.3, 0, 8.4)), grey)]
    elif head == "esm":
        parts["head"] = paint(cyl(0.9, 0.25, (0, 0, 8.6), sections=16), grey)
    else:  # eo_ir ball turret
        ball = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
        ball.apply_transform(tf((0, 0, 8.4)))
        parts["head"] = [paint(ball, mat((0.25, 0.25, 0.27), 0.6, 0.3, "ball")),
                         paint(cyl(0.15, 0.1, (0.43, 0, 8.4), (0, np.pi / 2, 0)), mat((0.05, 0.1, 0.2), 0.9, 0.1, "lens"))]
    return parts


def main(src: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    export(fixed_wing(src), out / "uav_fixed_wing.glb")
    export(quad(src), out / "uav_quad.glb")
    export(interceptor(), out / "interceptor.glb")
    export(radar(), out / "radar.glb")
    export(launcher(), out / "launcher.glb")
    export(shorad(), out / "shorad.glb")
    export(bunker(), out / "bunker.glb")
    for h in ("jammer", "esm", "eo_ir"):
        export(mast_site(h), out / f"{h}.glb")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
