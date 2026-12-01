/**
 * M5 installation renderer (Cinematic): procedural, real-scale buildings per structure kind (gable / arched roofs,
 * hardened aircraft shelters, earth-covered magazines, POL tanks, lattice comms tower, water tower, ATC tower ...),
 * pavements draped on the graded terrain with runway / taxiway / helipad markings, roads, earth berms, T-walls and
 * HESCO (InstancedMesh), perimeter fences with chain-link panels, light poles, parked vehicles, aircraft and
 * helicopters (instanced, decorative), and per-structure damage states (scorch tint -> collapse + rubble) driven by
 * world/base.ts StructureTimeline.  Textures: CC0 Poly Haven asphalt_02 / concrete_floor_02 / corrugated_iron_02.
 *
 * All ENU -> Three.js conversion goes through loaders/coords.ts (enuToThree, enuYawToThreeY).
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { enuToThree, enuYawToThreeY } from '../loaders/coords';
import type { Installation, StructureInfo, StructureTimeline, WallInfo } from './base';
import { PAVEMENT_KINDS, footprintCorners, localToEnu, prng, stationsAlong } from './base';

export type Ground = (x: number, y: number) => number;
export type Tex = Record<string, THREE.Texture | undefined>;
const HAS_DOM = typeof document !== 'undefined';

// ------------------------------------------------------------------------------------------------ materials
function std(color: number | string, rough = 0.85, metal = 0, map?: THREE.Texture, extra: Partial<THREE.MeshStandardMaterialParameters> = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal, map: map ?? null, ...extra });
}
export function baseMaterials(tex: Tex) {
  return {
    asphalt: std(0x8a8a8a, 0.95, 0, tex.asphalt, { roughnessMap: tex.asphaltR ?? null, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
    concretePave: std(0xe2ddd2, 0.9, 0, tex.concrete, { roughnessMap: tex.concreteR ?? null, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }),
    gravel: std(0xd6cbb2, 1.0, 0, tex.concrete, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }),
    concrete: std(0xa9a59b, 0.9, 0, tex.concrete),
    concreteDark: std(0x7d7a73, 0.92, 0, tex.concrete),
    metal: std(0xb4babd, 0.6, 0.25, undefined, { normalMap: tex.metalN ?? null }),
    metalTan: std(0xc9b78f, 0.65, 0.2, undefined, { normalMap: tex.metalN ?? null }),
    metalGreen: std(0x74835c, 0.65, 0.2, undefined, { normalMap: tex.metalN ?? null }),
    roofDark: std(0x7a7f82, 0.65, 0.25, undefined, { normalMap: tex.metalN ?? null }),
    plywood: std(0xc2a27a, 0.9),
    tent: std(0xb7a684, 0.95),
    olive: std(0x55603d, 0.8, 0.2),
    tan: std(0xb09a6e, 0.85, 0.1),
    white: std(0xe8e6df, 0.5, 0.2),
    red: std(0xa8281f, 0.6, 0.2),
    glass: std(0x1d3346, 0.15, 0.6, undefined, { emissive: 0x0b1620, emissiveIntensity: 0.6 }),
    earth: std(0x6f6a43, 1.0, 0, tex.grass),
    hesco: std(0xb79f6f, 1.0),
    sandbag: std(0xa8946a, 1.0),
    steel: std(0x3c4146, 0.5, 0.7),
    black: std(0x161616, 0.9),
    lamp: new THREE.MeshStandardMaterial({ color: 0xfff1c8, emissive: 0xffd28a, emissiveIntensity: 1.6 }),
    beacon: new THREE.MeshStandardMaterial({ color: 0xff2a1a, emissive: 0xff2a1a, emissiveIntensity: 2.5 }),
    fence: new THREE.MeshStandardMaterial({ color: 0x9aa0a6, roughness: 0.6, metalness: 0.7, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }),
    camo: new THREE.MeshStandardMaterial({ color: 0x4d5536, roughness: 1, transparent: true, opacity: 0.85, side: THREE.DoubleSide }),
    char: std(0x171513, 1.0),
    scorch: new THREE.MeshBasicMaterial({ color: 0x0d0b0a, transparent: true, opacity: 0.7, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }),
  };
}
export type BaseMats = ReturnType<typeof baseMaterials>;

// ------------------------------------------------------------------------------------------------ primitives
function uvScale(g: THREE.BufferGeometry, s: number) { const uv = g.getAttribute('uv'); if (uv) { for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * s, uv.getY(i) * s); } return g; }
/** Box resting on y=0 in the structure frame (x along L, z along -W). */
function box(L: number, H: number, W: number, mat: THREE.Material, x = 0, y = 0, z = 0, tile = 6): THREE.Mesh {
  const g = uvScale(new THREE.BoxGeometry(L, H, W), Math.max(L, H, W) / tile);
  const m = new THREE.Mesh(g, mat); m.position.set(x, y + H / 2, z); return m;
}
function cyl(r: number, H: number, mat: THREE.Material, x = 0, y = 0, z = 0, seg = 20, rTop = r): THREE.Mesh {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, r, H, seg), mat); m.position.set(x, y + H / 2, z); return m;
}
/** Gable roof prism along x: span W, rise h, eave height y0. */
function gable(L: number, W: number, h: number, y0: number, mat: THREE.Material, over = 0.4): THREE.Mesh {
  const s = new THREE.Shape(); s.moveTo(-W / 2 - over, 0); s.lineTo(W / 2 + over, 0); s.lineTo(0, h); s.closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth: L + 2 * over, bevelEnabled: false });
  g.translate(0, 0, -(L + 2 * over) / 2); g.rotateY(Math.PI / 2); uvScale(g, 0.15);
  const m = new THREE.Mesh(g, mat); m.position.y = y0; return m;
}
/** Half-cylinder (arched roof / shelter) along x, width W, rise h, base y0. */
function arch(L: number, W: number, h: number, y0: number, mat: THREE.Material, seg = 18): THREE.Mesh {
  const g = new THREE.CylinderGeometry(W / 2, W / 2, L, seg, 1, false, 0, Math.PI);
  g.rotateZ(Math.PI / 2); // axis along x, arc (theta in [0, pi]) upward, span along z
  g.scale(1, (2 * h) / W, 1); uvScale(g, Math.max(L, W) / 8);
  const m = new THREE.Mesh(g, mat); m.position.y = y0; return m;
}

// ------------------------------------------------------------------------------------------------ per-kind builders
type Builder = (s: StructureInfo, M: BaseMats) => THREE.Object3D[];
const B: Record<string, Builder> = {
  barracks: (s, M) => {
    const out: THREE.Object3D[] = [box(s.L, s.H * 0.7, s.W, M.plywood), gable(s.L, s.W, s.H * 0.3, s.H * 0.7, M.roofDark)];
    for (let i = -1; i <= 1; i += 2) out.push(box(1.2, 2.1, 0.15, M.steel, i * s.L * 0.3, 0, s.W / 2 + 0.05));
    out.push(box(s.L * 0.9, 1.1, 0.5, M.sandbag, 0, 0, s.W / 2 + 1.8)); // sandbag blast wall along the door side
    return out;
  },
  dfac: (s, M) => [box(s.L, s.H * 0.75, s.W, M.metalTan), gable(s.L, s.W, s.H * 0.25, s.H * 0.75, M.roofDark),
    box(3, 2.5, 2, M.white, s.L / 2 - 3, s.H * 0.75, 0)],
  medical: (s, M) => [box(s.L, s.H, s.W, M.white), box(s.L * 0.45, 0.15, 2.2, M.red, 0, s.H, 0), box(2.2, 0.16, s.W * 0.7, M.red, 0, s.H, 0),
    box(4, 3, 0.2, M.red, s.L / 2 - 4, 0, s.W / 2 + 0.1)],
  warehouse: (s, M) => [box(s.L, s.H * 0.8, s.W, M.metalTan), gable(s.L, s.W, s.H * 0.2, s.H * 0.8, M.metal),
    ...[-1, 0, 1].map((i) => box(5, 5, 0.2, M.steel, i * s.L * 0.3, 0, s.W / 2 + 0.1))],
  maintenance: (s, M) => [box(s.L, s.H * 0.8, s.W, M.metalGreen), gable(s.L, s.W, s.H * 0.2, s.H * 0.8, M.metal),
    ...[-1, 0, 1].map((i) => box(6, 5.5, 0.2, M.steel, i * s.L * 0.3, 0, s.W / 2 + 0.1))],
  fire_station: (s, M) => [box(s.L, s.H, s.W, M.concrete), ...[-1, 0, 1].map((i) => box(4.5, 4.5, 0.2, M.red, i * s.L * 0.3, 0, s.W / 2 + 0.1)),
    box(s.L + 1, 0.4, s.W + 1, M.concreteDark, 0, s.H, 0)],
  ecp: (s, M) => [box(s.L * 0.5, s.H, s.W, M.concrete), box(s.L, 0.4, s.W + 4, M.metal, 0, s.H + 0.8, 0),
    cyl(0.15, s.H + 0.8, M.steel, s.L / 2, 0, s.W / 2 + 1.8, 6), cyl(0.15, s.H + 0.8, M.steel, s.L / 2, 0, -s.W / 2 - 1.8, 6),
    box(0.15, 0.15, 6, M.red, s.L / 2 + 3, 1.0, 0)],
  toc: (s, M) => {
    const out: THREE.Object3D[] = [box(s.L, s.H, s.W, M.concrete), box(3, 1.4, 2, M.white, -s.L / 4, s.H, 0), box(3, 1.4, 2, M.white, s.L / 4, s.H, 0)];
    for (const [x, h] of [[s.L / 2 - 2, 9], [s.L / 2 - 4, 6], [-s.L / 2 + 2, 7]] as const) out.push(cyl(0.08, h, M.steel, x, s.H, s.W / 2 - 1, 5));
    const net = new THREE.Mesh(new THREE.PlaneGeometry(s.L + 8, s.W + 8, 8, 6), M.camo);
    const p = net.geometry.getAttribute('position'); const R = prng(s.id * 7 + 3);
    for (let i = 0; i < p.count; i++) p.setZ(i, (R() - 0.5) * 0.9 + (Math.abs(p.getX(i)) > s.L / 2 + 2 || Math.abs(p.getY(i)) > s.W / 2 + 2 ? -2.5 : 0));
    net.geometry.computeVertexNormals(); net.rotation.x = -Math.PI / 2; net.position.y = s.H + 2.2; out.push(net);
    return out;
  },
  generator: (s, M) => {
    const out: THREE.Object3D[] = [];
    for (const z of [-s.W * 0.25, s.W * 0.25]) { out.push(box(s.L * 0.8, 2.6, 2.4, M.olive, 0, 0, z)); out.push(cyl(0.18, 4.2, M.steel, s.L * 0.3, 0, z, 8)); }
    out.push(cyl(1.1, 2.4, M.olive, -s.L * 0.45, 0, 0, 12)); // day tank
    return out;
  },
  satcom: (s, M) => {
    const dish = new THREE.Mesh(new THREE.SphereGeometry(2.4, 20, 10, 0, Math.PI * 2, 0, Math.PI / 3.2), M.white);
    dish.material.side = THREE.DoubleSide; dish.rotation.x = -Math.PI / 2.6; dish.position.set(0, 3.2, 0);
    return [box(s.L * 0.6, 1.2, s.W * 0.6, M.olive), cyl(0.2, 2.5, M.steel, 0, 1.2, 0, 8), dish];
  },
  radar_shelter: (s, M) => [box(s.L, s.H * 0.85, s.W, M.olive), cyl(0.1, s.H + 3, M.steel, s.L / 2 - 0.4, 0, 0, 5)],
  hangar: (s, M) => [box(s.L, s.H * 0.45, s.W, M.metal), arch(s.L, s.W, s.H * 0.55, s.H * 0.45, M.metal, 22),
    box(0.25, s.H * 0.42, s.W * 0.85, M.steel, s.L / 2 + 0.1, 0, 0), box(0.25, s.H * 0.42, s.W * 0.85, M.steel, -s.L / 2 - 0.1, 0, 0)],
  aircraft_shelter: (s, M) => {
    // HAS: reinforced concrete arch, sliding door at the -L end, rear exhaust block, earth cover on the flanks
    const out: THREE.Object3D[] = [arch(s.L, s.W, s.H, 0, M.concrete, 22), box(0.8, s.H * 0.92, s.W * 0.92, M.steel, -s.L / 2 - 0.4, 0, 0),
      box(2.0, s.H * 0.5, s.W * 0.5, M.concreteDark, s.L / 2 + 1, 0, 0)];
    for (const z of [-1, 1]) { const b = box(s.L, s.H * 0.35, 3, M.earth, 0, 0, z * (s.W / 2 + 1.2)); out.push(b); }
    return out;
  },
  atc_tower: (s, M) => [box(s.L * 0.6, s.H - 5, s.W * 0.6, M.concrete), box(s.L * 1.15, 3.6, s.W * 1.15, M.glass, 0, s.H - 5, 0),
    box(s.L * 1.3, 0.6, s.W * 1.3, M.concreteDark, 0, s.H - 1.4, 0), cyl(0.06, 4, M.steel, 0, s.H - 0.8, 0, 5),
    box(s.L * 2.2, 3.4, s.W * 1.5, M.concrete, 0, 0, 0)],
  comms_tower: (s, M) => {
    const out: THREE.Object3D[] = []; const n = 9, h = s.H / n;
    for (let i = 0; i < n; i++) {
      const r0 = 1.9 * (1 - (i / n) * 0.75), r1 = 1.9 * (1 - ((i + 1) / n) * 0.75);
      const seg = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, h, 3, 1, true), i % 2 ? M.white : M.red);
      (seg.material as THREE.Material).side = THREE.DoubleSide;
      seg.position.y = i * h + h / 2; out.push(seg);
      const wire = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.CylinderGeometry(r1, r0, h, 3, 2, true)), new THREE.LineBasicMaterial({ color: 0x2b2b2b }));
      wire.position.copy(seg.position); out.push(wire);
    }
    // the lattice reads as a light frame: thin solid core + panel antennas + dishes + aviation beacon
    for (let k = 0; k < 3; k++) { const a = (k * 2 * Math.PI) / 3; out.push(box(0.4, 2.2, 0.9, M.white, Math.cos(a) * 0.9, s.H - 6, Math.sin(a) * 0.9)); }
    const dish = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 0.5, 14), M.white); dish.rotation.z = Math.PI / 2; dish.position.set(0.9, s.H * 0.6, 0); out.push(dish);
    const bcn = new THREE.Mesh(new THREE.SphereGeometry(0.45, 10, 8), M.beacon); bcn.position.y = s.H + 0.4; out.push(bcn);
    out.forEach((o) => (o.userData.thin = true));
    return out;
  },
  water_tower: (s, M) => {
    const out: THREE.Object3D[] = []; const legH = s.H * 0.65, r = Math.min(s.L, s.W) / 2;
    for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as [number, number][]) out.push(cyl(0.25, legH, M.steel, x * r * 0.7, 0, z * r * 0.7, 6));
    out.push(cyl(r, s.H * 0.28, M.white, 0, legH, 0, 24), cyl(0.05, s.H * 0.07, M.white, 0, legH + s.H * 0.28, 0, 24, r * 1.0));
    const cone = new THREE.Mesh(new THREE.ConeGeometry(r * 1.02, s.H * 0.07, 24), M.white); cone.position.y = legH + s.H * 0.28 + s.H * 0.035; out.push(cone);
    return out;
  },
  guard_tower: (s, M) => {
    const out: THREE.Object3D[] = []; const legH = s.H - 3;
    for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as [number, number][]) out.push(box(0.25, legH, 0.25, M.plywood, x * 1.6, 0, z * 1.6));
    out.push(box(s.L, 1.2, s.W, M.sandbag, 0, legH, 0), box(s.L * 0.9, 0.2, s.W * 0.9, M.roofDark, 0, legH + 2.6, 0));
    for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as [number, number][]) out.push(box(0.12, 1.4, 0.12, M.plywood, x * 1.8, legH + 1.2, z * 1.8));
    return out;
  },
  fuel_tank: (s, M) => {
    const r = Math.min(s.L, s.W) / 2;
    const out: THREE.Object3D[] = [cyl(r, s.H, M.tan, 0, 0, 0, 28)];
    const roof = new THREE.Mesh(new THREE.ConeGeometry(r * 1.01, 0.9, 28), M.tan); roof.position.y = s.H + 0.45; out.push(roof);
    const rail = new THREE.Mesh(new THREE.TorusGeometry(r * 0.98, 0.05, 4, 28), M.steel); rail.rotation.x = Math.PI / 2; rail.position.y = s.H + 1.0; out.push(rail);
    out.push(box(0.8, s.H, 0.8, M.steel, r + 0.4, 0, 0)); // stair tower
    return out;
  },
  fuel_pump: (s, M) => [box(s.L, 0.35, s.W + 2, M.white, 0, 4.0, 0), ...[-1, 1].map((i) => box(0.3, 4.0, 0.3, M.steel, i * s.L * 0.4, 0, 0)),
    ...[-1, 0, 1].map((i) => box(0.9, 1.6, 0.6, M.red, i * s.L * 0.25, 0, 0))],
  ammo_magazine: (s, M) => {
    // earth-covered magazine (igloo): grassed earth arch + concrete headwall with steel door at the -L end
    const out: THREE.Object3D[] = [arch(s.L, s.W + 4, s.H + 1, 0, M.earth, 16), box(0.8, s.H + 0.4, s.W + 6, M.concrete, -s.L / 2 - 0.4, 0, 0),
      box(0.2, 3.2, 3.5, M.steel, -s.L / 2 - 0.9, 0, 0)];
    return out;
  },
  bunker: (s, M) => [box(s.L, s.H * 0.8, s.W, M.concreteDark), arch(s.L, s.W + 3, s.H * 0.6, s.H * 0.5, M.earth, 10),
    box(s.L + 2, 1.0, 0.6, M.sandbag, 0, 0, s.W / 2 + 1.6), box(s.L + 2, 1.0, 0.6, M.sandbag, 0, 0, -s.W / 2 - 1.6)],
};

// ------------------------------------------------------------------------------------------------ the base
export interface BaseStructure { info: StructureInfo; group: THREE.Group; body: THREE.Group; mats: THREE.MeshStandardMaterial[]; baseColors: THREE.Color[]; scorch: THREE.Mesh; rubbleIdx: [number, number] }

export class BaseModel {
  root = new THREE.Group();
  structures: BaseStructure[] = [];
  counts: Record<string, number> = {};
  private rubble!: THREE.InstancedMesh;
  private rubbleMats: THREE.Matrix4[] = [];
  private M: BaseMats;
  private state: { destroyed: boolean; tint: number }[] = [];

  constructor(public I: Installation, private ground: Ground, tex: Tex = {}, opts: { shadows?: boolean } = {}) {
    this.M = baseMaterials(tex);
    this.root.name = 'installation';
    this.buildPads();
    this.buildPavements();
    this.buildRoads();
    this.buildStructures();
    this.buildWalls();
    this.buildFences();
    this.buildLights();
    this.buildVehicles();
    this.buildAircraft();
    this.buildRubble();
    if (opts.shadows !== false) this.root.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh && !(m.material as THREE.Material).transparent) { m.castShadow = !o.userData.noCast; m.receiveShadow = true; } });
  }

  private P(x: number, y: number, dz = 0) { return enuToThree(x, y, this.ground(x, y) + dz); }

  /** Draped grid quad (oriented box footprint) following the ground. */
  private drape(cx: number, cy: number, L: number, W: number, yawDeg: number, mat: THREE.Material, dz: number, cell = 10, uvTile = 20): THREE.Mesh {
    const nu = Math.max(1, Math.ceil(L / cell)), nv = Math.max(1, Math.ceil(W / cell));
    const pos: number[] = [], uv: number[] = [], idx: number[] = [];
    const s = { cx, cy, yaw_deg: yawDeg };
    for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
      const u = -L / 2 + (L * i) / nu, v = -W / 2 + (W * j) / nv; const [x, y] = localToEnu(s, u, v); const p = this.P(x, y, dz);
      pos.push(p.x, p.y, p.z); uv.push((u + L / 2) / uvTile, (v + W / 2) / uvTile);
    }
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); } // CCW seen from above (u x v = up)
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat); m.userData.noCast = true; return m;
  }
  /** Draped ribbon along a polyline. */
  private ribbon(pts: [number, number][], W: number, mat: THREE.Material, dz: number, step = 8, uvTile = 12): THREE.Mesh {
    const st = stationsAlong(pts, step); const last = pts[pts.length - 1]!;
    if (st.length) st.push({ x: last[0], y: last[1], yaw: st[st.length - 1]!.yaw });
    const pos: number[] = [], uv: number[] = [], idx: number[] = []; let acc = 0;
    st.forEach((p, i) => {
      if (i) acc += Math.hypot(p.x - st[i - 1]!.x, p.y - st[i - 1]!.y);
      const nx = -Math.sin(p.yaw), ny = Math.cos(p.yaw);
      for (const sgn of [-1, 1]) { const x = p.x + nx * sgn * W / 2, y = p.y + ny * sgn * W / 2; const q = this.P(x, y, dz); pos.push(q.x, q.y, q.z); uv.push(acc / uvTile, (sgn + 1) / 2 * W / uvTile); }
      if (i) { const a = (i - 1) * 2; idx.push(a, a + 2, a + 1, a + 2, a + 3, a + 1); } // CCW seen from above
    });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat); m.userData.noCast = true; return m;
  }

  private buildPads() {
    // compacted gravel cantonment surface over the graded airfield pad (slightly inset from the earthworks blend)
    for (const p of this.I.pads) {
      if ((p.L ?? 0) < 200) continue;
      this.root.add(this.drape(p.cx, p.cy, p.L - 40, p.W - 40, p.yaw_deg ?? 0, this.M.gravel, 0.12, 20, 40));
    }
    this.count('pads', this.I.pads.length);
  }

  private buildPavements() {
    for (const s of this.I.structures) {
      if (!PAVEMENT_KINDS.has(s.kind)) continue;
      const mat = s.kind === 'runway' || s.kind === 'taxiway' ? this.M.asphalt : this.M.concretePave;
      const m = this.drape(s.cx, s.cy, s.L, s.W, s.yaw_deg, mat, 0.3, s.kind === 'runway' ? 25 : 10, s.kind === 'runway' ? 30 : 16);
      this.root.add(m);
      if (HAS_DOM) {
        const tx = markingTexture(s);
        if (tx) {
          const mm = new THREE.MeshBasicMaterial({ map: tx, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3 });
          const ov = this.drape(s.cx, s.cy, s.L, s.W, s.yaw_deg, mm, 0.38, s.kind === 'runway' ? 25 : 10, 1);
          // overlay uv: 0..1 across the whole footprint
          const uv = ov.geometry.getAttribute('uv'); let mu = 0, mv = 0; for (let i = 0; i < uv.count; i++) { mu = Math.max(mu, uv.getX(i)); mv = Math.max(mv, uv.getY(i)); }
          for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / mu, uv.getY(i) / mv);
          this.root.add(ov);
        }
      }
      this.count('pavements');
    }
  }

  private buildRoads() {
    for (const r of this.I.roads) { this.root.add(this.ribbon(r.pts, r.W, this.M.asphalt, 0.25)); this.count('roads'); }
  }

  private buildStructures() {
    for (const s of this.I.structures) {
      const g = new THREE.Group(); g.name = s.name;
      const z = this.ground(s.cx, s.cy);
      g.position.copy(enuToThree(s.cx, s.cy, z));
      g.rotation.y = enuYawToThreeY((s.yaw_deg * Math.PI) / 180);
      const builder = B[s.kind];
      let parts: THREE.Object3D[] = [];
      if (builder) {
        parts = builder(s, this.M);
        // foundation slab hides residual terrain mismatch at the footprint edge
        if (!['comms_tower', 'water_tower', 'guard_tower', 'fuel_pump'].includes(s.kind)) parts.push(box(s.L + 0.6, 2.0, s.W + 0.6, this.M.concreteDark, 0, -1.85, 0));
      } else if (s.kind === 'vehicle_park') {
        // hardstand only; vehicles are instanced in buildVehicles
      } else if (!PAVEMENT_KINDS.has(s.kind)) parts = [box(s.L, s.H, s.W, this.M.concrete)];
      // per-structure material clones so damage can tint each building independently
      const mats: THREE.MeshStandardMaterial[] = [], baseColors: THREE.Color[] = [], cache = new Map<THREE.Material, THREE.MeshStandardMaterial>();
      for (const p of parts) p.traverse((o) => {
        const m = o as THREE.Mesh; if (!m.isMesh) return;
        const src = m.material as THREE.MeshStandardMaterial;
        if (!(src instanceof THREE.MeshStandardMaterial) || src.transparent || src.emissiveIntensity > 1) return;
        let c = cache.get(src); if (!c) { c = src.clone(); cache.set(src, c); mats.push(c); baseColors.push(c.color.clone()); }
        m.material = c;
      });
      const body = new THREE.Group(); parts.forEach((p) => body.add(p)); g.add(body);
      const sc = new THREE.Mesh(new THREE.CircleGeometry(1, 24), this.M.scorch.clone());
      sc.rotation.x = -Math.PI / 2; sc.position.y = 0.45; sc.visible = false; g.add(sc);
      this.root.add(g);
      this.structures.push({ info: s, group: g, body, mats, baseColors, scorch: sc, rubbleIdx: [0, 0] });
      this.state.push({ destroyed: false, tint: -1 });
      this.count(`kind:${s.kind}`);
    }
  }

  private buildWalls() {
    const tw: THREE.Matrix4[] = [], hs: THREE.Matrix4[] = [];
    const m4 = (x: number, y: number, yaw: number, sy = 1, dz = 0) => new THREE.Matrix4().compose(this.P(x, y, dz), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), enuYawToThreeY(yaw)), new THREE.Vector3(1, sy, 1));
    for (const w of this.I.walls) {
      if (w.kind === 'berm') { this.root.add(this.berm(w)); this.count('berm_segments', w.pts.length - 1); continue; }
      if (w.kind === 't_wall') { for (const p of stationsAlong(w.pts, 1.25, 0.6)) tw.push(m4(p.x, p.y, p.yaw, w.H / 3.7)); continue; }
      for (const p of stationsAlong(w.pts, 1.1, 0.55)) hs.push(m4(p.x, p.y, p.yaw, w.H / 2.2));
    }
    // T-wall: 3.7 m x 1.2 m panel on a 2.4 m deep footing (inverted T); HESCO: 1.1 m gabion bastion cells, 2 high
    const tg = mergeGeometries([new THREE.BoxGeometry(1.18, 3.4, 0.3).translate(0, 2.0, 0), new THREE.BoxGeometry(1.18, 0.3, 2.4).translate(0, 0.15, 0)]);
    const hg = mergeGeometries([new THREE.BoxGeometry(1.08, 1.08, 1.08).translate(0, 0.54, 0), new THREE.BoxGeometry(1.08, 1.08, 1.08).translate(0, 1.64, 0)]);
    this.root.add(this.instanced(tg, this.M.concrete, tw, 't_wall_panels'), this.instanced(hg, this.M.hesco, hs, 'hesco_cells'));
  }
  private berm(w: WallInfo): THREE.Mesh {
    // trapezoidal earth berm cross-section swept along the polyline (base T, crest 0.3 T, height H)
    const st = stationsAlong(w.pts, 6); const last = w.pts[w.pts.length - 1]!; st.push({ x: last[0], y: last[1], yaw: st[st.length - 1]?.yaw ?? 0 });
    const prof: [number, number][] = [[-w.T / 2, -0.4], [-w.T * 0.15, w.H], [w.T * 0.15, w.H], [w.T / 2, -0.4]];
    const pos: number[] = [], uv: number[] = [], idx: number[] = [];
    st.forEach((p, i) => {
      const nx = -Math.sin(p.yaw), ny = Math.cos(p.yaw);
      prof.forEach(([o, h], k) => { const x = p.x + nx * o, y = p.y + ny * o; const q = this.P(x, y, h); pos.push(q.x, q.y, q.z); uv.push(i * 0.4, k * 0.3); });
      if (i) for (let k = 0; k < 3; k++) { const a = (i - 1) * 4 + k, b = i * 4 + k; idx.push(a, b, a + 1, a + 1, b, b + 1); }
    });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    const m = new THREE.Mesh(g, this.M.earth); m.material.side = THREE.DoubleSide; return m;
  }

  private buildFences() {
    const posts: THREE.Matrix4[] = [];
    for (const f of this.I.fences) {
      for (const p of stationsAlong(f.pts, 3.0)) posts.push(new THREE.Matrix4().compose(this.P(p.x, p.y, 0), new THREE.Quaternion(), new THREE.Vector3(1, f.H / 2.4, 1)));
      // chain-link panels: vertical ribbon following the ground
      const st = stationsAlong(f.pts, 6); const last = f.pts[f.pts.length - 1]!; st.push({ x: last[0], y: last[1], yaw: 0 });
      const pos: number[] = [], uv: number[] = [], idx: number[] = []; let acc = 0;
      st.forEach((p, i) => {
        if (i) acc += Math.hypot(p.x - st[i - 1]!.x, p.y - st[i - 1]!.y);
        const zb = this.ground(p.x, p.y); const a = enuToThree(p.x, p.y, zb + 0.1), b = enuToThree(p.x, p.y, zb + f.H);
        pos.push(a.x, a.y, a.z, b.x, b.y, b.z); uv.push(acc / 2.4, 0, acc / 2.4, 1);
        if (i) { const k = (i - 1) * 2; idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
      });
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
      const mat = this.M.fence.clone(); if (HAS_DOM) { mat.map = chainLinkTexture(); mat.alphaTest = 0.2; mat.opacity = 0.9; }
      const m = new THREE.Mesh(g, mat); m.userData.noCast = true; this.root.add(m);
      this.count('fence_m', Math.round(acc));
    }
    const pg = mergeGeometries([new THREE.CylinderGeometry(0.05, 0.05, 2.4, 5).translate(0, 1.2, 0), new THREE.TorusGeometry(0.35, 0.03, 3, 10).rotateY(Math.PI / 2).translate(0, 2.55, 0)]);
    this.root.add(this.instanced(pg, this.M.steel, posts, 'fence_posts'));
  }

  private buildLights() {
    const poles: THREE.Matrix4[] = [], heads: THREE.Matrix4[] = [];
    for (const r of this.I.roads) {
      stationsAlong(r.pts, 45, 20).forEach((p, i) => {
        const side = i % 2 ? 1 : -1, ox = -Math.sin(p.yaw) * side * (r.W / 2 + 1.5), oy = Math.cos(p.yaw) * side * (r.W / 2 + 1.5);
        const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), enuYawToThreeY(p.yaw + (side > 0 ? -Math.PI / 2 : Math.PI / 2)));
        poles.push(new THREE.Matrix4().compose(this.P(p.x + ox, p.y + oy, 0), q, new THREE.Vector3(1, 1, 1)));
        heads.push(new THREE.Matrix4().compose(this.P(p.x + ox, p.y + oy, 0), q, new THREE.Vector3(1, 1, 1)));
      });
    }
    const pole = mergeGeometries([new THREE.CylinderGeometry(0.09, 0.14, 9, 6).translate(0, 4.5, 0), new THREE.BoxGeometry(1.6, 0.08, 0.08).translate(0.8, 8.9, 0)]);
    const head = new THREE.BoxGeometry(0.7, 0.18, 0.35).translate(1.5, 8.8, 0);
    this.root.add(this.instanced(pole, this.M.steel, poles, 'light_poles'), this.instanced(head, this.M.lamp, heads, 'light_heads'));
  }

  private buildVehicles() {
    // MTV-class trucks and HMMWV-class utility vehicles: deterministic rows in the vehicle park + a few at the motor pool
    const R = prng(4242), trucks: THREE.Matrix4[] = [], cabs: THREE.Matrix4[] = [], hmv: THREE.Matrix4[] = [];
    const place = (x: number, y: number, yaw: number, truck: boolean) => {
      const m = new THREE.Matrix4().compose(this.P(x, y, 0), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), enuYawToThreeY(yaw)), new THREE.Vector3(1, 1, 1));
      (truck ? trucks : hmv).push(m); if (truck) cabs.push(m);
    };
    for (const s of this.I.structures) {
      if (s.kind !== 'vehicle_park') continue;
      const rows = Math.max(1, Math.floor(s.W / 12)), cols = Math.max(1, Math.floor(s.L / 5));
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        if (R() < 0.18) continue; // empty bays
        const u = -s.L / 2 + 2.5 + c * 5, v = -s.W / 2 + 6 + r * 12; const [x, y] = localToEnu(s, u, v);
        place(x, y, (s.yaw_deg * Math.PI) / 180 + Math.PI / 2 + (r % 2 ? Math.PI : 0), R() < 0.55);
      }
    }
    for (const s of this.I.structures) if (s.kind === 'maintenance' || s.kind === 'ecp' || s.kind === 'toc') {
      for (let i = 0; i < 3; i++) { const [x, y] = localToEnu(s, -s.L / 2 + 4 + i * 5, s.W / 2 + 9); place(x, y, (s.yaw_deg * Math.PI) / 180 + Math.PI / 2, i === 1); }
    }
    const truckG = mergeGeometries([new THREE.BoxGeometry(2.4, 1.3, 5.2).translate(0, 1.55, -0.9), new THREE.BoxGeometry(2.42, 1.3, 4.0).translate(0, 2.6, -1.4)]); // bed + canvas
    const cabG = mergeGeometries([new THREE.BoxGeometry(2.4, 1.9, 2.0).translate(0, 1.85, 2.6), ...[-1.8, 0.2, 2.6].flatMap((z) => [-1.1, 1.1].map((x) => new THREE.CylinderGeometry(0.55, 0.55, 0.4, 10).rotateZ(Math.PI / 2).translate(x, 0.55, z)))]);
    const hmvG = mergeGeometries([new THREE.BoxGeometry(2.2, 1.0, 4.6).translate(0, 0.95, 0), new THREE.BoxGeometry(2.0, 0.8, 2.4).translate(0, 1.85, -0.3)]);
    this.root.add(this.instanced(truckG, this.M.tan, trucks, 'trucks'), this.instanced(cabG, this.M.olive, cabs, 'truck_cabs'), this.instanced(hmvG, this.M.tan, hmv, 'utility_vehicles'));
  }

  private buildAircraft() {
    // Decorative (not sim entities): two tactical transports on the apron, utility helicopters on the helipads.
    const ap = this.I.structures.find((s) => s.kind === 'apron');
    if (ap) for (const u of [-70, 60]) {
      const [x, y] = localToEnu(ap, u, 5); const g = new THREE.Group();
      const fus = new THREE.Mesh(new THREE.CylinderGeometry(2.1, 1.6, 29, 14).rotateX(Math.PI / 2), this.M.metalGreen); fus.position.y = 3.2;
      const nose = new THREE.Mesh(new THREE.SphereGeometry(2.1, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2), this.M.metalGreen); nose.position.set(0, 3.2, 14.5);
      const wing = new THREE.Mesh(new THREE.BoxGeometry(40, 0.6, 4.2), this.M.metalGreen); wing.position.set(0, 5.4, 1);
      const tail = new THREE.Mesh(new THREE.BoxGeometry(0.5, 7, 4), this.M.metalGreen); tail.position.set(0, 7.5, -12.5);
      const stab = new THREE.Mesh(new THREE.BoxGeometry(15, 0.4, 3), this.M.metalGreen); stab.position.set(0, 5.2, -13);
      g.add(fus, nose, wing, tail, stab);
      for (const xe of [-13, -7, 7, 13]) { const e = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, 4, 8).rotateX(Math.PI / 2), this.M.steel); e.position.set(xe, 4.9, 2.6); g.add(e); }
      g.position.copy(this.P(x, y, 0)); g.rotation.y = enuYawToThreeY(Math.PI / 2 + 0.2 * Math.sign(u)); this.root.add(g); this.count('aircraft');
    }
    for (const s of this.I.structures) if (s.kind === 'helipad') {
      const g = new THREE.Group();
      const body = new THREE.Mesh(new THREE.CapsuleGeometry(1.2, 4.5, 6, 10).rotateX(Math.PI / 2), this.M.olive); body.position.y = 1.9;
      const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.4, 7, 6).rotateX(Math.PI / 2), this.M.olive); boom.position.set(0, 2.3, -6);
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.2, 1.8, 1.0), this.M.olive); fin.position.set(0, 3.0, -9.3);
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.8, 6), this.M.steel); mast.position.y = 3.6;
      g.add(body, boom, fin, mast);
      for (let k = 0; k < 4; k++) { const bl = new THREE.Mesh(new THREE.BoxGeometry(14.5, 0.06, 0.5), this.M.black); bl.position.y = 4.0; bl.rotation.y = (k * Math.PI) / 4 + s.id; g.add(bl); }
      g.position.copy(this.P(s.cx, s.cy, 0.3)); g.rotation.y = enuYawToThreeY(Math.PI / 2 + 0.3 * s.id); this.root.add(g); this.count('helicopters');
    }
  }

  private buildRubble() {
    // one pooled InstancedMesh of debris blocks; each structure owns a slice that is shown once it is destroyed
    const per = 26, n = this.structures.length * per;
    this.rubble = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), this.M.char, Math.max(n, 1));
    const hide = new THREE.Matrix4().makeScale(0, 0, 0);
    this.structures.forEach((st, k) => {
      st.rubbleIdx = [k * per, (k + 1) * per];
      const s = st.info, R = prng(1000 + s.id);
      for (let i = 0; i < per; i++) {
        const u = (R() - 0.5) * s.L * 1.1, v = (R() - 0.5) * s.W * 1.1; const [x, y] = localToEnu(s, u, v);
        const sz = Math.min(3, 0.4 + R() * Math.max(1, Math.min(s.L, s.W) * 0.12));
        const m = new THREE.Matrix4().compose(this.P(x, y, sz * 0.3), new THREE.Quaternion().setFromEuler(new THREE.Euler(R() * 3, R() * 3, R() * 3)), new THREE.Vector3(sz, sz * (0.4 + R() * 0.6), sz * (0.6 + R() * 0.8)));
        this.rubbleMats.push(m); this.rubble.setMatrixAt(k * per + i, hide);
      }
    });
    this.rubble.castShadow = true; this.rubble.receiveShadow = true; this.root.add(this.rubble);
  }

  private instanced(g: THREE.BufferGeometry, mat: THREE.Material, ms: THREE.Matrix4[], name: string): THREE.InstancedMesh {
    const im = new THREE.InstancedMesh(g, mat, Math.max(ms.length, 1)); im.name = name;
    ms.forEach((m, i) => im.setMatrixAt(i, m)); im.count = ms.length; im.instanceMatrix.needsUpdate = true; im.computeBoundingSphere();
    this.count(name, ms.length); return im;
  }
  private count(k: string, n = 1) { this.counts[k] = (this.counts[k] ?? 0) + n; }

  /** Apply damage states at time t (scorch tint, collapse, rubble).  Returns structures currently burning/smoking. */
  update(tl: StructureTimeline, t: number): { burning: BaseStructure[]; smoldering: BaseStructure[] } {
    const burning: BaseStructure[] = [], smoldering: BaseStructure[] = [];
    const hide = new THREE.Matrix4().makeScale(0, 0, 0); let rubbleDirty = false;
    this.structures.forEach((st, k) => {
      const S = tl.at(k, t), s = st.info, prev = this.state[k]!;
      const dmg = Math.min(1, 1 - S.hp), tint = Math.round(dmg * 20) / 20;
      if (tint !== prev.tint || S.destroyed !== prev.destroyed) {
        const c = new THREE.Color(0x14110f);
        st.mats.forEach((m, i) => m.color.copy(st.baseColors[i]!).lerp(c, S.destroyed ? 0.85 : Math.min(0.75, dmg * 0.9)));
        st.scorch.visible = dmg > 0.03 || S.destroyed;
        const r = Math.max(s.L, s.W) * (S.destroyed ? 0.85 : 0.35 + dmg * 0.5) + 3; st.scorch.scale.set(r, r, 1);
        if (!PAVEMENT_KINDS.has(s.kind)) {
          // collapse: destroyed buildings slump to a fraction of their height and lean; towers topple
          const tall = s.H > 2 * Math.max(s.L, s.W);
          st.body.scale.y = S.destroyed ? (tall ? 0.12 : 0.32) : 1;
          st.body.rotation.z = S.destroyed ? 0.04 : 0;
        }
        const [a, b] = st.rubbleIdx;
        for (let i = a; i < b; i++) this.rubble.setMatrixAt(i, S.destroyed && !PAVEMENT_KINDS.has(s.kind) ? this.rubbleMats[i]! : hide);
        rubbleDirty = true; prev.tint = tint; prev.destroyed = S.destroyed;
      }
      if (S.burning) burning.push(st); else if (S.destroyed || S.burnedOut) smoldering.push(st);
    });
    if (rubbleDirty) this.rubble.instanceMatrix.needsUpdate = true;
    return { burning, smoldering };
  }

  /** Roof-centre of a structure in Three.js coordinates. */
  top(st: BaseStructure, out = new THREE.Vector3()): THREE.Vector3 {
    const s = st.info; return enuToThree(s.cx, s.cy, this.ground(s.cx, s.cy) + s.H, out);
  }
  centroid(): [number, number] {
    const S = this.I.structures.length > 0 ? this.I.structures : [{ cx: 0, cy: 0 }];
    return [S.reduce((a, s) => a + s.cx, 0) / S.length, S.reduce((a, s) => a + s.cy, 0) / S.length];
  }
}

// ------------------------------------------------------------------------------------------------ canvas textures
function markingTexture(s: StructureInfo): THREE.Texture | null {
  if (!HAS_DOM) return null;
  const c = document.createElement('canvas'), g = c.getContext('2d')!;
  if (s.kind === 'runway') {
    const pxm = 3; c.width = Math.min(4096, Math.round(s.L * pxm)); c.height = Math.round(s.W * 8);
    const sx = c.width / s.L, sy = c.height / s.W; g.clearRect(0, 0, c.width, c.height); g.fillStyle = 'rgba(240,240,235,0.92)';
    g.fillRect(0, 0.6 * sy, c.width, 0.9 * sy); g.fillRect(0, c.height - 1.5 * sy, c.width, 0.9 * sy); // edge lines
    for (let x = 140; x < s.L - 140; x += 60) g.fillRect(x * sx, (s.W / 2 - 0.45) * sy, 36 * sx, 0.9 * sy); // centerline
    for (const end of [0, 1]) {
      const x0 = end ? s.L - 6 - 30 : 6; // threshold piano keys
      for (let k = 0; k < 8; k++) { const y = 2.5 + k * 3.2; g.fillRect(x0 * sx, y * sy, 30 * sx, 1.8 * sy); }
      const ax = end ? s.L - 300 - 45 : 300; g.fillRect(ax * sx, 6 * sy, 45 * sx, 4 * sy); g.fillRect(ax * sx, (s.W - 10) * sy, 45 * sx, 4 * sy); // aiming points
      for (const tz of [150, 450]) { const tx = end ? s.L - tz - 22 : tz; g.fillRect(tx * sx, 7 * sy, 22 * sx, 1.8 * sy); g.fillRect(tx * sx, (s.W - 8.8) * sy, 22 * sx, 1.8 * sy); }
      g.save(); g.translate((end ? s.L - 50 : 50) * sx, (s.W / 2) * sy); g.rotate(end ? Math.PI / 2 : -Math.PI / 2);
      g.font = `bold ${Math.round(16 * sy)}px DejaVu Sans, Arial`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.scale(1, (sx / sy) * 1.0);
      g.fillText(end ? '27' : '09', 0, 0); g.restore();
    }
  } else if (s.kind === 'taxiway') {
    c.width = 2048; c.height = 64; const sy = c.height / s.W; g.fillStyle = 'rgba(232,190,40,0.95)';
    g.fillRect(0, (s.W / 2 - 0.15) * sy, c.width, 0.3 * sy + 1); g.fillRect(0, 0.4 * sy, c.width, 0.2 * sy + 1); g.fillRect(0, c.height - 0.6 * sy, c.width, 0.2 * sy + 1);
  } else if (s.kind === 'helipad') {
    c.width = c.height = 256; g.strokeStyle = 'rgba(240,240,235,0.95)'; g.lineWidth = 10; g.beginPath(); g.arc(128, 128, 100, 0, Math.PI * 2); g.stroke();
    g.fillStyle = 'rgba(240,240,235,0.95)'; g.fillRect(84, 70, 20, 116); g.fillRect(152, 70, 20, 116); g.fillRect(84, 118, 88, 20);
    g.strokeRect(8, 8, 240, 240);
  } else if (s.kind === 'apron') {
    c.width = 1024; c.height = 512; g.strokeStyle = 'rgba(232,190,40,0.9)'; g.lineWidth = 4;
    for (const u of [0.25, 0.71]) { g.beginPath(); g.arc(u * 1024, 260, 150, Math.PI * 0.55, Math.PI * 1.45); g.stroke(); g.beginPath(); g.moveTo(u * 1024, 0); g.lineTo(u * 1024, 512); g.stroke(); }
  } else return null;
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

let _chain: THREE.Texture | null = null;
function chainLinkTexture(): THREE.Texture {
  if (_chain) return _chain;
  const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d')!;
  g.strokeStyle = 'rgba(190,195,200,1)'; g.lineWidth = 1.4;
  for (let i = -64; i < 128; i += 8) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i + 64, 64); g.stroke(); g.beginPath(); g.moveTo(i, 64); g.lineTo(i + 64, 0); g.stroke(); }
  g.fillStyle = 'rgba(160,165,170,1)'; g.fillRect(0, 0, 64, 3); g.fillRect(0, 61, 64, 3); // top / bottom rails
  _chain = new THREE.CanvasTexture(c); _chain.wrapS = _chain.wrapT = THREE.RepeatWrapping; _chain.repeat.set(1, 1);
  return _chain;
}

/** Footprint outline in Three.js coords at height dz above the structure base (C2 view). */
export function footprintLoop(s: StructureInfo, ground: Ground, dz: number): THREE.Vector3[] {
  const z = (ground(s.cx, s.cy) || s.z0) + dz;
  if (s.kind === 'fuel_tank' || s.kind === 'water_tower') {
    const r = Math.min(s.L, s.W) / 2, pts: THREE.Vector3[] = [];
    for (let i = 0; i <= 24; i++) { const a = (i / 24) * Math.PI * 2; pts.push(enuToThree(s.cx + r * Math.cos(a), s.cy + r * Math.sin(a), z)); }
    return pts;
  }
  const c = footprintCorners(s); c.push(c[0]!); return c.map(([x, y]) => enuToThree(x, y, z));
}
