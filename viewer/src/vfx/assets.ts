import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { EntityManifestEntry } from "../types";

export interface AssetInstance {
  root: THREE.Group;
  rotors: THREE.Object3D[];
  propellers: THREE.Object3D[];
  radarDishes: THREE.Object3D[];
  turrets: THREE.Object3D[];
  primaryMaterials: THREE.MeshStandardMaterial[];
  baseColors: number[];
  emissiveGlows: THREE.MeshStandardMaterial[];
}

export interface AssetManifest {
  version: number;
  models: Record<string, string>;
}

const DEFAULT_MANIFEST: AssetManifest = { version: 1, models: {} };

const INSTALLATION_TEXTURES: Array<[string, string, boolean]> = [
  ["grass", "aerial_grass_rock_diff_1k.jpg", true],
  ["grassR", "aerial_grass_rock_rough_1k.jpg", false],
  ["rock", "aerial_rocks_02_diff_1k.jpg", true],
  ["rockR", "aerial_rocks_02_rough_1k.jpg", false],
  ["rockN", "aerial_rocks_02_nor_1k.jpg", false],
  ["snow", "snow_02_diff_1k.jpg", true],
  ["snowR", "snow_02_rough_1k.jpg", false],
  ["asphalt", "asphalt_02_diff_1k.jpg", true],
  ["asphaltR", "asphalt_02_rough_1k.jpg", false],
  ["concrete", "concrete_floor_02_diff_1k.jpg", true],
  ["concreteR", "concrete_floor_02_rough_1k.jpg", false],
  ["metalN", "corrugated_iron_02_nor_gl_1k.jpg", false],
];

const BASE_URL = import.meta.env.BASE_URL ?? "/";
const assetUrl = (path: string): string =>
  `${BASE_URL}${path.replace(/^\/+/, "")}`;

/**
 * Load the CC0 Poly Haven textures used by the M5 installation renderer.
 * Returns an empty set outside the browser (Vitest/Node) and tolerates missing files.
 */
export async function loadVisualTextures(): Promise<
  Record<string, THREE.Texture | undefined>
> {
  if (typeof window === "undefined" || typeof document === "undefined") return {};
  const loader = new THREE.TextureLoader();
  const out: Record<string, THREE.Texture | undefined> = {};
  await Promise.all(
    INSTALLATION_TEXTURES.map(async ([key, file, srgb]) => {
      try {
        const tex = await loader.loadAsync(assetUrl(`assets/textures/${file}`));
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        tex.anisotropy = 8;
        if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
        out[key] = tex;
      } catch {
        // Flat-colour fallback is already implemented in world/baseMeshes.
      }
    }),
  );
  return out;
}

/**
 * Optional manifest loader: checks `/assets/manifest.json` if running in a browser.
 * Never requests `.glb` URLs that are absent from `manifest.models`, guaranteeing zero 404 errors.
 */
export async function loadOptionalAssetManifest(): Promise<AssetManifest> {
  if (typeof window === "undefined" || typeof fetch !== "function") {
    return DEFAULT_MANIFEST;
  }
  try {
    const res = await fetch(assetUrl("assets/manifest.json"));
    if (!res.ok) return DEFAULT_MANIFEST;
    const data = (await res.json()) as Partial<AssetManifest>;
    return {
      version: data.version ?? 1,
      models: data.models ?? {},
    };
  } catch {
    return DEFAULT_MANIFEST;
  }
}

/**
 * Preload optional `.glb` templates only if explicitly declared in `manifest.models`.
 */
export async function preloadManifestGlbTemplates(
  manifest: AssetManifest,
): Promise<Map<string, THREE.Group>> {
  const templates = new Map<string, THREE.Group>();
  const entries = Object.entries(manifest.models);
  if (entries.length === 0) return templates;

  const loader = new GLTFLoader();
  await Promise.all(
    entries.map(async ([key, url]) => {
      try {
        const gltf = await loader.loadAsync(url);
        templates.set(key, gltf.scene);
      } catch {
        // Silent fallback to procedural +Z-forward PBR mesh
      }
    }),
  );
  return templates;
}

function makeMat(
  color: number,
  roughness = 0.45,
  metalness = 0.35,
  emissive = 0x000000,
  emissiveIntensity = 0,
  track?: AssetInstance,
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness,
    metalness,
    emissive,
    emissiveIntensity,
  });
  if (track) {
    track.primaryMaterials.push(mat);
    track.baseColors.push(color);
  }
  return mat;
}

function addShadowMesh(
  parent: THREE.Object3D,
  geo: THREE.BufferGeometry,
  mat: THREE.Material,
  pos?: [number, number, number],
  rot?: [number, number, number],
): THREE.Mesh {
  const mesh = new THREE.Mesh(geo, mat);
  if (pos) mesh.position.set(pos[0], pos[1], pos[2]);
  if (rot) mesh.rotation.set(rot[0], rot[1], rot[2]);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

/**
 * Build a swept-wing fixed-wing tactical UAV / loitering munition.
 * Strictly oriented with nose along +Z_local and dorsal up along +Y_local.
 */
function buildFixedWingUav(entry: EntityManifestEntry, out: AssetInstance): void {
  const isDecoy = entry.role === "DECOY";
  const bodyHex =
    entry.team === "BLUE" ? 0x2563eb : isDecoy ? 0xea580c : 0xb91c1c;
  const wingHex =
    entry.team === "BLUE" ? 0x1e3a8a : isDecoy ? 0x7c2d12 : 0x3f3f46;

  const bodyMat = makeMat(bodyHex, 0.38, 0.4, 0, 0, out);
  const wingMat = makeMat(wingHex, 0.5, 0.3, 0, 0, out);
  const darkMat = makeMat(0x18181b, 0.6, 0.5, 0, 0, out);
  const noseMat = makeMat(0xe2e8f0, 0.2, 0.7, 0, 0, out);

  // Fuselage cylinder along Z (-7 to +5) + tapered nose cone (+5 to +9.5)
  const fuseGeo = new THREE.CylinderGeometry(1.15, 1.35, 12.0, 10);
  fuseGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, fuseGeo, bodyMat, [0, 0, -1.0]);

  const noseGeo = new THREE.ConeGeometry(1.15, 4.8, 10);
  noseGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, noseGeo, noseMat, [0, 0, 7.4]);

  // Swept delta main wings (extruded or symmetric angled plates, nose +Z)
  const wingShape = new THREE.Shape();
  wingShape.moveTo(0, 3.8);
  wingShape.lineTo(10.5, -4.8);
  wingShape.lineTo(10.5, -6.8);
  wingShape.lineTo(1.1, -3.6);
  wingShape.lineTo(-1.1, -3.6);
  wingShape.lineTo(-10.5, -6.8);
  wingShape.lineTo(-10.5, -4.8);
  wingShape.closePath();

  const wingGeo = new THREE.ExtrudeGeometry(wingShape, {
    depth: 0.38,
    bevelEnabled: false,
  });
  // Shape XY -> lie in XZ plane: shape +Y becomes +Z_local
  wingGeo.rotateX(-Math.PI / 2);
  addShadowMesh(out.root, wingGeo, wingMat, [0, -0.15, 0]);

  // V-tail vertical stabilizers at aft (-Z)
  const finGeo = new THREE.BoxGeometry(0.28, 3.2, 2.8);
  addShadowMesh(out.root, finGeo, bodyMat, [1.5, 1.3, -6.0], [0, 0, -0.45]);
  addShadowMesh(out.root, finGeo, bodyMat, [-1.5, 1.3, -6.0], [0, 0, 0.45]);

  // Pusher propeller at -Z tail
  const propHub = new THREE.Group();
  propHub.position.set(0, 0, -7.2);
  const bladeGeo = new THREE.BoxGeometry(3.8, 0.35, 0.12);
  addShadowMesh(propHub, bladeGeo, darkMat);
  out.root.add(propHub);
  out.propellers.push(propHub);
}

/**
 * Build a tactical quadcopter X-frame UAV with spinning rotor discs and forward camera (+Z).
 */
function buildQuadcopterUav(entry: EntityManifestEntry, out: AssetInstance): void {
  const accentHex = entry.team === "BLUE" ? 0x38bdf8 : 0xdc2626;
  const frameMat = makeMat(0x27272a, 0.55, 0.45, 0, 0, out);
  const accentMat = makeMat(accentHex, 0.4, 0.35, 0, 0, out);
  const lensMat = makeMat(0x0f172a, 0.15, 0.85, 0x0ea5e9, 0.25, out);
  const rotorMat = new THREE.MeshStandardMaterial({
    color: 0xd4d4d8,
    roughness: 0.3,
    metalness: 0.2,
    transparent: true,
    opacity: 0.42,
    side: THREE.DoubleSide,
  });

  // Central hub
  const hubGeo = new THREE.BoxGeometry(3.4, 1.4, 4.6);
  addShadowMesh(out.root, hubGeo, frameMat, [0, 0.2, 0]);

  // Forward canopy nose (+Z) + EO/ISR ball
  const noseGeo = new THREE.ConeGeometry(1.4, 2.4, 6);
  noseGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, noseGeo, accentMat, [0, 0.3, 3.2]);

  const gimbalGeo = new THREE.SphereGeometry(0.95, 10, 8);
  addShadowMesh(out.root, gimbalGeo, lensMat, [0, -0.8, 1.6]);

  // 4 diagonal X-arms & rotors
  const armOffsets: Array<[number, number, number]> = [
    [4.4, 0.4, 4.4],
    [-4.4, 0.4, 4.4],
    [4.4, 0.4, -4.4],
    [-4.4, 0.4, -4.4],
  ];
  const armGeo = new THREE.BoxGeometry(0.55, 0.45, 12.6);
  addShadowMesh(out.root, armGeo, frameMat, [0, 0.35, 0], [0, Math.PI / 4, 0]);
  addShadowMesh(out.root, armGeo, frameMat, [0, 0.35, 0], [0, -Math.PI / 4, 0]);

  const motorGeo = new THREE.CylinderGeometry(0.6, 0.6, 0.9, 10);
  const shroudGeo = new THREE.TorusGeometry(2.3, 0.18, 6, 18);
  shroudGeo.rotateX(Math.PI / 2);
  const discGeo = new THREE.CircleGeometry(2.2, 16);
  discGeo.rotateX(-Math.PI / 2);
  const bladeGeo = new THREE.BoxGeometry(4.1, 0.08, 0.35);

  for (const [ax, ay, az] of armOffsets) {
    addShadowMesh(out.root, motorGeo, accentMat, [ax, ay + 0.3, az]);
    addShadowMesh(out.root, shroudGeo, frameMat, [ax, ay + 0.65, az]);

    const rotorSpin = new THREE.Group();
    rotorSpin.position.set(ax, ay + 0.72, az);
    const disc = new THREE.Mesh(discGeo, rotorMat);
    const blade = new THREE.Mesh(bladeGeo, frameMat);
    rotorSpin.add(disc, blade);
    out.root.add(rotorSpin);
    out.rotors.push(rotorSpin);
  }
}

/**
 * Build a sleek boost/sustain interceptor missile (+Z nose, cruciform fins, rocket nozzle).
 */
function buildInterceptor(out: AssetInstance): void {
  const hullMat = makeMat(0xe2e8f0, 0.3, 0.5, 0, 0, out);
  const stripeMat = makeMat(0x0284c7, 0.35, 0.45, 0, 0, out);
  const finMat = makeMat(0x334155, 0.45, 0.55, 0, 0, out);
  const glowMat = new THREE.MeshStandardMaterial({
    color: 0xffedd5,
    emissive: 0xf97316,
    emissiveIntensity: 2.2,
    roughness: 0.2,
    metalness: 0.1,
  });
  out.emissiveGlows.push(glowMat);

  // Main body tube along Z
  const bodyGeo = new THREE.CylinderGeometry(0.85, 0.92, 11.5, 12);
  bodyGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, bodyGeo, hullMat, [0, 0, -0.5]);

  // Blue identification band
  const bandGeo = new THREE.CylinderGeometry(0.9, 0.9, 1.6, 12);
  bandGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, bandGeo, stripeMat, [0, 0, 2.2]);

  // Ogive nose cone (+Z)
  const noseGeo = new THREE.ConeGeometry(0.85, 3.8, 12);
  noseGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, noseGeo, stripeMat, [0, 0, 7.1]);

  // 4 cruciform tail fins + 4 forward canards
  const tailFinGeo = new THREE.BoxGeometry(0.18, 3.4, 2.2);
  const canardGeo = new THREE.BoxGeometry(0.14, 2.1, 1.1);
  for (let i = 0; i < 2; i++) {
    const angle = (i * Math.PI) / 2;
    addShadowMesh(out.root, tailFinGeo, finMat, [0, 0, -4.8], [0, 0, angle]);
    addShadowMesh(out.root, canardGeo, finMat, [0, 0, 3.8], [0, 0, angle]);
  }

  // Rocket nozzle glow at -Z tail
  const nozzleGeo = new THREE.CylinderGeometry(0.65, 0.9, 1.0, 12);
  nozzleGeo.rotateX(Math.PI / 2);
  addShadowMesh(out.root, nozzleGeo, glowMat, [0, 0, -6.5]);
}

/**
 * Build static Blue base site variants with base at y_local = 0 (+Y up, +Z forward).
 */
function buildStaticSite(entry: EntityManifestEntry, out: AssetInstance): void {
  const hullMat = makeMat(0x4b5563, 0.65, 0.35, 0, 0, out);
  const oliveMat = makeMat(0x3f4e3a, 0.72, 0.25, 0, 0, out);
  const accentMat = makeMat(0x0284c7, 0.4, 0.5, 0, 0, out);
  const darkMat = makeMat(0x1f2937, 0.55, 0.6, 0, 0, out);

  const role = entry.role;
  const asset = entry.glb_asset;

  if (role === "COMMAND_BUNKER" || asset.includes("bunker")) {
    const baseGeo = new THREE.CylinderGeometry(18, 22, 9, 8);
    addShadowMesh(out.root, baseGeo, hullMat, [0, 4.5, 0]);
    const roofGeo = new THREE.BoxGeometry(22, 3.5, 22);
    addShadowMesh(out.root, roofGeo, darkMat, [0, 10.5, 0]);
    const doorGeo = new THREE.BoxGeometry(7, 5, 2.5);
    addShadowMesh(out.root, doorGeo, accentMat, [0, 2.5, 18.5]);
    const mastGeo = new THREE.CylinderGeometry(0.4, 0.6, 14, 8);
    addShadowMesh(out.root, mastGeo, darkMat, [6, 17, -4]);
    return;
  }

  if (role === "SHORAD_SITE" || asset.includes("shorad")) {
    // Tracked chassis sitting at y = 0..5
    const chassisGeo = new THREE.BoxGeometry(12, 4.5, 16);
    addShadowMesh(out.root, chassisGeo, oliveMat, [0, 2.5, 0]);
    const trackGeo = new THREE.BoxGeometry(2.2, 3.2, 16.8);
    addShadowMesh(out.root, trackGeo, darkMat, [6.2, 1.6, 0]);
    addShadowMesh(out.root, trackGeo, darkMat, [-6.2, 1.6, 0]);

    // Rotating turret
    const turret = new THREE.Group();
    turret.position.set(0, 5.2, 0);
    const domeGeo = new THREE.CylinderGeometry(4.2, 5.0, 3.6, 8);
    addShadowMesh(turret, domeGeo, oliveMat, [0, 1.8, 0]);

    // Twin 35mm AHEAD cannons pointing +Z
    const barrelGeo = new THREE.CylinderGeometry(0.35, 0.45, 11.5, 8);
    barrelGeo.rotateX(Math.PI / 2 - 0.25);
    addShadowMesh(turret, barrelGeo, darkMat, [1.4, 3.0, 5.5]);
    addShadowMesh(turret, barrelGeo, darkMat, [-1.4, 3.0, 5.5]);

    // Tracking radar cup on turret roof
    const dishGeo = new THREE.SphereGeometry(1.6, 10, 8);
    addShadowMesh(turret, dishGeo, accentMat, [0, 4.6, -1.2]);

    out.root.add(turret);
    out.turrets.push(turret);
    return;
  }

  if (role === "LAUNCHER_SITE" || asset.includes("launcher")) {
    const padGeo = new THREE.BoxGeometry(14, 2.5, 18);
    addShadowMesh(out.root, padGeo, hullMat, [0, 1.25, 0]);
    const rackGeo = new THREE.BoxGeometry(9.5, 3.5, 12);
    addShadowMesh(out.root, rackGeo, oliveMat, [0, 6.2, 0], [-0.48, 0, 0]);
    const tubeGeo = new THREE.CylinderGeometry(0.9, 0.9, 12.5, 10);
    tubeGeo.rotateX(Math.PI / 2 - 0.48);
    for (const ox of [-2.8, 0, 2.8]) {
      addShadowMesh(out.root, tubeGeo, accentMat, [ox, 8.2, 0.5]);
    }
    return;
  }

  if (role === "RADAR_SITE" || asset.includes("radar")) {
    const truckGeo = new THREE.BoxGeometry(10, 5, 18);
    addShadowMesh(out.root, truckGeo, oliveMat, [0, 3.0, 0]);
    const cabGeo = new THREE.BoxGeometry(9.2, 4.2, 5.5);
    addShadowMesh(out.root, cabGeo, hullMat, [0, 4.5, 8.0]);
    const mastGeo = new THREE.CylinderGeometry(1.2, 1.6, 8, 8);
    addShadowMesh(out.root, mastGeo, darkMat, [0, 9.0, -2.0]);

    const dishGroup = new THREE.Group();
    dishGroup.position.set(0, 13.5, -2.0);
    const arrayGeo = new THREE.BoxGeometry(11.0, 4.2, 1.4);
    addShadowMesh(dishGroup, arrayGeo, accentMat, [0, 0, 0], [-0.15, 0, 0]);
    out.root.add(dishGroup);
    out.radarDishes.push(dishGroup);
    return;
  }

  if (role === "JAMMER_SITE" || asset.includes("jammer")) {
    const truckGeo = new THREE.BoxGeometry(9.5, 4.5, 16);
    addShadowMesh(out.root, truckGeo, oliveMat, [0, 2.5, 0]);
    const mastGeo = new THREE.CylinderGeometry(0.9, 1.2, 9.5, 8);
    addShadowMesh(out.root, mastGeo, darkMat, [0, 9.0, 0]);
    const panelGeo = new THREE.BoxGeometry(7.2, 4.8, 1.2);
    addShadowMesh(out.root, panelGeo, accentMat, [0, 13.5, 0.8], [-0.2, 0, 0]);
    return;
  }

  // ESM_SITE / EOIR_SITE / fallback mast site
  const shelterGeo = new THREE.BoxGeometry(8.5, 3.8, 10.5);
  addShadowMesh(out.root, shelterGeo, hullMat, [0, 1.9, 0]);
  const mastGeo = new THREE.CylinderGeometry(0.55, 0.9, 14.0, 8);
  addShadowMesh(out.root, mastGeo, darkMat, [0, 10.5, 0]);
  if (role === "EOIR_SITE" || asset.includes("eoir")) {
    const ballGeo = new THREE.SphereGeometry(2.1, 12, 10);
    addShadowMesh(out.root, ballGeo, accentMat, [0, 17.8, 0]);
  } else {
    // ESM DF crossed dipole array
    const bar1 = new THREE.BoxGeometry(6.4, 0.5, 0.5);
    const bar2 = new THREE.BoxGeometry(0.5, 0.5, 6.4);
    addShadowMesh(out.root, bar1, accentMat, [0, 17.5, 0]);
    addShadowMesh(out.root, bar2, accentMat, [0, 17.5, 0]);
  }
}

/**
 * Create a `+Z_local` forward, `+Y_local` up PBR 3D asset instance for an entity.
 * Uses optional GLTF template if loaded from `manifest.json`, otherwise crisp procedural PBR mesh.
 */
export function createEntityAssetInstance(
  entry: EntityManifestEntry,
  glbTemplates?: Map<string, THREE.Group>,
): AssetInstance {
  const out: AssetInstance = {
    root: new THREE.Group(),
    rotors: [],
    propellers: [],
    radarDishes: [],
    turrets: [],
    primaryMaterials: [],
    baseColors: [],
    emissiveGlows: [],
  };
  out.root.name = `asset_${entry.entity_id}_${entry.name}`;

  const tpl = glbTemplates?.get(entry.glb_asset);
  if (tpl) {
    const cloned = tpl.clone(true);
    // Main-branch PX4/procedural GLBs are authored at real scale (~1 m airframes). Exaggerate
    // them to the same readable size as the v2 procedural assets.
    cloned.scale.setScalar(
      entry.platform_type === "STATIC_SITE" ? 1.3 : 10.0,
    );
    cloned.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
      }
      if (obj.name.startsWith("antenna")) out.radarDishes.push(obj);
      if (obj.name.startsWith("turret")) out.turrets.push(obj);
    });
    out.root.add(cloned);
    return out;
  }

  if (entry.platform_type === "AIR_INTERCEPTOR") {
    buildInterceptor(out);
  } else if (entry.platform_type === "AIR_QUADCOPTER") {
    buildQuadcopterUav(entry, out);
  } else if (entry.platform_type === "AIR_FIXED_WING") {
    buildFixedWingUav(entry, out);
  } else {
    buildStaticSite(entry, out);
  }

  return out;
}

export function disposeAssetInstance(inst: AssetInstance): void {
  inst.root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      const mat = obj.material;
      if (Array.isArray(mat)) {
        for (const m of mat) m.dispose();
      } else {
        mat.dispose();
      }
    }
  });
}
