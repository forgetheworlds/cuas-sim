/**
 * Cinematic mode: CC0 Poly Haven PBR terrain (slope/height splat of grass-rock, rock and snow, rock normal map),
 * custom analytic sky + height-fog aerial perspective (vfx/atmosphere.ts), Poly Haven HDRI image-based lighting,
 * .glb models (PX4 meshes for Red UAVs, procedural stand-ins for Blue) oriented via R_3js = B R_ENU B^T R_gltf_align,
 * three.quarks VFX (vfx/effects.ts) and a deterministic chase / overwatch camera director.
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import type { Replay } from '../loaders/replay';
import { enuToThree } from '../loaders/coords';
import { buildTerrainGeometry, heightGrid } from '../world/terrain';
import { StructureTimeline, latestBaseEvent, parseInstallation, servicesAt } from '../world/base';
import { BaseModel, type Ground } from '../world/baseMeshes';
import { Sampler, QUAD_FIX } from '../world/sampler';
import { Effects } from '../vfx/effects';
import { ATMO, AERIAL_GLSL, ATMO_DECL, atmoUniforms, makeSky } from '../vfx/atmosphere';
import type { View } from './view';
import { damp } from './view';

export const AIR_SCALE = 6; // visual exaggeration so 0.7–1.6 m airframes are readable in an 8 km battlespace
export const SITE_SCALE = 2.5;

export interface Assets { models: Map<string, THREE.Group>; tex: Record<string, THREE.Texture>; env: THREE.Texture | null }

export async function loadAssets(renderer: THREE.WebGLRenderer): Promise<Assets> {
  const base = `${import.meta.env.BASE_URL}assets`;
  const gl = new GLTFLoader();
  const keys = ['uav_fixed_wing', 'uav_quad', 'interceptor', 'radar', 'launcher', 'shorad', 'bunker', 'jammer', 'esm', 'eo_ir'];
  const models = new Map<string, THREE.Group>();
  await Promise.all(keys.map(async (k) => { const g = await gl.loadAsync(`${base}/models/${k}.glb`); models.set(k, g.scene); }));
  const tl = new THREE.TextureLoader();
  const tex: Record<string, THREE.Texture> = {};
  const names: [string, string, boolean][] = [
    ['grass', 'aerial_grass_rock_diff_1k.jpg', true], ['grassR', 'aerial_grass_rock_rough_1k.jpg', false],
    ['rock', 'aerial_rocks_02_diff_1k.jpg', true], ['rockR', 'aerial_rocks_02_rough_1k.jpg', false], ['rockN', 'aerial_rocks_02_nor_1k.jpg', false],
    ['snow', 'snow_02_diff_1k.jpg', true], ['snowR', 'snow_02_rough_1k.jpg', false],
    // M5 installation (CC0 Poly Haven): pavements, concrete structures, corrugated metal cladding
    ['asphalt', 'asphalt_02_diff_1k.jpg', true], ['asphaltR', 'asphalt_02_rough_1k.jpg', false],
    ['concrete', 'concrete_floor_02_diff_1k.jpg', true], ['concreteR', 'concrete_floor_02_rough_1k.jpg', false],
    ['metalN', 'corrugated_iron_02_nor_gl_1k.jpg', false],
  ];
  await Promise.all(names.map(async ([k, f, srgb]) => {
    const t = await tl.loadAsync(`${base}/textures/${f}`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    tex[k] = t;
  }));
  let env: THREE.Texture | null = null;
  try {
    const hdr = await new HDRLoader().loadAsync(`${base}/textures/sky_1k.hdr`);
    hdr.mapping = THREE.EquirectangularReflectionMapping;
    const pm = new THREE.PMREMGenerator(renderer);
    env = pm.fromEquirectangular(hdr).texture;
    hdr.dispose(); pm.dispose();
  } catch (e) { console.warn('HDRI unavailable, using analytic lighting only', e); }
  return { models, tex, env };
}

function labelSprite(text: string, color: string): THREE.Sprite {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64;
  const g = c.getContext('2d')!;
  g.font = 'bold 34px DejaVu Sans, Arial'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.lineWidth = 7; g.strokeStyle = 'rgba(0,0,0,0.8)'; g.strokeText(text, 128, 32);
  g.fillStyle = color; g.fillText(text, 128, 32);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, sizeAttenuation: false, depthTest: false, transparent: true }));
  s.scale.set(0.072, 0.018, 1); s.center.set(0.5, -0.6); s.renderOrder = 20;
  return s;
}

/** Crowded raids (> CROWD air entities): names would bury the frame, so Red air gets a small shared diamond marker. */
export const CROWD = 40;
let markerTex: THREE.Texture | null = null;
function markerSprite(color: string): THREE.Sprite {
  if (!markerTex) {
    const c = document.createElement('canvas'); c.width = c.height = 32; const g = c.getContext('2d')!;
    g.beginPath(); g.moveTo(16, 3); g.lineTo(29, 16); g.lineTo(16, 29); g.lineTo(3, 16); g.closePath();
    g.lineWidth = 4; g.strokeStyle = 'rgba(0,0,0,0.85)'; g.stroke(); g.fillStyle = '#ffffff'; g.fill();
    markerTex = new THREE.CanvasTexture(c); markerTex.colorSpace = THREE.SRGBColorSpace;
  }
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: markerTex, color, sizeAttenuation: false, depthTest: false, transparent: true, opacity: 0.9 }));
  s.scale.set(0.0085, 0.0085, 1); s.center.set(0.5, -0.5); s.renderOrder = 20;
  return s;
}

interface EntObj { root: THREE.Group; label?: THREE.Sprite; spin: THREE.Object3D[]; turret: THREE.Object3D[] }

export class CinematicMode implements View {
  kind = 'cine' as const;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(50, 16 / 9, 2, 90000);
  toneMapping = THREE.ACESFilmicToneMapping as THREE.ToneMapping;
  s: Sampler;
  fx: Effects;
  private objs: EntObj[] = [];
  private camMode: 'auto' | 'overwatch' | 'base' = 'auto';
  private focus = -1;
  private focusHoldUntil = -1;
  private holdPoint = new THREE.Vector3();
  private camPos = new THREE.Vector3();
  private camLook = new THREE.Vector3();
  private initialized = false;
  private shotLabel = '';
  private sun!: THREE.DirectionalLight;
  base: BaseModel | null = null;
  private baseTl: StructureTimeline | null = null;
  private baseCam = new URLSearchParams(typeof location !== 'undefined' ? location.search : '').get('cam');
  // ?cam=raid&wide=<t>: wide establishing shot of the whole raid against the base until sim time <t>, then the base director
  private raidWideUntil = Number(new URLSearchParams(typeof location !== 'undefined' ? location.search : '').get('wide') ?? NaN);
  private baseFocus = new URLSearchParams(typeof location !== 'undefined' ? location.search : '').get('focus');

  constructor(public replay: Replay, private assets: Assets) {
    this.s = new Sampler(replay);
    this.hasQuad = replay.entities.some((e) => e.platform_type === 'QUAD');
    const sc = this.scene;
    sc.add(makeSky());
    sc.fog = new THREE.FogExp2(ATMO.haze.getHex(), ATMO.density * 0.8);
    if (assets.env && new URLSearchParams(location.search).get('env') !== '0') { sc.environment = assets.env; sc.environmentIntensity = 0.3; }
    sc.add(new THREE.HemisphereLight(0xbcd2ee, 0x4a4032, 0.35));
    const sun = new THREE.DirectionalLight(ATMO.sunColor, 2.4);
    const c = this.center();
    sun.position.copy(c).addScaledVector(ATMO.sunDir, 9000);
    sun.target.position.copy(c);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const cam = sun.shadow.camera as THREE.OrthographicCamera;
    cam.left = -1200; cam.right = 1200; cam.top = 1200; cam.bottom = -1200; cam.near = 500; cam.far = 20000;
    this.sun = sun;
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 2;
    sc.add(sun, sun.target);
    this.buildTerrain();
    this.buildBase();
    this.buildEntities();
    this.fx = new Effects(sc, this.s);
    if (this.baseCam === 'base' || this.baseCam === 'overwatch' || this.baseCam === 'raid') this.camMode = this.baseCam === 'overwatch' ? 'overwatch' : 'base';
  }

  /** Bilinear sampler over the same Catmull-Rom upsampled grid the terrain mesh is built from (draping). */
  groundFn(up = 3): Ground {
    const r = this.replay, G = heightGrid(r, up), T = r.terrain;
    return (x: number, y: number) => {
      const fx = Math.min(Math.max((x - T.x0) / G.res, 0), G.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / G.res, 0), G.ny - 1.000001);
      const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = G.ny, h = G.h;
      return (1 - ax) * ((1 - ay) * h[ix * ny + iy] + ay * h[ix * ny + iy + 1]) + ax * ((1 - ay) * h[(ix + 1) * ny + iy] + ay * h[(ix + 1) * ny + iy + 1]);
    };
  }

  private buildBase() {
    const I = parseInstallation(this.replay.sidecar);
    if (!I) return;
    this.base = new BaseModel(I, this.groundFn(3), this.assets.tex);
    this.scene.add(this.base.root);
    this.baseTl = new StructureTimeline(I.structures.length, this.replay.events);
  }

  center(): THREE.Vector3 {
    const T = this.replay.terrain;
    return enuToThree(T.x0 + ((T.nx - 1) * T.res_m) / 2, T.y0 + ((T.ny - 1) * T.res_m) / 2, (T.zmin + T.zmax) / 2);
  }

  private buildTerrain() {
    const r = this.replay, tx = this.assets.tex;
    const g = buildTerrainGeometry(r, 3, 160); // Catmull-Rom 3x upsample: exact at the 80 m sim nodes
    bakeSunShadow(r, g, ATMO.sunDir); // terrain self-shadow (static sun) baked per vertex; shadow maps only for models
    const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9, metalness: 0, normalMap: tx.rockN, normalScale: new THREE.Vector2(0.9, 0.9) });
    mat.fog = false; // aerial perspective handled in-shader (height fog)
    const U = { tGrass: { value: tx.grass }, tRock: { value: tx.rock }, tSnow: { value: tx.snow }, tGrassR: { value: tx.grassR }, tRockR: { value: tx.rockR }, tSnowR: { value: tx.snowR },
      uZmin: { value: r.terrain.zmin }, uZmax: { value: r.terrain.zmax }, ...atmoUniforms() };
    mat.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, U);
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vWPos; varying vec3 vWNrm; attribute float sunVis; varying float vSunVis;')
        .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz; vWNrm = normalize(mat3(modelMatrix) * objectNormal); vSunVis = sunVis;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
          varying vec3 vWPos; varying vec3 vWNrm; varying float vSunVis; uniform sampler2D tGrass, tRock, tSnow, tGrassR, tRockR, tSnowR; uniform float uZmin, uZmax; ${ATMO_DECL}
          float tHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
          float tNoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
            return mix(mix(tHash(i), tHash(i + vec2(1, 0)), f.x), mix(tHash(i + vec2(0, 1)), tHash(i + vec2(1, 1)), f.x), f.y); }`)
        .replace('#include <map_fragment>', `
          vec2 uvA = vWPos.xz / 140.0, uvB = vWPos.xz / 900.0;
          vec3 cG = mix(texture2D(tGrass, uvA).rgb, texture2D(tGrass, uvB).rgb, 0.45);
          vec3 cR = mix(texture2D(tRock, uvA * 0.8).rgb, texture2D(tRock, uvB).rgb, 0.4);
          vec3 cS = texture2D(tSnow, uvA).rgb;
          float slope = 1.0 - clamp(vWNrm.y, 0.0, 1.0);
          float hN = (vWPos.y - uZmin) / (uZmax - uZmin);
          float n = tNoise(vWPos.xz / 220.0) * 0.6 + tNoise(vWPos.xz / 60.0) * 0.4;
          float wRock = smoothstep(0.10, 0.28, slope + (n - 0.5) * 0.12);
          float wSnow = smoothstep(0.80, 0.90, hN + (n - 0.5) * 0.10) * (1.0 - smoothstep(0.30, 0.50, slope));
          vec3 terr = mix(mix(cG * 0.8, cR * 0.85, wRock), cS, wSnow) * (0.8 + 0.35 * n);
          diffuseColor.rgb *= terr * mix(0.42, 1.0, vSunVis);`)
        .replace('#include <roughnessmap_fragment>', `
          float roughnessFactor = mix(mix(0.92, 0.82, wRock), 0.55, wSnow);`)
        .replace('#include <opaque_fragment>', `#include <opaque_fragment>\n${AERIAL_GLSL}`);
    };
    const m = new THREE.Mesh(g, mat);
    m.receiveShadow = true; m.castShadow = false;
    this.scene.add(m);
    // skirt / ground plane beyond the DEM so the horizon is not a cliff edge
    const T = r.terrain, W = (T.nx - 1) * T.res_m, H = (T.ny - 1) * T.res_m;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(90000, 90000), new THREE.MeshStandardMaterial({ color: 0x55603f, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2; ground.position.copy(enuToThree(T.x0 + W / 2, T.y0 + H / 2, T.zmin - 25));
    this.scene.add(ground);
  }

  private buildEntities() {
    const r = this.replay;
    const crowded = r.entities.filter((e) => e.platform_type !== 'STATIC').length > CROWD;
    for (const ent of r.entities) {
      const src = this.assets.models.get(ent.asset);
      const root = new THREE.Group();
      const model = src ? src.clone(true) : new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), new THREE.MeshStandardMaterial({ color: 'magenta' }));
      model.scale.setScalar(ent.platform_type === 'STATIC' ? (this.base ? 1.3 : SITE_SCALE) : AIR_SCALE);
      model.traverse((o) => { if ((o as THREE.Mesh).isMesh) { o.castShadow = true; o.receiveShadow = true; } });
      root.add(model);
      const spin: THREE.Object3D[] = [], turret: THREE.Object3D[] = [];
      model.traverse((o) => { if (o.name.startsWith('antenna')) spin.push(o); if (o.name.startsWith('turret')) turret.push(o); });
      this.scene.add(root);
      let label: THREE.Sprite | undefined;
      if (ent.platform_type !== 'STATIC') {
        label = crowded && ent.team === 'RED' ? markerSprite('#ff5a4a')
          : labelSprite(ent.platform_type === 'INTERCEPTOR' ? ent.name.toUpperCase() : ent.name, ent.team === 'RED' ? '#ff8a80' : '#90caf9');
        this.scene.add(label);
      }
      this.objs.push({ root, label, spin, turret });
    }
  }

  toggleCam() { this.camMode = this.camMode === 'auto' ? 'overwatch' : this.camMode === 'overwatch' && this.base ? 'base' : 'auto'; }

  private chaseScale = Number(new URLSearchParams(typeof location !== 'undefined' ? location.search : '').get('chase') ?? 1);
  private forced = new URLSearchParams(typeof location !== 'undefined' ? location.search : '').get('focus');
  private chooseFocus(t: number): number {
    if (this.forced) { const e = this.replay.entities.findIndex((x) => x.name === this.forced); if (e >= 0 && this.s.alive(e, t)) return e; }
    // Most threatening alive Red air entity: minimum horizontal distance to any Blue site.
    const s = this.s, r = this.replay;
    const sites = r.entities.map((e, i) => [e, i] as const).filter(([e]) => e.platform_type === 'STATIC').map(([, i]) => s.enu(i, t));
    let best = -1, bd = Infinity;
    r.entities.forEach((ent, e) => {
      if (ent.team !== 'RED' || !s.alive(e, t)) return;
      const p = s.enu(e, t);
      const d = Math.min(...sites.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1])));
      if (d < bd - 150 || (e === this.focus && d < bd + 150)) { bd = d; best = e; }
    });
    return best;
  }

  private director(t: number, dt: number, jumped: boolean) {
    const s = this.s;
    const lam = jumped || !this.initialized ? 1e6 : 1.6;
    const step = dt > 0 ? dt : jumped ? 1 : 0;
    if (this.focus >= 0 && !s.alive(this.focus, t) && t < this.focusHoldUntil + 1e-9 === false && this.focusHoldUntil < 0) {
      // focus just died: hold an overwatch on the kill point for 5 s
      this.holdPoint.copy(s.pos(this.focus, Math.max(this.replay.frames.t0, t - 0.05)));
      this.focusHoldUntil = t + 5;
    }
    const tgtPos = new THREE.Vector3(), tgtLook = new THREE.Vector3();
    if (this.camMode === 'base' && this.base && this.baseCam === 'raid' && t < this.raidWideUntil) {
      // Raid establishing shot: from high behind the base, looking out along the threat axis at every live Red air entity
      const [bx, by] = this.base.centroid(), B = enuToThree(bx, by, this.groundAt(bx, by));
      const R = new THREE.Vector3(); let n = 0, spread = 0;
      const pts: THREE.Vector3[] = [];
      this.replay.entities.forEach((ent, e) => { if (ent.team === 'RED' && ent.platform_type !== 'STATIC' && s.alive(e, t)) { const p = s.pos(e, t); pts.push(p); R.add(p); n++; } });
      if (n) R.multiplyScalar(1 / n); else R.copy(B).add(new THREE.Vector3(-2000, 300, 0));
      for (const p of pts) spread = Math.max(spread, Math.hypot(p.x - B.x, p.z - B.z));
      const dir = new THREE.Vector3(R.x - B.x, 0, R.z - B.z); if (dir.lengthSq() < 1) dir.set(-1, 0, 0); dir.normalize();
      dir.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.35 + 0.15 * Math.sin(t * 0.03));
      const D = Math.min(3200, Math.max(1400, spread * 0.55));
      tgtPos.copy(B).addScaledVector(dir, -D).add(new THREE.Vector3(0, D * 0.6, 0));
      tgtLook.copy(B).lerp(R, 0.45); tgtLook.y = Math.max(tgtLook.y - 80, B.y);
      this.shotLabel = `raid overview · ${n} Red air alive`;
    } else if (this.camMode === 'base' && this.base) {
      // Base director: slow orbit of the installation; cuts in to the latest structure event (hit / fire / secondary)
      // and dwells there, otherwise frames the most threatening Red air entity against the base.
      // ?focus=<structure name> pins the base director to one structure (stills / review)
      const pin = this.baseFocus ? this.base.structures.findIndex((x) => x.info.name === this.baseFocus) : -1;
      const ev = pin >= 0 ? { structure_id: pin } as any : latestBaseEvent(this.replay.events, t, 14);
      const c = new THREE.Vector3();
      let R = 900, h = 380, label = 'base overwatch';
      if (ev) {
        const st = this.base.structures[ev.structure_id];
        this.base.top(st, c); c.y -= st.info.H * 0.5; R = Math.min(600, 150 + Math.max(st.info.L, st.info.W) * 1.4); h = 60 + st.info.H * 1.5; label = `base: ${st.info.name.replace(/_/g, ' ')}`;
      } else {
        const f = this.chooseFocus(t), [bx, by] = this.base.centroid();
        enuToThree(bx, by, this.groundAt(bx, by) + 20, c);
        if (f >= 0) { const p = s.pos(f, t); c.lerp(p, 0.35); label = `base overwatch · ${this.replay.entities[f].name} inbound`; }
      }
      if (this.baseCam === 'raid') { R = Math.max(R, 480); h = Math.max(h, 210); } // raid: keep inbound Red in frame around the hit
      const a = t * 0.045 + 3.6;
      tgtPos.set(c.x + Math.cos(a) * R, c.y + h, c.z + Math.sin(a) * R);
      tgtLook.copy(c);
      this.shotLabel = label;
    } else if (this.camMode === 'overwatch' || (this.focusHoldUntil > 0 && t < this.focusHoldUntil)) {
      const c = this.camMode === 'overwatch' ? this.overwatchCenter(t) : this.holdPoint;
      const a = t * 0.05 + 2.2;
      const R = this.camMode === 'overwatch' ? 900 : 380;
      tgtPos.set(c.x + Math.cos(a) * R, c.y + R * 0.42, c.z + Math.sin(a) * R);
      tgtLook.copy(c);
      this.shotLabel = this.camMode === 'overwatch' ? 'overwatch' : 'kill-point overwatch';
    } else {
      this.focusHoldUntil = -1;
      const f = this.chooseFocus(t);
      if (f < 0) { // nobody left: overwatch the defended asset
        const c = this.overwatchCenter(t); const a = t * 0.05 + 2.2;
        tgtPos.set(c.x + Math.cos(a) * 1100, c.y + 450, c.z + Math.sin(a) * 1100); tgtLook.copy(c);
        this.shotLabel = 'overwatch';
      } else {
        this.focus = f;
        const p = s.pos(f, t), v = s.vel(f, t);
        const hv = new THREE.Vector3(v.x, 0, v.z); if (hv.lengthSq() < 1) hv.set(1, 0, 0); hv.normalize();
        const side = new THREE.Vector3(-hv.z, 0, hv.x);
        const k = this.chaseScale * (this.replay.entities[f].platform_type === 'QUAD' ? 0.4 : 1);
        tgtPos.copy(p).addScaledVector(hv, -95 * k).addScaledVector(side, 38 * k).add(new THREE.Vector3(0, 30 * k, 0));
        tgtLook.copy(p).addScaledVector(hv, 60 * k).add(new THREE.Vector3(0, -6 * k, 0));
        this.shotLabel = `chase: ${this.replay.entities[f].name}`;
      }
    }
    // keep the camera above the terrain
    const enu = [tgtPos.x, -tgtPos.z];
    const gz = this.groundAt(enu[0], enu[1]);
    if (tgtPos.y < gz + 25) tgtPos.y = gz + 25;
    if (!this.initialized || jumped) { this.camPos.copy(tgtPos); this.camLook.copy(tgtLook); this.initialized = true; }
    damp(this.camPos, tgtPos, lam, step);
    damp(this.camLook, tgtLook, lam * 1.5, step);
    const gc = this.groundAt(this.camPos.x, -this.camPos.z);
    if (this.camPos.y < gc + 20) this.camPos.y = gc + 20; // never below the terrain while easing between shots
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camLook);
    this.sun.target.position.copy(this.camLook);
    this.sun.position.copy(this.camLook).addScaledVector(ATMO.sunDir, 6000);
  }

  private overwatchCenter(t: number): THREE.Vector3 {
    const r = this.replay, dal = r.entities.findIndex((e) => e.role === 'DEFENDED_ASSET');
    const c = this.s.pos(Math.max(0, dal), t);
    return c;
  }
  private groundAt(x: number, y: number) {
    const T = this.replay.terrain, h = this.replay.heightmap;
    const fx = Math.min(Math.max((x - T.x0) / T.res_m, 0), T.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / T.res_m, 0), T.ny - 1.000001);
    const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = T.ny;
    return (1 - ax) * ((1 - ay) * h[ix * ny + iy] + ay * h[ix * ny + iy + 1]) + ax * ((1 - ay) * h[(ix + 1) * ny + iy] + ay * h[(ix + 1) * ny + iy + 1]);
  }

  update(t: number, dt: number, jumped: boolean) {
    const s = this.s, r = this.replay;
    r.entities.forEach((ent, e) => {
      const o = this.objs[e];
      const visible = ent.platform_type === 'STATIC' ? true : s.visible(e, t);
      o.root.visible = visible;
      if (o.label) o.label.visible = visible;
      if (!visible) return;
      s.pos(e, t, o.root.position);
      if (ent.platform_type !== 'STATIC') s.quat(e, t, o.root.quaternion);
      else o.root.quaternion.identity();
      if (o.label) o.label.position.copy(o.root.position);
      const alive = s.alive(e, t);
      for (const a of o.spin) if (alive) a.rotation.y = t * ((2 * Math.PI) / 2.5);
      if (o.turret.length && alive) {
        const tgt = s.nearestRed(t, s.enu(e, t), 3500);
        if (tgt >= 0) {
          const local = o.root.worldToLocal(s.pos(tgt, t));
          const yaw = Math.atan2(local.x, local.z) - Math.PI / 2;
          for (const tu of o.turret) tu.rotation.y = yaw;
        }
      }
    });
    if (this.base && this.baseTl) {
      const { burning, smoldering } = this.base.update(this.baseTl, t);
      const live = new Set<string>();
      for (const st of burning) { const k = `b${st.info.id}`; live.add(k); this.fx.structureFx(k, this.base.top(st), Math.max(st.info.L, st.info.W), 'fire', t); }
      for (const st of smoldering) { const k = `b${st.info.id}`; live.add(k); this.fx.structureFx(k, this.base.top(st), Math.max(st.info.L, st.info.W), 'smolder', t); }
      this.fx.structureFxRetain(live);
      this.services = servicesAt(this.replay.events, t);
    }
    this.director(t, dt, jumped);
    this.fx.update(t, dt, jumped);
  }

  setAspect(a: number) { this.camera.aspect = a; this.camera.updateProjectionMatrix(); }
  private services: { power: string; c2: string; comms: string } | null = null;
  overlayLabel() {
    const sv = this.services ? ` · base PWR ${this.services.power} · C2 ${this.services.c2} · COMMS ${this.services.comms}` : '';
    if (this.base) return `${this.shotLabel || 'chase'}${sv} · structures to scale (sim footprints); aircraft, vehicles, poles decorative · Red air ×${AIR_SCALE}`;
    return `${this.shotLabel || 'chase'} · models ×${AIR_SCALE} (air) ×${SITE_SCALE} (sites) for visibility · analytic sky + height-fog haze${this.hasQuad && QUAD_FIX ? ' · quad tilt display-corrected (README)' : ''}`; }
  private hasQuad = false;
}

/** March from every vertex toward the (fixed) sun over the exact heightmap; sunVis = 0 in terrain shadow. */
function bakeSunShadow(r: Replay, g: THREE.BufferGeometry, sun: THREE.Vector3) {
  const pos = g.getAttribute('position') as THREE.BufferAttribute, n = pos.count, vis = new Float32Array(n);
  const T = r.terrain, h = r.heightmap;
  const se = sun.x, sn = -sun.z, su = sun.y, horiz = Math.hypot(se, sn), tanEl = su / horiz, dx = se / horiz, dy = sn / horiz;
  const H = (x: number, y: number) => {
    const fx = Math.min(Math.max((x - T.x0) / T.res_m, 0), T.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / T.res_m, 0), T.ny - 1.000001);
    const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = T.ny;
    return (1 - ax) * ((1 - ay) * h[ix * ny + iy] + ay * h[ix * ny + iy + 1]) + ax * ((1 - ay) * h[(ix + 1) * ny + iy] + ay * h[(ix + 1) * ny + iy + 1]);
  };
  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = -pos.getZ(i), z = pos.getY(i) + 2;
    let v = 1;
    for (let d = 40; d < 6000; d += 40) {
      const ray = z + d * tanEl, ground = H(x + dx * d, y + dy * d);
      if (ground > ray) { v = 0; break; }
      v = Math.min(v, 0.5 + (ray - ground) / 60); // soft penumbra
    }
    vis[i] = Math.max(0, Math.min(1, v));
  }
  g.setAttribute('sunVis', new THREE.BufferAttribute(vis, 1));
}
