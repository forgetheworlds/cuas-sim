/**
 * Engineering / C2 mode: exact displaced heightmap with hypsometric tint + 50 m contours + hill shadows, translucent red
 * viewshed "coverage floor" volume of the selected sensor, milsymbol MIL-STD-2525C billboards, trails + altitude stalks,
 * Blue EKF track uncertainty circles (2-sigma from trace(P_pos)), ESM bearing rays, comms links (dashed red when jammed),
 * jammer beam wedge, RWR rings, interceptor guidance lines and event markers.
 */
import * as THREE from 'three';
import ms from 'milsymbol';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Replay } from '../loaders/replay';
import { enuToThree } from '../loaders/coords';
import { buildTerrainGeometry, heightGrid } from '../world/terrain';
import { PAVEMENT_KINDS, StructureTimeline, parseInstallation, servicesAt, type Installation } from '../world/base';
import { footprintLoop, type Ground } from '../world/baseMeshes';
import { Sampler, shoradBurstPoint } from '../world/sampler';
import type { View } from './view';
import { damp } from './view';

const TEAM_COL = { RED: new THREE.Color('#ff4d4d'), BLUE: new THREE.Color('#4da6ff') };
const HYPSO: [number, string][] = [[0, '#2f4f2f'], [0.25, '#4f6b3a'], [0.5, '#8a8152'], [0.75, '#9c8a73'], [1, '#e8e6e1']];

function hypso(f: number, out: THREE.Color) {
  for (let i = 1; i < HYPSO.length; i++) if (f <= HYPSO[i][0]) {
    const [a, ca] = HYPSO[i - 1], [b, cb] = HYPSO[i];
    return out.set(ca).lerp(new THREE.Color(cb), (f - a) / (b - a));
  }
  return out.set(HYPSO[HYPSO.length - 1][1]);
}

// cache: crowded raids reuse one texture per (SIDC, label, dead) instead of two canvases per entity
const symCache = new Map<string, { tex: THREE.CanvasTexture; aspect: number; anchorY: number }>();
function symbolTexture(sidc: string, label: string, dead: boolean): { tex: THREE.CanvasTexture; aspect: number; anchorY: number } {
  const key = `${sidc}|${label}|${dead ? 1 : 0}`;
  let v = symCache.get(key); if (!v) { v = symbolTextureUncached(sidc, label, dead); if (!label) symCache.set(key, v); }
  return v;
}
function symbolTextureUncached(sidc: string, label: string, dead: boolean): { tex: THREE.CanvasTexture; aspect: number; anchorY: number } {
  const sym = new ms.Symbol(sidc, { size: 44, uniqueDesignation: label, outlineWidth: 4, outlineColor: 'rgba(0,0,0,0.85)', infoColor: '#ffffff', infoSize: 46 });
  const src = sym.asCanvas(2);
  const c = document.createElement('canvas');
  c.width = src.width; c.height = src.height;
  const g = c.getContext('2d')!;
  if (dead) g.filter = 'grayscale(1) brightness(0.7)';
  g.drawImage(src, 0, 0);
  g.filter = 'none';
  const a = sym.getAnchor();
  if (dead) {
    g.strokeStyle = '#ff1744'; g.lineWidth = 8;
    const cx = a.x * 2, cy = a.y * 2, r = 30;
    g.beginPath(); g.moveTo(cx - r, cy - r); g.lineTo(cx + r, cy + r); g.moveTo(cx + r, cy - r); g.lineTo(cx - r, cy + r); g.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return { tex, aspect: c.width / c.height, anchorY: (a.y * 2) / c.height };
}

interface EntViz { sprite: THREE.Sprite; live: THREE.SpriteMaterial; dead: THREE.SpriteMaterial; stalk: THREE.Line; trail: THREE.Line; rwr: THREE.Mesh; air: boolean }

export class EngineeringMode implements View {
  kind = 'eng' as const;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(42, 16 / 9, 20, 60000);
  toneMapping = THREE.NoToneMapping as THREE.ToneMapping;
  s: Sampler;
  private ents: EntViz[] = [];
  private terrain!: THREE.Mesh;
  private coverage: THREE.Mesh[] = [];
  sensorIdx = 0;
  private trackPool: { ring: THREE.LineLoop; dot: THREE.Mesh }[] = [];
  private linksSolid: THREE.LineSegments;
  private linksJam: THREE.LineSegments;
  private guide: THREE.LineSegments;
  private esmRays: THREE.LineSegments;
  private fx: THREE.Group = new THREE.Group();
  private controls?: OrbitControls;
  private camTarget = new THREE.Vector3();
  private camPos = new THREE.Vector3();
  private seekerLock = new Map<number, number>();
  private symScale = 0.06;
  private trailS = 25;
  framed = false;

  constructor(public replay: Replay) {
    this.s = new Sampler(replay);
    this.scene.background = new THREE.Color('#0d1117');
    this.buildTerrain();
    this.buildCoverage();
    this.buildBase();
    this.buildEntities();
    this.buildJammerWedges();
    const mk = (color: string, dashed = false, opacity = 0.9) => {
      const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 60, gapSize: 40, transparent: true, opacity, depthTest: false })
        : new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthTest: false });
      const l = new THREE.LineSegments(new THREE.BufferGeometry(), m);
      l.renderOrder = 5; l.frustumCulled = false; this.scene.add(l); return l;
    };
    this.linksSolid = mk('#a5d6a7', false, 0.7);
    this.linksJam = mk('#ff1744', true, 0.95);
    this.guide = mk('#4fc3ff', true, 0.9);
    this.esmRays = mk('#80cbc4', false, 0.8);
    this.scene.add(this.fx);
    for (const ev of replay.events) if (ev.type === 'SEEKER_HANDOFF') this.seekerLock.set(ev.entity_id, ev.lock_id);
    // Lights: low sun from the south-west so ridges cast long "dark mountain shadows"
    this.scene.add(new THREE.AmbientLight('#ffffff', 0.55));
    const sun = new THREE.DirectionalLight('#ffffff', 1.6);
    const c = this.center();
    sun.position.set(c.x - 4000, 2600, c.z + 3500);
    sun.target.position.copy(c);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const sc = sun.shadow.camera as THREE.OrthographicCamera;
    sc.left = -6000; sc.right = 6000; sc.top = 6000; sc.bottom = -6000; sc.near = 100; sc.far = 15000;
    sun.shadow.bias = -0.0008;
    this.scene.add(sun, sun.target);
    this.camTarget.copy(c);
    this.camPos.set(c.x - 1500, c.y + 5200, c.z + 6200);
  }

  center(): THREE.Vector3 {
    const T = this.replay.terrain;
    return enuToThree(T.x0 + ((T.nx - 1) * T.res_m) / 2, T.y0 + ((T.ny - 1) * T.res_m) / 2, (T.zmin + T.zmax) / 2);
  }

  private buildTerrain() {
    const r = this.replay, g = buildTerrainGeometry(r, 2, 400);
    const elev = g.getAttribute('elev') as THREE.BufferAttribute, pos = g.getAttribute('position') as THREE.BufferAttribute;
    const col = new Float32Array(elev.count * 3), c = new THREE.Color();
    const radar = r.viewsheds.find((v) => v.role === 'RADAR_SITE');
    for (let i = 0; i < elev.count; i++) {
      hypso((elev.getX(i) - r.terrain.zmin) / (r.terrain.zmax - r.terrain.zmin), c);
      if (radar) {
        // ground masked from the primary radar is darkened (radar shadow)
        const x = pos.getX(i), y = -pos.getZ(i), mv = gridAtLocal(r, radar.grid, x, y);
        if (mv - elev.getX(i) > 30) c.multiplyScalar(0.62);
      }
      col.set([c.r, c.g, c.b], i * 3);
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const mat = new THREE.MeshLambertMaterial({ vertexColors: true });
    mat.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying float vElev;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvElev = position.y;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vElev;')
        .replace('#include <dithering_fragment>', `#include <dithering_fragment>
          float cI = 50.0; float f = abs(fract(vElev / cI - 0.5) - 0.5) / fwidth(vElev / cI);
          float major = abs(fract(vElev / 250.0 - 0.5) - 0.5) / fwidth(vElev / 250.0);
          gl_FragColor.rgb = mix(gl_FragColor.rgb * 0.55, gl_FragColor.rgb, clamp(f, 0.0, 1.0) * 0.6 + 0.4);
          gl_FragColor.rgb = mix(vec3(0.05), gl_FragColor.rgb, clamp(major, 0.0, 1.0) * 0.5 + 0.5);`);
    };
    this.terrain = new THREE.Mesh(g, mat);
    this.terrain.receiveShadow = true; this.terrain.castShadow = true;
    this.scene.add(this.terrain);
    // map frame + 1 km grid ticks
    const T = r.terrain, W = (T.nx - 1) * T.res_m, H = (T.ny - 1) * T.res_m, zb = T.zmin - 5;
    const frame = [[0, 0], [W, 0], [W, H], [0, H], [0, 0]].map(([x, y]) => enuToThree(T.x0 + x, T.y0 + y, zb));
    this.scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(frame), new THREE.LineBasicMaterial({ color: '#607d8b' })));
  }

  private buildCoverage() {
    // Translucent red coverage-floor surface: a target above this surface is inside the sensor's static viewshed.
    const r = this.replay, T = r.terrain;
    for (const vs of r.viewsheds) {
      const g = buildTerrainGeometry(r, 1, 400);
      const pos = g.getAttribute('position') as THREE.BufferAttribute;
      const col = new Float32Array(pos.count * 4);
      for (let i = 0; i < pos.count; i++) {
        const ground = r.heightmap[i], mv = vs.grid[i], agl = mv - ground;
        const capped = agl > 900;
        pos.setY(i, capped ? ground + 900 : Math.max(mv, ground) + 6);
        const a = capped ? 0.0 : agl < 15 ? 0.05 : 0.24 * (1 - agl / 900) + 0.04;
        col.set([1.0, agl < 15 ? 0.15 : 0.05, 0.05, a], i * 4);
      }
      void T;
      g.setAttribute('color', new THREE.BufferAttribute(col, 4));
      g.computeVertexNormals();
      const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
      m.renderOrder = 2; m.visible = false; m.userData.name = vs.name;
      this.coverage.push(m); this.scene.add(m);
    }
    this.setSensor(Math.max(0, r.viewsheds.findIndex((v) => v.role === 'RADAR_SITE')));
  }
  setSensor(i: number) {
    this.sensorIdx = ((i % this.coverage.length) + this.coverage.length) % this.coverage.length;
    this.coverage.forEach((m, k) => (m.visible = k === this.sensorIdx));
  }
  cycleSensor() { this.setSensor(this.sensorIdx + 1); }
  sensorName() { return this.replay.viewsheds[this.sensorIdx]?.name ?? '-'; }

  private buildEntities() {
    // crowded raids: smaller symbols and no per-track names for Red air (the HUD event log still names them)
    const crowded = this.replay.entities.filter((e) => e.platform_type !== 'STATIC').length > 40;
    if (crowded) { this.symScale = 0.024; this.trailS = 12; }
    for (const ent of this.replay.entities) {
      const label = crowded && ent.team === 'RED' && ent.platform_type !== 'STATIC' ? '' : ent.platform_type === 'INTERCEPTOR' ? ent.name.toUpperCase() : ent.name;
      const L = symbolTexture(ent.sidc, label, false), D = symbolTexture(ent.sidc, label, true);
      const mk = (x: typeof L) => new THREE.SpriteMaterial({ map: x.tex, sizeAttenuation: false, depthTest: false, transparent: true });
      const live = mk(L), dead = mk(D);
      const sprite = new THREE.Sprite(live);
      const sc = this.symScale * (ent.platform_type === 'STATIC' ? 0.85 : 1);
      sprite.scale.set(sc * L.aspect, sc, 1);
      sprite.center.set(0.5, 1 - L.anchorY);
      sprite.renderOrder = 10;
      const tc = TEAM_COL[ent.team];
      const stalk = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
        new THREE.LineBasicMaterial({ color: tc, transparent: true, opacity: 0.5 }));
      const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: tc, transparent: true, opacity: 0.85 }));
      trail.frustumCulled = false; stalk.frustumCulled = false;
      const rwr = new THREE.Mesh(new THREE.RingGeometry(0.85, 1.0, 48), new THREE.MeshBasicMaterial({ color: '#ffee58', transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthTest: false }));
      rwr.rotation.x = -Math.PI / 2; rwr.visible = false; rwr.renderOrder = 6;
      this.scene.add(sprite, stalk, trail, rwr);
      this.ents.push({ sprite, live, dead, stalk, trail, rwr, air: ent.platform_type !== 'STATIC' });
    }
  }

  // ---------------------------------------------------------------- M5 installation (C2 overlay)
  private inst: Installation | null = null;
  private instTl: StructureTimeline | null = null;
  private instViz: { outline: THREE.Line; fill: THREE.Mesh; label?: THREE.Sprite; labelKey: string }[] = [];
  private instSvc: { power: string; c2: string; comms: string } | null = null;
  private buildBase() {
    const I = parseInstallation(this.replay.sidecar); if (!I) return;
    this.inst = I; this.instTl = new StructureTimeline(I.structures.length, this.replay.events);
    const r = this.replay, G = heightGrid(r, 2), T = r.terrain;
    const ground: Ground = (x, y) => {
      const fx = Math.min(Math.max((x - T.x0) / G.res, 0), G.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / G.res, 0), G.ny - 1.000001);
      const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = G.ny, h = G.h;
      return (1 - ax) * ((1 - ay) * h[ix * ny + iy] + ay * h[ix * ny + iy + 1]) + ax * ((1 - ay) * h[(ix + 1) * ny + iy] + ay * h[(ix + 1) * ny + iy + 1]);
    };
    const line = (pts: THREE.Vector3[], color: string, opacity = 0.9, dashed = false) => {
      const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 8, gapSize: 6, transparent: true, opacity, depthTest: false })
        : new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthTest: false });
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), m); if (dashed) l.computeLineDistances(); l.renderOrder = 4; this.scene.add(l); return l;
    };
    const P = (x: number, y: number, dz = 1.5) => enuToThree(x, y, ground(x, y) + dz);
    for (const rd of I.roads) line(rd.pts.map(([x, y]) => P(x, y)), '#78909c', 0.75);
    for (const f of I.fences) line(f.pts.map(([x, y]) => P(x, y, 2)), '#b0bec5', 0.8, true);
    for (const w of I.walls) line(w.pts.map(([x, y]) => P(x, y, w.H)), w.kind === 'berm' ? '#a1887f' : '#d7ccc8', 0.95);
    const mk = new THREE.MeshLambertMaterial({ color: '#90a4ae' });
    for (const st of I.structures) {
      const pave = PAVEMENT_KINDS.has(st.kind);
      const shape = new THREE.Shape(footprintLoop(st, ground, 0).map((v) => new THREE.Vector2(v.x, -v.z)));
      const g = new THREE.ExtrudeGeometry(shape, { depth: pave ? 0.4 : st.H, bevelEnabled: false });
      g.rotateX(-Math.PI / 2); g.translate(0, ground(st.cx, st.cy) + 0.2, 0);
      const fill = new THREE.Mesh(g, pave ? new THREE.MeshLambertMaterial({ color: '#455a64' }) : mk.clone());
      fill.castShadow = !pave; fill.receiveShadow = true; this.scene.add(fill);
      const outline = line(footprintLoop(st, ground, (pave ? 0.6 : st.H) + 1.0), '#66bb6a', 0.95);
      const key = st.dal_weight >= 0.02 || ['toc', 'comms_tower', 'generator', 'ammo_magazine', 'fuel_tank', 'satcom'].includes(st.kind) ? st.name : '';
      this.instViz.push({ outline, fill, labelKey: key });
    }
  }
  private structLabel(text: string, color: string): THREE.Sprite {
    const c = document.createElement('canvas'); c.width = 512; c.height = 64; const g = c.getContext('2d')!;
    g.font = 'bold 26px DejaVu Sans, Arial'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.lineWidth = 6; g.strokeStyle = 'rgba(0,0,0,0.85)'; g.strokeText(text, 256, 32); g.fillStyle = color; g.fillText(text, 256, 32);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, sizeAttenuation: false, depthTest: false, transparent: true }));
    sp.scale.set(0.1, 0.0125, 1); sp.center.set(0.5, -0.4); sp.renderOrder = 12; this.scene.add(sp); return sp;
  }
  private updateBase(t: number) {
    if (!this.inst || !this.instTl) return;
    this.instSvc = servicesAt(this.replay.events, t);
    this.inst.structures.forEach((st, k) => {
      const S = this.instTl!.at(k, t), v = this.instViz[k];
      const col = S.burning ? (Math.floor(t * 3) % 2 ? '#ff7043' : '#ffab40') : S.destroyed ? '#ef5350' : S.hp < 0.97 ? '#ffca28' : '#66bb6a';
      (v.outline.material as THREE.LineBasicMaterial).color.set(col);
      if (!PAVEMENT_KINDS.has(st.kind)) (v.fill.material as THREE.MeshLambertMaterial).color.set(S.destroyed ? '#5d4037' : S.hp < 0.97 ? '#bcaaa4' : '#90a4ae');
      const status = S.burning ? 'BURNING' : S.destroyed ? 'DESTROYED' : S.hp < 0.97 ? `${Math.round((1 - S.hp) * 100)}% dmg` : '';
      const want = v.labelKey || (status ? st.name : '');
      const text = want ? `${want.replace(/_/g, ' ').toUpperCase()}${status ? ' · ' + status : ''}` : '';
      if ((v.label?.userData.text ?? '') !== text) {
        if (v.label) { this.scene.remove(v.label); v.label.material.map?.dispose(); v.label.material.dispose(); v.label = undefined; }
        if (text) { v.label = this.structLabel(text, status ? col : '#e0e0e0'); v.label.userData.text = text; v.label.position.copy(enuToThree(st.cx, st.cy, st.z0 + st.H + 2)); }
      }
    });
  }

  private buildJammerWedges() {
    const r = this.replay, half = r.sidecar.jammer_beam_half_rad ?? 0.5;
    for (const [slot, brg] of Object.entries(r.sidecar.jammer_bearing_rad ?? {})) {
      const e = this.s.idx(Number(slot)); if (e < 0) continue;
      const p = this.s.enu(e, 0), R = 4500, pts: THREE.Vector3[] = [enuToThree(p[0], p[1], p[2] + 60)];
      for (let k = 0; k <= 24; k++) { const a = (brg as number) - half + (2 * half * k) / 24; pts.push(enuToThree(p[0] + R * Math.cos(a), p[1] + R * Math.sin(a), p[2] + 60)); }
      pts.push(pts[0].clone());
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: '#ce93d8', dashSize: 80, gapSize: 60, transparent: true, opacity: 0.6 }));
      l.computeLineDistances();
      this.scene.add(l);
    }
  }

  private ensureTracks(n: number) {
    while (this.trackPool.length < n) {
      const pts = Array.from({ length: 49 }, (_, i) => new THREE.Vector3(Math.cos((i / 48) * Math.PI * 2), 0, Math.sin((i / 48) * Math.PI * 2)));
      const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: '#ffd54f', transparent: true, opacity: 0.95, depthTest: false }));
      const dot = new THREE.Mesh(new THREE.OctahedronGeometry(1, 0), new THREE.MeshBasicMaterial({ color: '#ffd54f', depthTest: false, transparent: true }));
      ring.renderOrder = 7; dot.renderOrder = 7;
      this.scene.add(ring, dot); this.trackPool.push({ ring, dot });
    }
  }

  update(t: number, dt: number, _jumped: boolean) {
    this.updateBase(t);
    const s = this.s, r = this.replay, F = r.frames;
    const camDist = this.camera.position.distanceTo(this.camTarget);
    // entities
    const tmp = new THREE.Vector3();
    r.entities.forEach((ent, e) => {
      const v = this.ents[e];
      const vis = ent.platform_type === 'INTERCEPTOR' ? s.mode(e, t) !== 1 : true;
      const alive = s.alive(e, t);
      const deadLong = !alive && ent.platform_type !== 'STATIC' && this.deathTime(e) < t - 6;
      v.sprite.visible = vis && !deadLong;
      v.sprite.material = alive ? v.live : v.dead;
      s.pos(e, t, v.sprite.position);
      if (v.air && vis && !deadLong) {
        const p = s.enu(e, t);
        const ground = enuToThree(p[0], p[1], groundAt(r, p[0], p[1]), tmp);
        (v.stalk.geometry.attributes.position as THREE.BufferAttribute).setXYZ(0, v.sprite.position.x, v.sprite.position.y, v.sprite.position.z);
        (v.stalk.geometry.attributes.position as THREE.BufferAttribute).setXYZ(1, ground.x, ground.y, ground.z);
        v.stalk.geometry.attributes.position.needsUpdate = true;
        v.stalk.visible = alive;
        // trail: last 25 s at 0.25 s spacing, only while alive/flying
        const pts: number[] = [];
        for (let tt = Math.max(F.t0, t - this.trailS); tt <= t; tt += 0.25) {
          if (ent.platform_type === 'INTERCEPTOR' && s.mode(e, tt) === 1) continue;
          const q = s.pos(e, tt, tmp); pts.push(q.x, q.y, q.z);
        }
        const q = v.sprite.position; pts.push(q.x, q.y, q.z);
        v.trail.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        v.trail.visible = true;
        const rw = s.rwr(e, t);
        v.rwr.visible = alive && rw > 0;
        if (v.rwr.visible) {
          (v.rwr.material as THREE.MeshBasicMaterial).color.set(rw >= 2 ? '#ff1744' : '#ffee58');
          v.rwr.position.copy(q); v.rwr.scale.setScalar(camDist * 0.012 * (1 + 0.25 * Math.sin(t * 8)));
        }
      } else { v.stalk.visible = false; v.trail.visible = v.air && !deadLong && vis; v.rwr.visible = false; }
    });
    // EKF tracks: circle radius = 2 sigma, sigma = sqrt(trace(P_pos)/3) (isotropic: only the trace is logged)
    const [step] = stepAtLocal(r, t);
    const rows = r.tracksByStep[step] ?? [];
    this.ensureTracks(rows.length);
    this.trackPool.forEach((p, i) => {
      const row = rows[i];
      p.ring.visible = p.dot.visible = !!row;
      if (!row) return;
      const c = enuToThree(row.x, row.y, row.z, tmp);
      const sig = Math.sqrt(Math.max(row.cov_r, 1) / 3), rad = Math.max(2 * sig, camDist * 0.004);
      const confirmed = (r.confirmedT.get(row.track_id) ?? Infinity) <= t;
      const assigned = r.assigned.has(row.track_id);
      const col = assigned ? '#4fc3ff' : confirmed ? '#ffd54f' : '#9e9e9e';
      (p.ring.material as THREE.LineBasicMaterial).color.set(col); (p.dot.material as THREE.MeshBasicMaterial).color.set(col);
      p.ring.position.copy(c); p.ring.scale.setScalar(rad);
      p.dot.position.copy(c); p.dot.scale.setScalar(camDist * 0.0035);
    });
    // comms links (Red mesh between team-mates; interceptor <-> its launcher datalink)
    const solid: number[] = [], jam: number[] = [], P = (e: number) => s.pos(e, t, new THREE.Vector3());
    const reds = r.entities.map((x, i) => [x, i] as const).filter(([x, i]) => x.team === 'RED' && s.alive(i, t)).map(([, i]) => i);
    const rp = reds.map(P);
    const link = (a: number, b: number) => {
      const ea = reds[a], eb = reds[b];
      const jammed = s.gnss(ea, t) || s.gnss(eb, t) || !s.comms(ea, t) || !s.comms(eb, t);
      const pa = rp[a], pb = rp[b];
      (jammed ? jam : solid).push(pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
    };
    if (reds.length <= 12) { for (let a = 0; a < reds.length; a++) for (let b = a + 1; b < reds.length; b++) link(a, b); }
    else {
      // crowded raid: a full mesh is O(n^2) segments (thousands) and unreadable; draw each Red's nearest team-mate only
      const seen = new Set<number>();
      for (let a = 0; a < reds.length; a++) {
        let best = -1, bd = Infinity;
        for (let b = 0; b < reds.length; b++) { if (b === a) continue; const d = rp[a].distanceToSquared(rp[b]); if (d < bd) { bd = d; best = b; } }
        if (best < 0) continue;
        const key = Math.min(a, best) * 4096 + Math.max(a, best);
        if (!seen.has(key)) { seen.add(key); link(a, best); }
      }
    }
    const launcher = r.entities.findIndex((x) => x.role === 'LAUNCHER_SITE');
    const guide: number[] = [];
    r.entities.forEach((x, e) => {
      if (x.platform_type !== 'INTERCEPTOR' || !s.alive(e, t)) return;
      const m = s.mode(e, t); if (m !== 4 && m !== 5) return;
      const pe = P(e);
      if (launcher >= 0) { const pl = P(launcher); ((s.gnss(e, t) || !s.comms(e, t)) ? jam : solid).push(pe.x, pe.y, pe.z, pl.x, pl.y, pl.z); }
      const lock = this.seekerLock.get(x.slot);
      if (m === 5 && lock !== undefined) { const te = s.idx(lock); if (te >= 0 && s.alive(te, t)) { const pt = P(te); guide.push(pe.x, pe.y, pe.z, pt.x, pt.y, pt.z); } }
    });
    setSeg(this.linksSolid, solid); setSeg(this.linksJam, jam, true); setSeg(this.guide, guide, true);
    // ESM lines of bearing (last 1.5 s)
    const esm: number[] = [];
    for (const ev of r.esm) {
      if (ev.t > t || ev.t < t - 1.5) continue;
      const se = s.idx(ev.sensor_id ?? ev.entity_id ?? -1); const brg = ev.bearing_rad ?? ev.bearing; if (se < 0 || brg === undefined) continue;
      const p = s.enu(se, t), a = enuToThree(p[0], p[1], p[2] + 10), b = enuToThree(p[0] + 7000 * Math.cos(brg), p[1] + 7000 * Math.sin(brg), p[2] + 10 + 7000 * Math.tan(ev.elev_rad ?? 0));
      esm.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
    setSeg(this.esmRays, esm);
    this.updateEventMarkers(t, camDist);
    // camera
    if (!this.controls) {
      damp(this.camera.position, this.camPos, 2.0, dt > 0 ? dt : 1);
      this.camera.lookAt(this.camTarget);
    } else this.controls.update();
  }

  private deathCache = new Map<number, number>();
  deathTime(e: number): number {
    if (this.deathCache.has(e)) return this.deathCache.get(e)!;
    const F = this.replay.frames; let td = Infinity;
    for (let s = 0; s < F.nSteps; s++) if (!F.alive[s * F.nEnt + e]) { td = F.t[s]; break; }
    this.deathCache.set(e, td); return td;
  }

  private markerObjs: THREE.Object3D[] = [];
  private updateEventMarkers(t: number, camDist: number) {
    for (const o of this.markerObjs) this.fx.remove(o);
    this.markerObjs = [];
    const s = this.s;
    for (const ev of this.replay.events) {
      if (ev.t > t) break;
      const age = t - ev.t;
      if (ev.type === 'SHORAD_BURST' && age < (ev.t_tof ?? 0.5) + 1.5) {
        const site = s.idx(ev.entity_id), bp = shoradBurstPoint(s, ev); if (site < 0 || !bp) continue;
        const a = s.pos(site, ev.t), b = enuToThree(bp[0], bp[1], bp[2]);
        const tof = ev.t_tof ?? 0.5, f = Math.min(age / tof, 1);
        if (f < 1) this.addLine([a, a.clone().lerp(b, f)], '#ffb74d');
        else this.addStar(b, '#ffb74d', camDist * 0.006 * (1 + (age - tof)), 1 - (age - tof) / 1.5);
      } else if ((ev.type === 'PROX_DETONATE' || ev.type === 'WARHEAD_DETONATION' || ev.type === 'DIRECT_IMPACT') && age < 3) {
        const p = ev.pos ? enuToThree(ev.pos[0], ev.pos[1], ev.pos[2]) : s.pos(Math.max(0, s.idx(ev.effector_id ?? ev.entity_id)), ev.t);
        this.addStar(p, ev.type === 'WARHEAD_DETONATION' ? '#ff1744' : '#ff7043', camDist * (0.016 + 0.02 * age), 1 - age / 3);
      } else if (ev.type === 'CFIT' && age < 4) {
        this.addStar(s.pos(Math.max(0, s.idx(ev.entity_id)), ev.t), '#b0bec5', camDist * 0.008, 1 - age / 4);
      } else if (ev.type === 'INTERCEPTOR_LAUNCH' && age < 2) {
        this.addStar(s.pos(Math.max(0, s.idx(ev.entity_id)), ev.t), '#4fc3ff', camDist * 0.006 * (1 + age), 1 - age / 2);
      }
    }
  }
  private addLine(pts: THREE.Vector3[], color: string) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true }));
    l.renderOrder = 8; this.fx.add(l); this.markerObjs.push(l);
  }
  private addStar(p: THREE.Vector3, color: string, size: number, opacity: number) {
    const m = new THREE.Mesh(STAR, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: Math.max(0, opacity), depthTest: false, side: THREE.DoubleSide }));
    m.position.copy(p); m.scale.setScalar(size); m.lookAt(this.camera.position); m.renderOrder = 9;
    this.fx.add(m); this.markerObjs.push(m);
  }

  /** Frame the action: DAL + Red tracks inside [t0, t1]. */
  frameAction(t0: number, t1: number) {
    const camQ = typeof location !== 'undefined' ? new URLSearchParams(location.search).get('cam') : null;
    if (this.inst && camQ === 'base') {
      // C2 overhead of the installation: near top-down over the structure bounding box
      const bb = new THREE.Box3();
      for (const st of this.inst.structures) bb.expandByPoint(enuToThree(st.cx, st.cy, st.z0));
      const c = bb.getCenter(new THREE.Vector3()), size = bb.getSize(new THREE.Vector3()), R = Math.max(size.x, size.z * 1.8) * 0.62;
      this.camTarget.copy(c); this.camOffset.set(0, R * 1.0, R * 0.42); this.applyFraming(true);
      return;
    }
    if (this.inst && camQ === 'raid') {
      // saturation raid: oblique view centred on the base, wide enough for the inbound axes (~3 km)
      let cx = 0, cy = 0; for (const st of this.inst.structures) { cx += st.cx; cy += st.cy; }
      cx /= this.inst.structures.length; cy /= this.inst.structures.length;
      const c = enuToThree(cx - 1100, cy + 300, this.inst.structures[0].z0), R = 4300;
      this.camTarget.copy(c); this.camOffset.set(-R * 0.25, R * 0.8, R * 0.7); this.applyFraming(true);
      return;
    }
    const s = this.s, box = new THREE.Box3();
    this.replay.entities.forEach((ent, e) => {
      if (ent.team === 'RED' || ent.role === 'DEFENDED_ASSET' || ent.role === 'RADAR_SITE' || ent.role === 'SHORAD_SITE') for (let tt = t0; tt <= t1; tt += 1) if (s.alive(e, tt) || ent.platform_type === 'STATIC') box.expandByPoint(s.pos(e, tt));
    });
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const R = Math.max(size.x, size.z, 1500) * 1.25;
    this.camTarget.copy(c);
    this.camOffset.set(-R * 0.35, R * 0.75, R * 0.95);
    this.applyFraming(true);
  }
  private camOffset = new THREE.Vector3(-1500, 5200, 6200);
  private applyFraming(snap = false) {
    // pull back for narrow (split-screen) panes so the same ground footprint stays in frame
    const k = Math.pow(Math.max(1, 1.7 / this.camera.aspect), 0.75);
    this.camPos.copy(this.camTarget).addScaledVector(this.camOffset, k);
    if (snap) { this.camera.position.copy(this.camPos); this.camera.lookAt(this.camTarget); }
  }

  setAspect(a: number) {
    if (Math.abs(a - this.camera.aspect) > 1e-3) { this.camera.aspect = a; this.camera.updateProjectionMatrix(); if (!this.controls) this.applyFraming(true); }
  }
  attachControls(dom: HTMLElement) {
    if (this.controls) return;
    this.controls = new OrbitControls(this.camera, dom);
    this.controls.target.copy(this.camTarget);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
  }
  detachControls() { this.controls?.dispose(); this.controls = undefined; }
  overlayLabel() {
    const sv = this.instSvc ? ` · base: PWR <b>${this.instSvc.power}</b> · C2 <b>${this.instSvc.c2}</b> · COMMS <b>${this.instSvc.comms}</b> · structures green ok / amber damaged / red destroyed / orange burning` : '';
    return `viewshed: <b>${this.sensorName()}</b> (red surface = coverage floor; LOS above it, incl. building masking) · EKF 2σ circles · comms (dashed red = jammed)${sv}`;
  }
}

const STAR = (() => {
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i < 16; i++) { const r = i % 2 ? 0.4 : 1; const a = (i / 16) * Math.PI * 2; pts.push(new THREE.Vector2(r * Math.cos(a), r * Math.sin(a))); }
  return new THREE.ShapeGeometry(new THREE.Shape(pts));
})();

function setSeg(l: THREE.LineSegments, pts: number[], dashed = false) {
  l.geometry.dispose();
  l.geometry = new THREE.BufferGeometry();
  l.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  if (dashed && pts.length) l.computeLineDistances();
}
function gridAtLocal(r: Replay, grid: Float32Array, x: number, y: number) {
  const T = r.terrain;
  const fx = Math.min(Math.max((x - T.x0) / T.res_m, 0), T.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / T.res_m, 0), T.ny - 1.000001);
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = T.ny;
  return (1 - ax) * ((1 - ay) * grid[ix * ny + iy] + ay * grid[ix * ny + iy + 1]) + ax * ((1 - ay) * grid[(ix + 1) * ny + iy] + ay * grid[(ix + 1) * ny + iy + 1]);
}
function groundAt(r: Replay, x: number, y: number) { return gridAtLocal(r, r.heightmap, x, y); }
function stepAtLocal(r: Replay, t: number): [number, number] {
  const F = r.frames; const u = Math.round((t - F.t0) / F.dt); return [Math.min(Math.max(u, 0), F.nSteps - 1), 0];
}
