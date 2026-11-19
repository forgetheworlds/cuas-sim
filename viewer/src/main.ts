/**
 * cuas-sim Tactical & Cinematic Studio — vanilla Three.js WebGLRenderer, own render loop (no framework).
 *
 * URL params:
 *   run=<path under /runs>        primary replay (default m2_gauntlet/replays/gen01)
 *   b=<path under /runs>          optional second replay for Compare (Gen-1 vs Champion)
 *   mode=eng|cine|split|compare   initial layout (V toggles eng/cine, S split C2+Cinematic, C compare A|B)
 *   sub=eng|cine                  pane mode used inside compare (default cine)
 *   t=<s>                          initial time;  rate=<x> playback speed
 *   export=1                       deterministic export: no RAF loop; window.__advanceFrame(dt) drives time + render
 *   seed=<int>                     PRNG seed for VFX (export mode)
 */
import * as THREE from 'three';
import { httpFetcher, loadReplay, type Replay } from './loaders/replay';
import { EngineeringMode } from './modes/EngineeringMode';
import { CinematicMode, loadAssets } from './modes/CinematicMode';
import type { View } from './modes/view';
import { Hud, SPEEDS } from './hud/hud';
import { installSeededRandom } from './util/rng';

declare global {
  interface Window {
    __advanceFrame: (dt: number, draw?: boolean) => Promise<{ t: number }>;
    __seek: (t: number) => void;
    __viewerReady: boolean;
    __viewerError?: string;
    __state: () => any;
    __setLayout: (mode: string, sub?: string) => void;
  }
}

const P = new URLSearchParams(location.search);
const EXPORT = P.get('export') === '1';
installSeededRandom(Number(P.get('seed') ?? 1337)); // deterministic VFX in every mode
type Layout = 'eng' | 'cine' | 'split' | 'compare';

async function main() {
  const runA = P.get('run') ?? 'm2_gauntlet/replays/gen01';
  const runB = P.get('b');
  const canvas = document.getElementById('c') as HTMLCanvasElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: !EXPORT || P.get('aa') === '1', preserveDrawingBuffer: EXPORT, powerPreference: 'high-performance' });
  renderer.setPixelRatio(EXPORT ? 1 : Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.autoClear = false;

  const fetchSummary = async (run: string) => {
    try { const r = await fetch(`/runs/${run}/../../summary.json`); return r.ok ? await r.json() : null; } catch { return null; }
  };
  const [A, B, assets, summary] = await Promise.all([
    loadReplay(runA, httpFetcher(`/runs/${runA}`)),
    runB ? loadReplay(runB, httpFetcher(`/runs/${runB}`)) : Promise.resolve(null),
    loadAssets(renderer),
    fetchSummary(runA),
  ]);
  const label = (r: Replay, run: string) => (run.includes('champion') ? `Champion (gen${String(summary?.champion_generation ?? '?').padStart(2, '0')})` : run.includes('gen01') ? 'Gen-1' : run.split('/').pop()!);
  const labelA = label(A, runA), labelB = B && runB ? label(B, runB) : '';

  const views = new Map<string, View>();
  const getView = (which: 'A' | 'B', kind: 'eng' | 'cine'): View => {
    const key = which + kind;
    if (!views.has(key)) {
      const r = which === 'A' ? A : B!;
      views.set(key, kind === 'eng' ? new EngineeringMode(r) : new CinematicMode(r, assets));
    }
    return views.get(key)!;
  };

  // Disclaimer (SPEC §1.2 framing) — illustrative single episode, not representative of mean performance
  const sc = (r: Replay) => Number(r.meta.metrics?.red_score ?? NaN).toFixed(2);
  const scores = B ? `${labelA} red_score ${sc(A)} vs ${labelB} ${sc(B)}` : `${labelA} red_score ${sc(A)}`;
  const mean = summary ? ` Across the sealed Held-Out grid the mean scores were Gen-1 ${summary.gen1_score.toFixed(3)} vs champion ${summary.champion_score.toFixed(3)} (runs/m2_gauntlet/REPORT.md).` : '';
  const M = A.meta as any;
  const disclaimer = M.tier == null
    ? `<b class="warn">Illustrative single episode — not representative of mean performance.</b> Scenario <b>${M.scenario}</b> (not a sealed gauntlet order), seed ${M.seed}${M.selection ? ' — ' + M.selection : ''}: red_score ${sc(A)}. Base structures, damage, fires and service states are simulation truth; vehicles, aircraft and light poles are decorative. Comparative evidence under the Model Validity Envelope (SPEC §8.4).`
    : `<b class="warn">Illustrative single episode — not representative of mean performance.</b> Sealed Held-Out Boss order <b>${A.meta.blue_order}</b>, seed ${A.meta.seed}: ${scores}.${mean} Comparative evidence under the stated sensor, kinematic and doctrinal assumptions (Model Validity Envelope, SPEC §8.4).`;
  const envelope = String(A.sidecar.validity_envelope ?? '');

  const F = A.frames, tEnd = F.t[F.nSteps - 1];
  let t = Math.min(Math.max(Number(P.get('t') ?? F.t0), F.t0), tEnd);
  let speed = Number(P.get('rate') ?? 1);
  let playing = !EXPORT && P.get('paused') !== '1';
  let layout: Layout = (P.get('mode') as Layout) ?? 'eng';
  let sub: 'eng' | 'cine' = (P.get('sub') as any) ?? 'cine';
  let lastEng: 'eng' | 'cine' = 'eng';
  if (layout === 'compare' && !B) layout = 'split';
  let jumped = true;

  const hud = new Hud(A, {
    seek: (x) => { t = x; jumped = true; if (!playing) renderFrame(0); },
    togglePlay: () => (playing = !playing),
    setSpeed: (s) => (speed = s),
  }, EXPORT, disclaimer, envelope);

  type Pane = { view: View; x: number; w: number; title: string };
  let panes: Pane[] = [];
  const setLayout = (l: Layout) => {
    layout = l;
    panes.forEach((p) => p.view.detachControls?.());
    if (l === 'eng' || l === 'cine') panes = [{ view: getView('A', l), x: 0, w: 1, title: labelA }];
    else if (l === 'split') panes = [{ view: getView('A', 'eng'), x: 0, w: 0.5, title: labelA }, { view: getView('A', 'cine'), x: 0.5, w: 0.5, title: labelA }];
    else panes = [{ view: getView('A', sub), x: 0, w: 0.5, title: labelA }, { view: getView('B', sub), x: 0.5, w: 0.5, title: labelB }];
    hud.setPanes(panes.map((p) => ({ x: p.x, w: p.w, title: `<span class="${p.title.startsWith('Champion') ? 'warn' : ''}">${p.title}</span> — ${p.view.kind === 'eng' ? 'Engineering / C2' : 'Cinematic'}`, sub: p.view.overlayLabel() })));
    hud.setFeedVisible(l !== 'compare');
    if (!EXPORT) panes.forEach((p) => { if (p.view.kind === 'eng') p.view.attachControls?.(canvas); });
    // Initial framing of the climax window for engineering views
    const w0 = Number(P.get('t0') ?? t), w1 = Number(P.get('t1') ?? t + 25);
    panes.forEach((p) => { if (p.view instanceof EngineeringMode && !p.view.framed) { p.view.frameAction(w0, w1); p.view.framed = true; } });
    jumped = true;
  };

  function renderFrame(dt: number, draw = true) {
    const W = renderer.domElement.width, H = renderer.domElement.height;
    renderer.setScissorTest(true);
    renderer.setClearColor(0x000000, 1);
    renderer.clear();
    const seen = new Set<View>();
    panes.forEach((p, i) => {
      if (!seen.has(p.view)) { p.view.update(t, dt, jumped); seen.add(p.view); }
      const x = Math.round(p.x * W), w = Math.round(p.w * W);
      renderer.setViewport(x, 0, w, H); renderer.setScissor(x, 0, w, H);
      p.view.setAspect(w / H);
      if (!draw) return;
      renderer.toneMapping = p.view.toneMapping;
      renderer.toneMappingExposure = p.view.kind === 'cine' ? 1.0 : 1.0;
      renderer.clear();
      renderer.render(p.view.scene, p.view.camera);
      hud.setPaneSub(i, p.view.overlayLabel());
    });
    renderer.setScissorTest(false);
    jumped = false;
    hud.update(t, playing, speed);
  }

  window.addEventListener('keydown', (e) => {
    const k = e.key.toLowerCase();
    if (k === 'v') {
      if (layout === 'compare') { sub = sub === 'eng' ? 'cine' : 'eng'; setLayout('compare'); }
      else if (layout === 'split') setLayout(lastEng === 'eng' ? 'cine' : 'eng');
      else { lastEng = layout === 'eng' ? 'cine' : 'eng'; setLayout(lastEng); }
    } else if (k === 's') setLayout(layout === 'split' ? lastEng : 'split');
    else if (k === 'c' && B) setLayout(layout === 'compare' ? lastEng : 'compare');
    else if (k === ' ') { playing = !playing; e.preventDefault(); }
    else if (k === '-' || k === '_') speed = SPEEDS[Math.max(0, SPEEDS.indexOf(speed) - 1)] ?? 1;
    else if (k === '+' || k === '=') speed = SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(speed) + 1)] ?? 1;
    else if (k === ']' || k === '[') {
      const evs = A.events.filter((x) => !['DETECT', 'FALSE_PLOT', 'TRACK_CONFIRMED', 'GNSS_DRIFT_ACTIVE'].includes(x.type));
      const nx = k === ']' ? evs.find((x) => x.t > t + 0.05) : [...evs].reverse().find((x) => x.t < t - 0.05);
      if (nx) { t = nx.t; jumped = true; }
    } else if (k === 'r') panes.forEach((p) => (p.view as any).cycleSensor?.());
    else if (k === 'o') panes.forEach((p) => (p.view as any).toggleCam?.());
    else if (k === 'e') hud.toggleEnvelope();
    if (!playing) renderFrame(0);
  });
  window.addEventListener('resize', () => { renderer.setSize(window.innerWidth, window.innerHeight, false); if (!playing) renderFrame(0); });

  setLayout(layout);
  lastEng = layout === 'cine' ? 'cine' : 'eng';
  renderFrame(0);

  window.__seek = (x: number) => { t = x; jumped = true; };
  window.__setLayout = (m: string, s?: string) => { if (s) sub = s as any; setLayout(m as Layout); };
  window.__state = () => ({ t, layout, sub, speed, playing, panes: panes.map((p) => p.view.kind), runA, runB });
  /** Deterministic stepping for export: advance sim time by dt*speed, update every view, render once. */
  window.__advanceFrame = async (dt: number, draw = true) => {
    const step = dt * speed;
    t = Math.min(t + step, tEnd);
    renderFrame(step, draw); // draw=false: advance state/VFX only (pre-roll), no GPU work queued
    return { t };
  };
  window.__viewerReady = true;

  if (!EXPORT) {
    let last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.1); last = now;
      if (playing) { t += dt * speed; if (t >= tEnd) { t = tEnd; playing = false; } }
      renderFrame(playing ? dt * speed : 0);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }
}

main().catch((e) => { console.error(e); window.__viewerError = String(e?.stack ?? e); const h = document.getElementById('hud'); if (h) h.innerHTML = `<div class="panel" style="left:20px;top:20px;color:#ff6b6b">Failed to load replay: ${e}</div>`; });
