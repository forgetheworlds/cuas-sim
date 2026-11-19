/** Plain HTML/CSS HUD (no framework): pane labels, scrubber with event jump markers, speed, disclaimer, legend. */
import type { Replay } from '../loaders/replay';
import { MARKER_EVENTS } from '../world/sampler';

export const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4];

export interface HudCallbacks { seek(t: number): void; togglePlay(): void; setSpeed(s: number): void }

export class Hud {
  root = document.getElementById('hud')!;
  private scrub!: HTMLInputElement;
  private tlabel!: HTMLElement;
  private playBtn!: HTMLButtonElement;
  private speedSel!: HTMLSelectElement;
  private labels: HTMLElement[] = [];
  private dividers: HTMLElement[] = [];
  private feed!: HTMLElement;
  private markersEl!: HTMLElement;

  constructor(private primary: Replay, private cb: HudCallbacks, exportMode: boolean, disclaimer: string, envelope: string) {
    if (exportMode) document.body.classList.add('export');
    this.root.innerHTML = `
      <div id="timeline" class="panel">
        <button id="play" title="Space">▶</button>
        <select id="speed" title="- / +">${SPEEDS.map((s) => `<option value="${s}">${s}x</option>`).join('')}</select>
        <span id="tlabel"></span>
        <div id="scrubwrap"><div id="markers"></div><input id="scrub" type="range" min="0" max="1" step="0.02" /></div>
      </div>
      <div id="disclaimer" class="panel"></div>
      <div id="eventfeed" class="panel"></div>
      <div id="envelope" class="panel"></div>
      <div id="legend" class="panel">
        <div><span class="k">V</span>Engineering ⇄ Cinematic</div>
        <div><span class="k">S</span>Split: C2 left + Cinematic right</div>
        <div><span class="k">C</span>Compare Gen-1 ⇄ Champion side-by-side</div>
        <div><span class="k">Space</span>play/pause <span class="k">-</span><span class="k">+</span>speed 0.1x–4x</div>
        <div><span class="k">[</span><span class="k">]</span>prev/next event &nbsp;<span class="k">R</span>cycle viewshed sensor</div>
        <div><span class="k">O</span>cinematic chase ⇄ overwatch &nbsp;<span class="k">E</span>validity envelope</div>
        <div class="dim">Drag to orbit (Engineering). Marker ticks on the timeline jump to events.</div>
      </div>`;
    this.scrub = this.root.querySelector('#scrub')!;
    this.tlabel = this.root.querySelector('#tlabel')!;
    this.playBtn = this.root.querySelector('#play')!;
    this.speedSel = this.root.querySelector('#speed')!;
    this.feed = this.root.querySelector('#eventfeed')!;
    this.markersEl = this.root.querySelector('#markers')!;
    (this.root.querySelector('#disclaimer') as HTMLElement).innerHTML = disclaimer;
    (this.root.querySelector('#envelope') as HTMLElement).textContent = envelope;
    const F = primary.frames;
    this.scrub.min = String(F.t0); this.scrub.max = String(F.t[F.nSteps - 1]);
    this.scrub.addEventListener('input', () => cb.seek(Number(this.scrub.value)));
    this.playBtn.addEventListener('click', () => cb.togglePlay());
    this.speedSel.value = '1';
    this.speedSel.addEventListener('change', () => cb.setSpeed(Number(this.speedSel.value)));
    this.buildMarkers();
  }

  private buildMarkers() {
    const F = this.primary.frames, t0 = F.t0, t1 = F.t[F.nSteps - 1];
    const show = new Set(['INTERCEPTOR_LAUNCH', 'SHORAD_BURST', 'PROX_DETONATE', 'WARHEAD_DETONATION', 'ENTITY_DESTROYED', 'CFIT', 'TERMINAL_DIVE', 'RED_TERMINAL_LOCK', 'SEEKER_HANDOFF', 'JAM_LINK_CUT', 'ESM_BEARING', 'RWR_LOCK', 'DIRECT_IMPACT']);
    for (const ev of this.primary.events) {
      if (!show.has(ev.type)) continue;
      const m = document.createElement('div');
      m.className = 'mk';
      m.style.left = `${((ev.t - t0) / (t1 - t0)) * 100}%`;
      m.style.background = MARKER_EVENTS[ev.type] ?? '#fff';
      m.title = `${ev.t.toFixed(2)} s  ${ev.type}${ev.entity_id !== undefined ? ' #' + ev.entity_id : ''}`;
      m.addEventListener('click', () => this.cb.seek(Math.max(t0, ev.t - 2)));
      this.markersEl.appendChild(m);
    }
  }

  setPanes(panes: { x: number; w: number; title: string; sub: string; cls?: string }[]) {
    this.labels.forEach((l) => l.remove()); this.dividers.forEach((d) => d.remove());
    this.labels = panes.map((p) => {
      const d = document.createElement('div');
      d.className = `pane-label panel ${p.cls ?? ''}`;
      d.style.left = `calc(${p.x * 100}% + 12px)`;
      d.style.maxWidth = `calc(${p.w * 100}% - 24px)`;
      d.innerHTML = `${p.title}<span class="sub">${p.sub}</span>`;
      this.root.appendChild(d); return d;
    });
    this.dividers = panes.slice(1).map((p) => { const d = document.createElement('div'); d.className = 'divider'; d.style.left = `${p.x * 100}%`; this.root.appendChild(d); return d; });
  }
  setPaneSub(i: number, sub: string) { const s = this.labels[i]?.querySelector('.sub'); if (s && s.innerHTML !== sub) s.innerHTML = sub; }

  update(t: number, playing: boolean, speed: number) {
    this.scrub.value = String(t);
    const F = this.primary.frames;
    this.tlabel.textContent = `t = ${t.toFixed(2)} / ${F.t[F.nSteps - 1].toFixed(0)} s  ${speed}x`;
    this.playBtn.textContent = playing ? '❚❚' : '▶';
    if (Number(this.speedSel.value) !== speed) this.speedSel.value = String(speed);
    const recent = this.primary.events.filter((e) => e.t <= t && e.t > t - 6 && MARKER_EVENTS[e.type] && e.type !== 'TRACK_CONFIRMED' && e.type !== 'GNSS_DRIFT_ACTIVE').slice(-6);
    const html = recent.length ? recent.map((e) => `<div><span style="color:${MARKER_EVENTS[e.type]}">■</span> ${e.t.toFixed(1)} s ${e.type}${e.entity_id !== undefined ? ' #' + e.entity_id : ''}</div>`).join('') : '<div class="dim">no recent events</div>';
    if (this.feed.innerHTML !== html) this.feed.innerHTML = html;
  }
  setFeedVisible(v: boolean) { this.feed.style.display = v ? '' : 'none'; }
  toggleEnvelope() { const e = this.root.querySelector('#envelope') as HTMLElement; e.style.display = e.style.display === 'block' ? 'none' : 'block'; }
}
