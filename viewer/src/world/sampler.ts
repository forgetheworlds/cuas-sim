/** Time-interpolated entity state from 50 Hz frames, converted to Three.js via coords.ts. */
import * as THREE from 'three';
import type { Replay } from '../loaders/replay';
import { stepAt } from '../loaders/replay';
import { enuQuatToThree, enuToThree, quatEnuToRpy, quadDisplayRpy, rpyToQuatEnu } from '../loaders/coords';

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();

export const QUAD_FIX = typeof location === 'undefined' || new URLSearchParams(location.search).get('quadfix') !== '0';

export class Sampler {
  private quadFix: boolean[];
  constructor(public r: Replay, fix = QUAD_FIX) { this.quadFix = r.entities.map((e) => fix && e.platform_type === 'QUAD'); }
  private q4(k: number, e: number, out: THREE.Quaternion) {
    const F = this.F; let x = F.quat[k], y = F.quat[k + 1], z = F.quat[k + 2], w = F.quat[k + 3];
    if (this.quadFix[e]) { const [r0, p0, y0] = quatEnuToRpy(x, y, z, w); const [r1, p1, y1] = quadDisplayRpy(r0, p0, y0); [x, y, z, w] = rpyToQuatEnu(r1, p1, y1); }
    return enuQuatToThree(x, y, z, w, out);
  }
  get F() { return this.r.frames; }
  idx(slot: number) { return this.r.slotIndex.get(slot) ?? -1; }

  /** ENU position (interpolated). */
  enu(e: number, t: number): [number, number, number] {
    const F = this.F, [s, f] = stepAt(F, t);
    const k0 = (s * F.nEnt + e) * 3, s1 = Math.min(s + 1, F.nSteps - 1), k1 = (s1 * F.nEnt + e) * 3;
    return [F.pos[k0] + (F.pos[k1] - F.pos[k0]) * f, F.pos[k0 + 1] + (F.pos[k1 + 1] - F.pos[k0 + 1]) * f, F.pos[k0 + 2] + (F.pos[k1 + 2] - F.pos[k0 + 2]) * f];
  }
  pos(e: number, t: number, out = new THREE.Vector3()): THREE.Vector3 {
    const p = this.enu(e, t);
    return enuToThree(p[0], p[1], p[2], out);
  }
  vel(e: number, t: number, out = new THREE.Vector3()): THREE.Vector3 {
    const F = this.F, [s] = stepAt(F, t), k = (s * F.nEnt + e) * 3;
    return enuToThree(F.vel[k], F.vel[k + 1], F.vel[k + 2], out);
  }
  /** Three.js object quaternion (B R_ENU B^T R_gltf_align), slerped between frames. */
  quat(e: number, t: number, out = new THREE.Quaternion()): THREE.Quaternion {
    const F = this.F, [s, f] = stepAt(F, t);
    const s1 = Math.min(s + 1, F.nSteps - 1);
    const k0 = (s * F.nEnt + e) * 4, k1 = (s1 * F.nEnt + e) * 4;
    this.q4(k0, e, qa);
    this.q4(k1, e, qb);
    return out.copy(qa).slerp(qb, f);
  }
  k(e: number, t: number) { const F = this.F, [s] = stepAt(F, t); return s * F.nEnt + e; }
  alive(e: number, t: number) { return this.F.alive[this.k(e, t)] === 1; }
  mode(e: number, t: number) { return this.F.mode[this.k(e, t)]; }
  comms(e: number, t: number) { return this.F.comms[this.k(e, t)] === 1; }
  gnss(e: number, t: number) { return this.F.gnss[this.k(e, t)] === 1; }
  rwr(e: number, t: number) { return this.F.rwr[this.k(e, t)]; }
  hp(e: number, t: number) { return this.F.hp[this.k(e, t)]; }
  /** Visible = alive and not stowed in the magazine (interceptors). */
  visible(e: number, t: number) { const k = this.k(e, t); return this.F.alive[k] === 1 && this.F.mode[k] !== 1 && this.F.mode[k] !== 0; }
  /** Nearest alive Red air entity to ENU point at time t. */
  nearestRed(t: number, p: [number, number, number], maxR = Infinity): number {
    let best = -1, bd = maxR;
    this.r.entities.forEach((ent, e) => {
      if (ent.team !== 'RED' || !this.alive(e, t)) return;
      const q = this.enu(e, t), d = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
      if (d < bd) { bd = d; best = e; }
    });
    return best;
  }
}

/** Key events used for VFX and timeline markers. */
export const MARKER_EVENTS: Record<string, string> = {
  INTERCEPTOR_LAUNCH: '#4fc3ff', SEEKER_HANDOFF: '#7fdcff', SHORAD_BURST: '#ffb74d', PROX_DETONATE: '#ff7043',
  WARHEAD_DETONATION: '#ff1744', ENTITY_DESTROYED: '#ff5252', CFIT: '#b0bec5', TERMINAL_DIVE: '#ffd54f',
  RED_TERMINAL_LOCK: '#ffee58', TRACK_CONFIRMED: '#c5e1a5', JAM_LINK_CUT: '#ce93d8', GNSS_DRIFT_ACTIVE: '#9575cd',
  DIRECT_IMPACT: '#ff1744', COMMAND_NEGATION: '#90a4ae', ESM_BEARING: '#80cbc4', RWR_LOCK: '#fff176',
};

/** SHORAD burst point reconstruction: events carry (t, t_tof, track_id) but no burst xyz, so the burst is placed on the
 * nearest Red truth position at t + t_tof (within the FC range). Documented in viewer/README.md. */
export function shoradBurstPoint(s: Sampler, ev: any): [number, number, number] | null {
  const se = s.idx(ev.entity_id);
  if (se < 0) return null;
  const site = s.enu(se, ev.t);
  const tb = ev.t + (ev.t_tof ?? 0.5);
  const e = s.nearestRed(tb, site, 4000);
  if (e < 0) return null;
  return s.enu(e, tb);
}
