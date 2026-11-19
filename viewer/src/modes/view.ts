import * as THREE from 'three';
import type { Replay } from '../loaders/replay';

export interface View {
  kind: 'eng' | 'cine';
  replay: Replay;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  toneMapping: THREE.ToneMapping;
  /** t = sim time (s); dt = step since last update (s, may be 0); jumped = discontinuity (scrub / seek). */
  update(t: number, dt: number, jumped: boolean): void;
  setAspect(a: number): void;
  /** Optional interactive controls attach. */
  attachControls?(dom: HTMLElement): void;
  detachControls?(): void;
  overlayLabel(): string;
}

/** Critically-damped exponential smoothing that is exact for any dt (deterministic for fixed dt sequences). */
export function damp(current: THREE.Vector3, target: THREE.Vector3, lambda: number, dt: number) {
  return current.lerp(target, 1 - Math.exp(-lambda * dt));
}
