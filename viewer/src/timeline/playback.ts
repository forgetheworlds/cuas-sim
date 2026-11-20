import type { PlaybackState, SimEvent } from "../types";

export const PLAYBACK_SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4] as const;

export class PlaybackController {
  private _t: number;
  private _tMin: number;
  private _tMax: number;
  private _playing: boolean;
  private _speed: number;
  private _keyEvents: SimEvent[];
  private _onChange?: (state: PlaybackState) => void;

  constructor(
    tMin: number,
    tMax: number,
    keyEvents: SimEvent[],
    options?: {
      initialT?: number;
      playing?: boolean;
      speed?: number;
      onChange?: (state: PlaybackState) => void;
    },
  ) {
    this._tMin = tMin;
    this._tMax = Math.max(tMin, tMax);
    this._t = this.clampT(options?.initialT ?? tMin);
    this._playing = options?.playing ?? true;
    this._speed = options?.speed ?? 1;
    this._keyEvents = keyEvents;
    this._onChange = options?.onChange;
  }

  get state(): PlaybackState {
    return {
      t: this._t,
      tMin: this._tMin,
      tMax: this._tMax,
      playing: this._playing,
      speed: this._speed,
    };
  }

  get t(): number {
    return this._t;
  }

  get tMin(): number {
    return this._tMin;
  }

  get tMax(): number {
    return this._tMax;
  }

  get playing(): boolean {
    return this._playing;
  }

  get speed(): number {
    return this._speed;
  }

  private clampT(t: number): number {
    if (!Number.isFinite(t)) return this._tMin;
    return Math.max(this._tMin, Math.min(this._tMax, t));
  }

  private emit(): void {
    this._onChange?.(this.state);
  }

  setPlaying(playing: boolean): void {
    this._playing = playing;
    this.emit();
  }

  togglePlay(): boolean {
    if (this._t >= this._tMax - 1e-6 && !this._playing) {
      this._t = this._tMin;
    }
    this._playing = !this._playing;
    this.emit();
    return this._playing;
  }

  setSpeed(speed: number): void {
    this._speed = Math.max(0.1, Math.min(4, speed));
    this.emit();
  }

  seek(t: number): { prevT: number; nextT: number } {
    const prevT = this._t;
    this._t = this.clampT(t);
    this.emit();
    return { prevT, nextT: this._t };
  }

  /**
   * Advance simulation time during interactive rAF playback (scaled by `speed`).
   */
  stepInteractive(wallDt: number): { prevT: number; nextT: number; simDt: number } {
    const prevT = this._t;
    if (!this._playing || wallDt <= 0) {
      return { prevT, nextT: prevT, simDt: 0 };
    }
    const simDt = Math.min(0.25, wallDt) * this._speed;
    let nextT = prevT + simDt;
    if (nextT >= this._tMax) {
      nextT = this._tMax;
      this._playing = false;
    }
    this._t = nextT;
    this.emit();
    return { prevT, nextT, simDt: nextT - prevT };
  }

  /**
   * Deterministic step used by `window.__advanceFrame(dt)` (exact unscaled `dt`).
   */
  advanceDeterministic(dt: number): { prevT: number; nextT: number; simDt: number } {
    const prevT = this._t;
    const simDt = Math.max(0, dt);
    const nextT = this.clampT(prevT + simDt);
    this._t = nextT;
    this.emit();
    return { prevT, nextT, simDt: nextT - prevT };
  }

  jumpNextKeyEvent(): SimEvent | null {
    for (const ev of this._keyEvents) {
      if (ev.t > this._t + 0.025) {
        this.seek(ev.t);
        return ev;
      }
    }
    return null;
  }

  jumpPrevKeyEvent(): SimEvent | null {
    for (let i = this._keyEvents.length - 1; i >= 0; i--) {
      const ev = this._keyEvents[i]!;
      if (ev.t < this._t - 0.05) {
        this.seek(ev.t);
        return ev;
      }
    }
    return null;
  }
}
