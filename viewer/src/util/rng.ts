/** Deterministic PRNG. Export mode replaces Math.random (used inside three.quarks) so video frames are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function installSeededRandom(seed: number): void {
  Math.random = mulberry32(seed);
}
/** Stable hash -> [0,1) for per-event deterministic jitter independent of call order. */
export function hash01(...xs: number[]): number {
  let h = 2166136261 >>> 0;
  for (const x of xs) {
    h ^= Math.floor(x * 1000) >>> 0;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return mulberry32(h)();
}
