/** Terrain geometry from the exact sim heightmap (float32 [nx, ny], 80 m grid). */
import * as THREE from 'three';
import type { Replay } from '../loaders/replay';

function cr(p0: number, p1: number, p2: number, p3: number, t: number) {
  // Catmull-Rom: passes exactly through the grid nodes (no invented relief between them)
  return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
}

export function heightGrid(r: Replay, up: number): { nx: number; ny: number; res: number; h: Float32Array } {
  const T = r.terrain, H = r.heightmap;
  if (up <= 1) return { nx: T.nx, ny: T.ny, res: T.res_m, h: H };
  const nx = (T.nx - 1) * up + 1, ny = (T.ny - 1) * up + 1, h = new Float32Array(nx * ny);
  const g = (ix: number, iy: number) => H[Math.min(Math.max(ix, 0), T.nx - 1) * T.ny + Math.min(Math.max(iy, 0), T.ny - 1)];
  for (let i = 0; i < nx; i++) {
    const fx = i / up, ix = Math.floor(fx), tx = fx - ix;
    for (let j = 0; j < ny; j++) {
      const fy = j / up, iy = Math.floor(fy), ty = fy - iy;
      const col = [-1, 0, 1, 2].map((d) => cr(g(ix - 1, iy + d), g(ix, iy + d), g(ix + 1, iy + d), g(ix + 2, iy + d), tx));
      h[i * ny + j] = cr(col[0], col[1], col[2], col[3], ty);
    }
  }
  return { nx, ny, res: T.res_m / up, h };
}

/** BufferGeometry in Three.js coordinates (p_3js = (east, up, -north)); uv in metres / tile. */
export function buildTerrainGeometry(r: Replay, up = 1, tile = 400, skirt = 0): THREE.BufferGeometry {
  const T = r.terrain;
  const { nx, ny, res, h } = heightGrid(r, up);
  const pos = new Float32Array(nx * ny * 3), uv = new Float32Array(nx * ny * 2), elev = new Float32Array(nx * ny);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const k = i * ny + j, x = T.x0 + i * res, y = T.y0 + j * res, z = h[k];
    pos[k * 3] = x; pos[k * 3 + 1] = z; pos[k * 3 + 2] = -y;
    uv[k * 2] = x / tile; uv[k * 2 + 1] = y / tile; elev[k] = z;
  }
  const idx: number[] = [];
  for (let i = 0; i < nx - 1; i++) for (let j = 0; j < ny - 1; j++) {
    const a = i * ny + j, b = (i + 1) * ny + j, c = (i + 1) * ny + j + 1, d = i * ny + j + 1;
    // CCW seen from +Y (up) in three coords
    idx.push(a, b, d, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('elev', new THREE.BufferAttribute(elev, 1));
  g.setIndex(idx);
  g.computeVertexNormals();
  void skirt;
  return g;
}

/** Bilinear lookup on any [nx, ny] grid aligned with the terrain (e.g. a viewshed). */
export function gridAt(r: Replay, grid: Float32Array, x: number, y: number): number {
  const T = r.terrain;
  const fx = Math.min(Math.max((x - T.x0) / T.res_m, 0), T.nx - 1.000001), fy = Math.min(Math.max((y - T.y0) / T.res_m, 0), T.ny - 1.000001);
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ny = T.ny;
  return (1 - ax) * ((1 - ay) * grid[ix * ny + iy] + ay * grid[ix * ny + iy + 1]) + ax * ((1 - ay) * grid[(ix + 1) * ny + iy] + ay * grid[(ix + 1) * ny + iy + 1]);
}
