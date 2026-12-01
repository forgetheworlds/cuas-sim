import * as THREE from "three";
import type { TerrainMeta, ViewshedSite } from "../types";

/**
 * Build a displaced Three.js BufferGeometry from cuas-sim `heightmap.bin` (float32, shape (nx, ny)).
 *
 * Python `GridTerrain.heightmap_f32()` stores elevations in row-major `(nx, ny)` order
 * where `i` indexes East (+X_enu from xmin..xmax) and `j` indexes North (+Y_enu from ymin..ymax).
 * In Three.js coordinates (`enuPosToThree(x, y, z) -> (x, z, -y)`), vertex `(i, j)` sits at:
 *   (xmin + i*dx, heightmap[i*ny + j], -(ymin + j*dy)).
 *
 * Triangle winding `(v00, v10, v11)` and `(v00, v11, v01)` yields upward (+Y_3js) front faces
 * and upward vertex normals from `computeVertexNormals()`.
 */
export function buildTerrainGeometry(
  heightmap: Float32Array,
  terrainMeta: TerrainMeta,
): THREE.BufferGeometry {
  const { nx, ny, xmin, ymin, dx, dy } = terrainMeta;
  if (nx < 2 || ny < 2) {
    throw new Error(`Invalid terrain grid size ${nx}x${ny}; expected >= 2x2`);
  }
  const expectedLen = nx * ny;
  if (heightmap.length < expectedLen) {
    throw new Error(
      `Heightmap length ${heightmap.length} < expected ${expectedLen} (${nx}x${ny})`,
    );
  }

  const positions = new Float32Array(expectedLen * 3);
  const uvs = new Float32Array(expectedLen * 2);

  const invNx = 1 / (nx - 1);
  const invNy = 1 / (ny - 1);

  for (let i = 0; i < nx; i++) {
    const xEnu = xmin + i * dx;
    const u = i * invNx;
    const rowBase = i * ny;
    for (let j = 0; j < ny; j++) {
      const idx = rowBase + j;
      const yEnu = ymin + j * dy;
      const elev = heightmap[idx] ?? 0;

      const p3 = idx * 3;
      positions[p3] = xEnu;
      positions[p3 + 1] = elev;
      positions[p3 + 2] = -yEnu;

      const uv2 = idx * 2;
      uvs[uv2] = u;
      uvs[uv2 + 1] = j * invNy;
    }
  }

  const numCells = (nx - 1) * (ny - 1);
  const indices = new Uint32Array(numCells * 6);
  let ptr = 0;
  for (let i = 0; i < nx - 1; i++) {
    const row0 = i * ny;
    const row1 = (i + 1) * ny;
    for (let j = 0; j < ny - 1; j++) {
      const v00 = row0 + j;
      const v10 = row1 + j;
      const v01 = row0 + j + 1;
      const v11 = row1 + j + 1;

      indices[ptr++] = v00;
      indices[ptr++] = v10;
      indices[ptr++] = v11;

      indices[ptr++] = v00;
      indices[ptr++] = v11;
      indices[ptr++] = v01;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return geometry;
}

/**
 * Bilinear interpolation of terrain elevation (meters ASL) at ENU (x, y),
 * matching `GridTerrain.elevation` in `src/cuas_sim/terrain/provider.py`.
 */
export function sampleTerrainElevation(
  heightmap: Float32Array,
  terrainMeta: TerrainMeta,
  xEnu: number,
  yEnu: number,
): number {
  const { nx, ny, xmin, ymin, dx, dy } = terrainMeta;
  const nx1 = nx - 1;
  const ny1 = ny - 1;
  const u = (xEnu - xmin) / dx;
  const v = (yEnu - ymin) / dy;

  let i: number;
  let tx: number;
  if (u <= 0) {
    i = 0;
    tx = 0;
  } else if (u >= nx1) {
    i = nx1 - 1;
    tx = 1;
  } else {
    i = Math.floor(u);
    tx = u - i;
  }

  let j: number;
  let ty: number;
  if (v <= 0) {
    j = 0;
    ty = 0;
  } else if (v >= ny1) {
    j = ny1 - 1;
    ty = 1;
  } else {
    j = Math.floor(v);
    ty = v - j;
  }

  const base = i * ny + j;
  const z00 = heightmap[base] ?? 0;
  const z10 = heightmap[base + ny] ?? 0;
  const z01 = heightmap[base + 1] ?? 0;
  const z11 = heightmap[base + ny + 1] ?? 0;
  const omx = 1 - tx;
  const omy = 1 - ty;
  return omx * (omy * z00 + ty * z01) + tx * (omy * z10 + ty * z11);
}

/**
 * Bilinear interpolation of minimum visible altitude ASL (m) from a serialized ViewshedSite.
 */
export function sampleViewshedMinAlt(
  site: ViewshedSite,
  xEnu: number,
  yEnu: number,
): number {
  return sampleTerrainElevation(site.minVisibleAlt, site, xEnu, yEnu);
}
