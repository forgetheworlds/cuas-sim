import * as THREE from "three";

export interface TerrainElevationRange {
  minElev: number;
  maxElev: number;
}

export interface TerrainTextures {
  grass?: THREE.Texture;
  rock?: THREE.Texture;
  snow?: THREE.Texture;
  rockN?: THREE.Texture;
}

/**
 * Compute [minElev, maxElev] from a terrain BufferGeometry's Y (elevation) attribute.
 */
export function computeTerrainElevationRange(
  geometry: THREE.BufferGeometry,
): TerrainElevationRange {
  const pos = geometry.getAttribute("position");
  if (!pos || pos.count === 0) {
    return { minElev: 0, maxElev: 100 };
  }
  let minElev = Infinity;
  let maxElev = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    if (y < minElev) minElev = y;
    if (y > maxElev) maxElev = y;
  }
  if (!Number.isFinite(minElev) || !Number.isFinite(maxElev)) {
    return { minElev: 0, maxElev: 100 };
  }
  if (Math.abs(maxElev - minElev) < 1) {
    maxElev = minElev + 1;
  }
  return { minElev, maxElev };
}

/**
 * Tactical / C2 terrain material with hypsometric elevation tinting, slope shading,
 * crisp 25 m / 100 m topographic contour lines, and 500 m ENU grid lines.
 * Does NOT mutate `sharedTerrainGeometry` attributes.
 */
export function createEngineeringTerrainMaterial(
  minElev: number,
  maxElev: number,
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.9,
    metalness: 0.08,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms["uMinElev"] = { value: minElev };
    shader.uniforms["uMaxElev"] = { value: maxElev };

    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
varying vec3 vTerrainWorldPos;
varying vec3 vTerrainWorldNormal;`,
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
vTerrainWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vTerrainWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform float uMinElev;
uniform float uMaxElev;
varying vec3 vTerrainWorldPos;
varying vec3 vTerrainWorldNormal;

float contourLine(float val, float spacing, float widthPx) {
  float scaled = val / spacing;
  float dist = abs(fract(scaled - 0.5) - 0.5);
  float df = max(fwidth(scaled), 1e-4);
  return 1.0 - smoothstep(0.0, widthPx * df, dist);
}`,
      )
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
float elevSpan = max(1.0, uMaxElev - uMinElev);
float elevT = clamp((vTerrainWorldPos.y - uMinElev) / elevSpan, 0.0, 1.0);
float slope = clamp(1.0 - abs(vTerrainWorldNormal.y), 0.0, 1.0);

vec3 valleyCol = vec3(0.055, 0.095, 0.145);
vec3 midCol = vec3(0.105, 0.165, 0.240);
vec3 ridgeCol = vec3(0.195, 0.275, 0.365);
vec3 baseCol = elevT < 0.5
  ? mix(valleyCol, midCol, elevT * 2.0)
  : mix(midCol, ridgeCol, (elevT - 0.5) * 2.0);

// Darken steep mountain ridges/shadows for high-contrast C2 legibility
baseCol *= mix(1.0, 0.62, smoothstep(0.12, 0.55, slope));

// Topographic contours: 25m minor, 100m major
float minorC = contourLine(vTerrainWorldPos.y, 25.0, 1.05);
float majorC = contourLine(vTerrainWorldPos.y, 100.0, 1.55);
baseCol = mix(baseCol, vec3(0.20, 0.38, 0.54), minorC * 0.35);
baseCol = mix(baseCol, vec3(0.32, 0.62, 0.85), majorC * 0.65);

// 500m ENU tactical grid lines
float gridX = contourLine(vTerrainWorldPos.x, 500.0, 1.15);
float gridZ = contourLine(vTerrainWorldPos.z, 500.0, 1.15);
float gridMask = max(gridX, gridZ);
baseCol = mix(baseCol, vec3(0.24, 0.48, 0.68), gridMask * 0.32);

diffuseColor.rgb = baseCol;`,
      );
  };

  mat.customProgramCacheKey = () => "cuas-engineering-terrain-v1";
  return mat;
}

/**
 * Physically-inspired alpine mountain terrain material with elevation/slope-driven
 * meadow, scree, stratified cliff rock, and high-ridge snow + procedural micro-detail.
 * Preserves Three.js PBR lighting, shadows, and FogExp2 aerial haze.
 */
export function createCinematicTerrainMaterial(
  minElev: number,
  maxElev: number,
  textures: TerrainTextures = {},
): THREE.MeshStandardMaterial {
  const textured = Boolean(textures.grass && textures.rock && textures.snow);
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.88,
    metalness: 0.03,
    // The shared terrain geometry uses normalised 0..1 UVs, so a tiled normal map would
    // stretch across the whole DEM. Keep the diffuse world-space splat instead.
    normalMap: null,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms["uMinElev"] = { value: minElev };
    shader.uniforms["uMaxElev"] = { value: maxElev };
    shader.uniforms["uUseTextures"] = { value: textured ? 1 : 0 };
    shader.uniforms["tGrass"] = { value: textures.grass ?? null };
    shader.uniforms["tRock"] = { value: textures.rock ?? null };
    shader.uniforms["tSnow"] = { value: textures.snow ?? null };

    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
varying vec3 vTerrainWorldPos;
varying vec3 vTerrainWorldNormal;`,
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
vTerrainWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vTerrainWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
uniform float uMinElev;
uniform float uMaxElev;
uniform float uUseTextures;
uniform sampler2D tGrass;
uniform sampler2D tRock;
uniform sampler2D tSnow;
varying vec3 vTerrainWorldPos;
varying vec3 vTerrainWorldNormal;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise2D(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmTerrain(vec2 p) {
  float v = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i++) {
    v += amp * valueNoise2D(p);
    p *= 2.07;
    amp *= 0.5;
  }
  return v;
}`,
      )
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
float elevSpan = max(1.0, uMaxElev - uMinElev);
float elevT = clamp((vTerrainWorldPos.y - uMinElev) / elevSpan, 0.0, 1.0);
float upDot = clamp(vTerrainWorldNormal.y, 0.0, 1.0);

vec2 worldXZ = vTerrainWorldPos.xz;
float macroNoise = fbmTerrain(worldXZ * 0.0045);
float detailNoise = fbmTerrain(worldXZ * 0.032);
float strata = 0.5 + 0.5 * sin(vTerrainWorldPos.y * 0.14 + macroNoise * 4.0);

vec3 meadowCol = mix(vec3(0.20, 0.27, 0.16), vec3(0.30, 0.35, 0.21), detailNoise);
vec3 screeCol = mix(vec3(0.35, 0.33, 0.29), vec3(0.46, 0.43, 0.38), detailNoise);
vec3 cliffRockCol = mix(vec3(0.23, 0.22, 0.21), vec3(0.36, 0.34, 0.32), strata * 0.65 + detailNoise * 0.35);
vec3 snowCol = mix(vec3(0.80, 0.85, 0.90), vec3(0.94, 0.96, 0.99), detailNoise);

// Altitude transition: valley meadow -> alpine scree -> high rock
float screeMask = smoothstep(0.18, 0.52, elevT + (macroNoise - 0.5) * 0.18);
vec3 terrainCol = mix(meadowCol, screeCol, screeMask);

// Steep cliffs expose bare stratified rock
float cliffMask = smoothstep(0.90, 0.68, upDot);
terrainCol = mix(terrainCol, cliffRockCol, cliffMask);

// Snow accumulates on high elevations with moderate slope
float snowElevMask = smoothstep(0.62, 0.84, elevT + (macroNoise - 0.5) * 0.12);
float snowSlopeMask = smoothstep(0.62, 0.84, upDot);
float snowMask = snowElevMask * snowSlopeMask;
terrainCol = mix(terrainCol, snowCol, snowMask);

// Subtle micro-AO in crevices
terrainCol *= mix(0.85, 1.06, detailNoise);

// Poly Haven aerial PBR splat (main-branch CinematicMode): two-scale grass/rock mix
// with slope-driven rock and high-altitude snow, modulated by the same terrain noise.
if (uUseTextures > 0.5) {
  vec2 uvA = worldXZ / 140.0;
  vec2 uvB = worldXZ / 900.0;
  vec3 cG = mix(texture2D(tGrass, uvA).rgb, texture2D(tGrass, uvB).rgb, 0.45);
  vec3 cR = mix(texture2D(tRock, uvA * 0.8).rgb, texture2D(tRock, uvB).rgb, 0.4);
  vec3 cS = texture2D(tSnow, uvA).rgb;
  float texSlope = 1.0 - upDot;
  float wRock = smoothstep(0.10, 0.28, texSlope + (macroNoise - 0.5) * 0.12);
  float wSnow = smoothstep(0.80, 0.90, elevT + (macroNoise - 0.5) * 0.10)
    * (1.0 - smoothstep(0.30, 0.50, texSlope));
  vec3 texCol = mix(mix(cG * 0.9, cR * 0.95, wRock), cS, wSnow)
    * (0.9 + 0.25 * detailNoise);
  // Retain the v2 hypsometric valley/scree/snow tint so the merged terrain still reads
  // as an alpine battlespace under the main-branch aerial photo detail.
  terrainCol = mix(terrainCol, texCol, 0.72);
}

diffuseColor.rgb = terrainCol;`,
      )
      .replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>
float snowElevR = smoothstep(0.62, 0.84, clamp((vTerrainWorldPos.y - uMinElev) / max(1.0, uMaxElev - uMinElev), 0.0, 1.0));
float snowSlopeR = smoothstep(0.62, 0.84, clamp(vTerrainWorldNormal.y, 0.0, 1.0));
roughnessFactor = mix(0.92, 0.48, snowElevR * snowSlopeR);`,
      );
  };

  mat.customProgramCacheKey = () => "cuas-cinematic-terrain-v1";
  return mat;
}
