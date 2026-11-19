/**
 * Atmosphere for Cinematic mode — a custom analytic sky + aerial-perspective shader (NOT three-geospatial: its
 * precomputed-LUT atmosphere is built around ECEF/globe coordinates and post-processing passes, which is a poor fit for a
 * flat 8 km ENU battlespace rendered under software GL). Model:
 *   sky(dir) = mix(horizon, zenith, h^0.45) * (0.8 + 0.2 * RayleighPhase(mu)) + sun * MieHG(mu, g=0.76) + sun disk
 *   terrain aerial perspective: f = 1 - exp(-d * density * (0.35 + 0.65 * exp(-(y - base)/scale))) toward
 *   in-scatter colour = mix(haze, sunColour, (max(dot(view, sun), 0))^8 * 0.5)  (height-dependent valley haze)
 */
import * as THREE from 'three';

export const ATMO = {
  sunDir: new THREE.Vector3(-0.55, 0.36, 0.62).normalize(), // low afternoon sun from the south-west
  sunColor: new THREE.Color(1.0, 0.92, 0.80),
  zenith: new THREE.Color(0.16, 0.33, 0.66),
  horizon: new THREE.Color(0.66, 0.74, 0.82),
  haze: new THREE.Color(0.62, 0.69, 0.77),
  density: 0.00006,
  fogBase: 600,
  fogScale: 450,
};

export function makeSky(): THREE.Mesh {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    uniforms: {
      uSun: { value: ATMO.sunDir }, uSunCol: { value: ATMO.sunColor }, uZenith: { value: ATMO.zenith },
      uHorizon: { value: ATMO.horizon }, uHaze: { value: ATMO.haze },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vDir = normalize(wp.xyz - cameraPosition);
        gl_Position = projectionMatrix * viewMatrix * wp;
        gl_Position.z = gl_Position.w; // far plane
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 uSun, uSunCol, uZenith, uHorizon, uHaze;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float h = max(d.y, 0.0);
        float mu = dot(d, normalize(uSun));
        float rayleigh = 0.75 * (1.0 + mu * mu);
        float g = 0.76;
        float mie = (1.0 - g * g) / (12.566 * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
        vec3 col = mix(uHorizon, uZenith, pow(h, 0.45)) * (0.8 + 0.2 * rayleigh);
        col += uSunCol * mie * 0.10;
        col += uSunCol * smoothstep(0.99955, 0.99985, mu) * 25.0;
        col = mix(col, uHaze, smoothstep(0.08, -0.02, d.y)); // valley haze band below the horizon
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const m = new THREE.Mesh(new THREE.SphereGeometry(45000, 48, 24), mat);
  m.frustumCulled = false; m.renderOrder = -10;
  return m;
}

/** Height-fog / aerial perspective GLSL inserted after <opaque_fragment> (linear, before tone mapping). */
export const AERIAL_GLSL = /* glsl */ `
  {
    vec3 vd = vWPos - cameraPosition;
    float dist = length(vd);
    float hf = exp(-max(vWPos.y - uFogBase, 0.0) / uFogScale);
    float f = 1.0 - exp(-dist * uFogDensity * (0.35 + 0.65 * hf));
    float sunAmt = pow(max(dot(normalize(vd), normalize(uSun)), 0.0), 8.0);
    vec3 inscatter = mix(uHaze, uSunCol, sunAmt * 0.5);
    gl_FragColor.rgb = mix(gl_FragColor.rgb, inscatter, clamp(f, 0.0, 1.0));
  }`;

export function atmoUniforms() {
  return {
    uSun: { value: ATMO.sunDir }, uSunCol: { value: ATMO.sunColor }, uHaze: { value: ATMO.haze },
    uFogDensity: { value: ATMO.density }, uFogBase: { value: ATMO.fogBase }, uFogScale: { value: ATMO.fogScale },
  };
}
export const ATMO_DECL = 'uniform vec3 uSun; uniform vec3 uSunCol; uniform vec3 uHaze; uniform float uFogDensity; uniform float uFogBase; uniform float uFogScale;';
