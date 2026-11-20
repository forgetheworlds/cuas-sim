import type * as THREE from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface ExportOptions {
  hideHud: boolean;
  exportMode: boolean;
  pixelRatioOverride: number | null;
}

export interface FrameSchedule {
  fps: number;
  dt: number;
  startSec: number;
  durationSec: number;
  totalFrames: number;
}

/**
 * Parse video-export query parameters (`?hud=0&export=1&pixelRatio=1`).
 */
export function parseExportOptions(search: string): ExportOptions {
  const params = new URLSearchParams(search);
  const hideHud = params.get("hud") === "0";
  const exportMode = params.get("export") === "1" || params.get("export") === "true";
  const rawPr = params.get("pixelRatio");
  let pixelRatioOverride: number | null = null;
  if (rawPr !== null) {
    const parsed = Number(rawPr);
    if (Number.isFinite(parsed) && parsed > 0) {
      pixelRatioOverride = Math.min(4, Math.max(0.5, parsed));
    }
  }
  return { hideHud, exportMode, pixelRatioOverride };
}

/**
 * Compute deterministic frame step schedule for exact fixed-timestep rendering.
 */
export function buildFrameSchedule(
  startSec: number,
  durationSec: number,
  fps: number,
): FrameSchedule {
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new Error(`Invalid fps: ${fps}`);
  }
  if (!Number.isFinite(startSec) || startSec < 0) {
    throw new Error(`Invalid startSec: ${startSec}`);
  }
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    throw new Error(`Invalid durationSec: ${durationSec}`);
  }
  const dt = 1 / fps;
  const totalFrames = Math.max(1, Math.round(durationSec * fps));
  return {
    fps,
    dt,
    startSec,
    durationSec: totalFrames * dt,
    totalFrames,
  };
}

/**
 * Apply deterministic viewport/HUD/controls overrides when running headless MP4 export.
 */
export function applyExportDisplayConfig(
  renderer: THREE.WebGLRenderer,
  controls: OrbitControls,
  options: ExportOptions,
): void {
  if (options.hideHud) {
    document.body.classList.add("hide-hud");
  }
  if (options.pixelRatioOverride !== null) {
    renderer.setPixelRatio(options.pixelRatioOverride);
  } else if (options.exportMode) {
    renderer.setPixelRatio(1);
  }
  if (options.exportMode) {
    controls.enableDamping = false;
  }
}
