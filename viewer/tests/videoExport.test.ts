import { describe, expect, it } from "vitest";
import { buildFrameSchedule, parseExportOptions } from "../src/export/videoExport";

describe("videoExport helpers", () => {
  it("parses export and hud query parameters cleanly", () => {
    expect(parseExportOptions("?run=foo&hud=0&export=1")).toEqual({
      hideHud: true,
      exportMode: true,
      pixelRatioOverride: null,
    });
    expect(parseExportOptions("?mode=split&pixelRatio=1.5")).toEqual({
      hideHud: false,
      exportMode: false,
      pixelRatioOverride: 1.5,
    });
  });

  it("builds deterministic 60 FPS frame schedules with exact dt = 1/60", () => {
    const sched = buildFrameSchedule(28, 8, 60);
    expect(sched.fps).toBe(60);
    expect(sched.dt).toBeCloseTo(1 / 60, 12);
    expect(sched.totalFrames).toBe(480);
    expect(sched.startSec).toBe(28);
    expect(sched.durationSec).toBeCloseTo(8, 12);

    expect(() => buildFrameSchedule(0, 1, 0)).toThrow();
    expect(() => buildFrameSchedule(-1, 1, 60)).toThrow();
    expect(() => buildFrameSchedule(0, 0, 60)).toThrow();
  });
});
