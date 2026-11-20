import { describe, expect, it } from "vitest";
import type { EntityManifestEntry, RunMeta, SimEvent } from "../src/types";
import {
  formatInspectorEvent,
  getEntityEvents,
  resolveEntityController,
  summarizeEntityEvents,
} from "../src/ui/inspector";

describe("Drone Inspector helpers", () => {
  it("resolves controller policy, target, and wave delay for Red groups, interceptors, and Blue sites", () => {
    const meta = {
      scenario_name: "test",
      scenario_hash: "abc",
      master_seed: 1,
      dt: 0.02,
      t_max: 60,
      ticks: 3000,
      unit_costs: {},
      terrain: { nx: 2, ny: 2, xmin: 0, xmax: 100, ymin: 0, ymax: 100, dx: 100, dy: 100 },
      entities: [],
      scenario: {
        red: {
          groups: [
            {
              name: "strike",
              policy: "red.waypoint_strike",
              wave_delay_s: 0,
              policy_params: { target_site: "radar_east" },
            },
            {
              name: "strike_flank",
              policy: "red.high_dive",
              wave_delay_s: 12,
              policy_params: { target_site: "bunker_hq" },
            },
          ],
        },
      },
    } as unknown as RunMeta;

    const redFlank: EntityManifestEntry = {
      entity_id: 20,
      slot: 20,
      name: "strike_flank_0",
      team: "RED",
      platform_type: "AIR_FIXED_WING",
      role: "STRIKE",
      unit_cost: 15000,
      dal_weight: 0,
      owner_slot: -1,
      glb_asset: "fixed_wing_uav.glb",
      nato_sidc: "10060100001103000000",
    };
    const blueInt: EntityManifestEntry = {
      ...redFlank,
      entity_id: 6,
      slot: 6,
      name: "launcher_east_int_0",
      team: "BLUE",
      platform_type: "AIR_INTERCEPTOR",
      role: "INTERCEPTOR",
    };
    const blueSite: EntityManifestEntry = {
      ...redFlank,
      entity_id: 0,
      slot: 0,
      name: "radar_east",
      team: "BLUE",
      platform_type: "STATIC_SITE",
      role: "RADAR_SITE",
    };

    const flankCtrl = resolveEntityController(meta, redFlank);
    expect(flankCtrl.policy).toBe("red.high_dive");
    expect(flankCtrl.target).toBe("bunker_hq");
    expect(flankCtrl.waveDelayS).toBe(12);

    expect(resolveEntityController(meta, blueInt).policy).toBe(
      "blue.interceptor_midcourse -> terminal_seeker",
    );
    expect(resolveEntityController(meta, blueSite).policy).toBe("blue_fire_control");
  });

  it("filters out FALSE_PLOT and TRACK_CONFIRMED track IDs and summarizes repeated sensor hits", () => {
    const events: SimEvent[] = [
      { t: 1.0, tick: 50, type: "FALSE_PLOT", slot: 20 },
      { t: 2.0, tick: 100, type: "TRACK_CONFIRMED", slot: 20 }, // track_id 20, not entity 20
      { t: 3.0, tick: 150, type: "DETECT", slot: 0, other: 20, range_m: 1500 },
      { t: 3.5, tick: 175, type: "DETECT", slot: 0, other: 20, range_m: 1400 },
      { t: 4.0, tick: 200, type: "RWR_LOCK", slot: 20, other: 0 },
      { t: 8.2, tick: 410, type: "ENTITY_DESTROYED", slot: 20, other: 6, cause: "DIRECT_IMPACT" },
    ];

    const raw = getEntityEvents(events, 20);
    expect(raw.map((e) => e.type)).toEqual([
      "DETECT",
      "DETECT",
      "RWR_LOCK",
      "ENTITY_DESTROYED",
    ]);

    const compact = summarizeEntityEvents(events, 20);
    expect(compact.map((e) => e.type)).toEqual([
      "DETECT",
      "RWR_LOCK",
      "ENTITY_DESTROYED",
    ]);
  });

  it("keeps ISR_EOIR DETECT distinct from radar DETECT and formats ISR/MAC events", () => {
    const radarSite: EntityManifestEntry = {
      entity_id: 0,
      slot: 0,
      name: "radar_east",
      team: "BLUE",
      platform_type: "STATIC_SITE",
      role: "RADAR_SITE",
      unit_cost: 500000,
      dal_weight: 0.4,
      owner_slot: -1,
      glb_asset: "radar_site.glb",
      nato_sidc: "10031500001100000000",
    };
    const isrDrone: EntityManifestEntry = {
      ...radarSite,
      entity_id: 12,
      slot: 12,
      name: "isr_overwatch_0",
      team: "RED",
      platform_type: "AIR_FIXED_WING",
      role: "ISR",
    };
    const wingman: EntityManifestEntry = {
      ...isrDrone,
      entity_id: 13,
      slot: 13,
      name: "strike_0",
      role: "STRIKE",
    };
    const byId = new Map<number, EntityManifestEntry>([
      [0, radarSite],
      [12, isrDrone],
      [13, wingman],
    ]);

    const events: SimEvent[] = [
      { t: 1.0, tick: 50, type: "DETECT", slot: 0, other: 12, range_m: 1800 },
      {
        t: 2.0,
        tick: 100,
        type: "DETECT",
        slot: 12,
        other: 0,
        sensor: "ISR_EOIR",
        sigma_m: 7.4,
        range_m: 1750,
      },
      {
        t: 2.5,
        tick: 125,
        type: "DETECT",
        slot: 12,
        other: 0,
        sensor: "ISR_EOIR",
        sigma_m: 6.2,
        range_m: 1600,
      },
      {
        t: 5.0,
        tick: 250,
        type: "ENTITY_DESTROYED",
        slot: 12,
        other: 13,
        cause: "MIDAIR_COLLISION",
      },
    ];

    const summary = summarizeEntityEvents(events, 12);
    expect(summary).toHaveLength(3);
    expect(formatInspectorEvent(summary[1]!, 12, byId)).toBe(
      "2.00s  ISR_FIX → radar_east (±7.4m)",
    );
    expect(formatInspectorEvent(summary[1]!, 0, byId)).toBe(
      "2.00s  SPOTTED_BY_ISR ← isr_overwatch_0 (±7.4m)",
    );
    expect(formatInspectorEvent(summary[2]!, 12, byId)).toBe(
      "5.00s  MIDAIR_COLLISION ↔ strike_0",
    );
  });
});
