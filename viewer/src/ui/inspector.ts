import { sampleTerrainElevation } from "../loaders/terrainMesh";
import type {
  EntityFrameState,
  EntityManifestEntry,
  FrameSample,
  LoadedRun,
  RunMeta,
  SimEvent,
  TrackState,
} from "../types";

export const MANEUVER_MODE_NAMES = [
  "CRUISE",
  "NOE",
  "DIVING",
  "EVADE",
  "ORBIT",
  "HOLD",
  "TERMINAL",
] as const;

export const RWR_STATE_NAMES = ["NONE", "SEARCH", "TRACK_LOCK"] as const;

const REPEATED_SENSOR_EVENTS = new Set<string>([
  "DETECT",
  "ESM_BEARING",
  "RWR_LOCK",
  "GNSS_DRIFT_ACTIVE",
  "JAM_LINK_CUT",
]);

export interface EntityControllerInfo {
  policy: string;
  target?: string;
  waveDelayS?: number;
  summary: string;
}

interface RedGroupMeta {
  name?: string;
  policy?: string;
  wave_delay_s?: number;
  policy_params?: Record<string, unknown>;
}

/**
 * Resolve which tactical policy / fire-control algorithm drives a given entity.
 */
export function resolveEntityController(
  meta: RunMeta,
  ent: EntityManifestEntry,
): EntityControllerInfo {
  if (ent.team === "RED") {
    const scenario = meta.scenario as { red?: { groups?: RedGroupMeta[] } };
    const groups = Array.isArray(scenario?.red?.groups) ? scenario.red.groups : [];
    // Sort longest group name first so prefix matching picks the most specific group.
    const sorted = [...groups].sort(
      (a, b) => (b.name?.length ?? 0) - (a.name?.length ?? 0),
    );
    const matched = sorted.find(
      (g) =>
        typeof g.name === "string" &&
        (ent.name === g.name || ent.name.startsWith(`${g.name}_`)),
    );
    if (matched) {
      const policy = matched.policy || "red.waypoint_strike";
      const rawTarget = matched.policy_params?.target_site;
      const target =
        typeof rawTarget === "string" && rawTarget.length > 0 ? rawTarget : undefined;
      const waveDelayS =
        typeof matched.wave_delay_s === "number" ? matched.wave_delay_s : undefined;
      const parts = [policy];
      if (target) parts.push(`-> ${target}`);
      if (waveDelayS && waveDelayS > 0) parts.push(`(+${waveDelayS.toFixed(0)}s)`);
      return {
        policy,
        target,
        waveDelayS,
        summary: parts.join(" "),
      };
    }
    return {
      policy: ent.role || "RED_AUTONOMOUS",
      summary: `${ent.role || "RED"} autonomous policy`,
    };
  }

  if (ent.platform_type === "AIR_INTERCEPTOR") {
    return {
      policy: "blue.interceptor_midcourse -> terminal_seeker",
      summary: "3D ProNav midcourse -> onboard terminal seeker",
    };
  }

  return {
    policy: "blue_fire_control",
    summary: `Blue automated C2 (${ent.role})`,
  };
}

/**
 * Filter episode events relevant to `entityId`, excluding clutter false plots
 * and `TRACK_CONFIRMED` (where `slot` holds `track_id` rather than an entity slot).
 */
export function getEntityEvents(events: SimEvent[], entityId: number): SimEvent[] {
  return events.filter((ev) => {
    if (ev.type === "FALSE_PLOT" || ev.type === "TRACK_CONFIRMED") return false;
    return ev.slot === entityId || ev.other === entityId;
  });
}

/**
 * Collapse high-rate repeated sensor polls while preserving the first detection
 * per sensor pair (and sensor modality) and all discrete kill-chain / attrition events.
 */
export function summarizeEntityEvents(
  events: SimEvent[],
  entityId: number,
): SimEvent[] {
  const relevant = getEntityEvents(events, entityId);
  const seenSensorKeys = new Set<string>();
  const out: SimEvent[] = [];
  for (const ev of relevant) {
    if (REPEATED_SENSOR_EVENTS.has(ev.type)) {
      const sensorTag = typeof ev.sensor === "string" ? ev.sensor : "";
      const key = `${ev.type}|${sensorTag}|${ev.slot ?? ""}|${ev.other ?? ""}`;
      if (seenSensorKeys.has(key)) continue;
      seenSensorKeys.add(key);
    }
    out.push(ev);
  }
  return out;
}

/**
 * Format a single Inspector timeline event row into human-readable kill-chain text.
 */
export function formatInspectorEvent(
  ev: SimEvent,
  selectedEntityId: number,
  entitiesById: Map<number, EntityManifestEntry>,
): string {
  const otherId = ev.slot === selectedEntityId ? ev.other : ev.slot;
  const otherEnt =
    typeof otherId === "number" ? entitiesById.get(otherId) : undefined;

  if (ev.type === "DETECT" && ev.sensor === "ISR_EOIR") {
    const sigmaStr =
      typeof ev.sigma_m === "number" ? ` (±${ev.sigma_m.toFixed(1)}m)` : "";
    const targetName = otherEnt?.name ?? `slot ${otherId ?? "?"}`;
    if (ev.slot === selectedEntityId) {
      return `${ev.t.toFixed(2)}s  ISR_FIX → ${targetName}${sigmaStr}`;
    }
    return `${ev.t.toFixed(2)}s  SPOTTED_BY_ISR ← ${targetName}${sigmaStr}`;
  }

  if (ev.type === "COMMAND_NEGATION" && ev.order_type === "SWARM_ORDER") {
    const txy = Array.isArray(ev.target_xy) ? (ev.target_xy as number[]) : [0, 0];
    const flank = Math.abs(Number(ev.flank_offset_m ?? 0));
    const postures = ["HOLD", "FLANK", "ATTACK"];
    const post = postures[Number(ev.posture ?? 2)] ?? "ATTACK";
    return `${ev.t.toFixed(2)}s  ISR_CMD → tgt=(${Math.round(txy[0] ?? 0)},${Math.round(txy[1] ?? 0)}) flank=±${Math.round(flank)}m posture=${post}`;
  }

  if (ev.type === "ENTITY_DESTROYED" && ev.cause === "MIDAIR_COLLISION") {
    const partner = otherEnt ? ` ↔ ${otherEnt.name}` : " (MIDAIR_COLLISION)";
    return `${ev.t.toFixed(2)}s  MIDAIR_COLLISION${partner}`;
  }

  let label = ev.type;
  let connector = " ↔ ";
  if (ev.type === "ENTITY_DESTROYED") {
    if (ev.slot === selectedEntityId) {
      label = "DESTROYED";
      connector = " by ";
    } else {
      label = "KILLED";
      connector = " → ";
    }
  }
  const who = otherEnt
    ? `${connector}${otherEnt.name}`
    : typeof ev.cause === "string"
      ? ` (${ev.cause})`
      : "";
  return `${ev.t.toFixed(2)}s  ${label}${who}`;
}

export interface InspectorCallbacks {
  onSelect: (entityId: number | null) => void;
  onFollowChase: (entityId: number) => void;
  onOrbitFocus: (entityId: number) => void;
  onSeek: (t: number) => void;
}

interface RosterRowRefs {
  rowEl: HTMLButtonElement;
  dotEl: HTMLSpanElement;
  statusEl: HTMLSpanElement;
}

export class DroneInspectorUI {
  private panel: HTMLElement;
  private rosterContainer: HTMLElement;
  private detailContainer: HTMLElement;
  private run?: LoadedRun;
  private callbacks: InspectorCallbacks;

  private selectedEntityId: number | null = null;
  private rosterRows = new Map<number, RosterRowRefs>();
  private controllerById = new Map<number, EntityControllerInfo>();
  private timelineEventsById = new Map<number, SimEvent[]>();
  private deathEventById = new Map<number, { t: number; cause: string }>();

  // Live telemetry DOM fields
  private titleEl?: HTMLElement;
  private subtitleEl?: HTMLElement;
  private btnChase?: HTMLButtonElement;
  private btnOrbit?: HTMLButtonElement;
  private controllerEl?: HTMLElement;
  private statusValEl?: HTMLElement;
  private modeBadgeEl?: HTMLElement;
  private speedEl?: HTMLElement;
  private altEl?: HTMLElement;
  private headingEl?: HTMLElement;
  private hpEl?: HTMLElement;
  private rwrEl?: HTMLElement;
  private commsEl?: HTMLElement;
  private ekfEl?: HTMLElement;
  private eventsListEl?: HTMLElement;
  private lastEventsEntityId: number | null | undefined = undefined;

  constructor(panel: HTMLElement, callbacks: InspectorCallbacks) {
    this.panel = panel;
    this.callbacks = callbacks;
    this.rosterContainer = panel.querySelector("#inspector-roster") as HTMLElement;
    this.detailContainer = panel.querySelector("#inspector-detail") as HTMLElement;

    const closeBtn = panel.querySelector("#btn-inspector-close");
    closeBtn?.addEventListener("click", () => {
      this.panel.classList.add("collapsed");
    });

    const clearBtn = panel.querySelector("#btn-inspector-clear");
    clearBtn?.addEventListener("click", () => {
      this.callbacks.onSelect(null);
    });
  }

  setRun(run: LoadedRun): void {
    this.run = run;
    this.controllerById.clear();
    this.timelineEventsById.clear();
    this.deathEventById.clear();
    this.lastEventsEntityId = undefined;

    for (const ent of run.meta.entities) {
      this.controllerById.set(ent.entity_id, resolveEntityController(run.meta, ent));
      const summary = summarizeEntityEvents(run.events, ent.entity_id);
      this.timelineEventsById.set(ent.entity_id, summary);

      const fatal = summary.find(
        (ev) =>
          (ev.type === "ENTITY_DESTROYED" || ev.type === "CFIT") &&
          ev.slot === ent.entity_id,
      );
      if (fatal) {
        this.deathEventById.set(ent.entity_id, {
          t: fatal.t,
          cause:
            typeof fatal.cause === "string"
              ? fatal.cause
              : fatal.type === "CFIT"
                ? "CFIT"
                : "DESTROYED",
        });
      }
    }

    this.buildRoster(run);
    this.buildDetailSkeleton();
  }

  setSelectedEntity(entityId: number | null): void {
    this.selectedEntityId = entityId;
    for (const [id, refs] of this.rosterRows) {
      refs.rowEl.classList.toggle("selected", id === entityId);
    }
    this.lastEventsEntityId = undefined;
  }

  toggleOpen(force?: boolean): boolean {
    const willOpen =
      force !== undefined ? force : this.panel.classList.contains("collapsed");
    this.panel.classList.toggle("collapsed", !willOpen);
    return willOpen;
  }

  isOpen(): boolean {
    return !this.panel.classList.contains("collapsed");
  }

  private buildRoster(run: LoadedRun): void {
    this.rosterContainer.innerHTML = "";
    this.rosterRows.clear();

    const groups: Array<{ title: string; entries: EntityManifestEntry[] }> = [
      {
        title: "Red Swarm",
        entries: run.meta.entities.filter(
          (e) => e.team === "RED" && e.platform_type !== "STATIC_SITE",
        ),
      },
      {
        title: "Blue Interceptors",
        entries: run.meta.entities.filter(
          (e) => e.team === "BLUE" && e.platform_type === "AIR_INTERCEPTOR",
        ),
      },
      {
        title: "Blue Sites",
        entries: run.meta.entities.filter(
          (e) => e.team === "BLUE" && e.platform_type === "STATIC_SITE",
        ),
      },
    ];

    for (const grp of groups) {
      if (grp.entries.length === 0) continue;
      const hdr = document.createElement("div");
      hdr.className = "insp-section-title";
      hdr.textContent = `${grp.title} (${grp.entries.length})`;
      this.rosterContainer.appendChild(hdr);

      for (const ent of grp.entries) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "roster-item";
        if (ent.entity_id === this.selectedEntityId) {
          btn.classList.add("selected");
        }
        btn.title = this.controllerById.get(ent.entity_id)?.summary ?? ent.role;

        const left = document.createElement("span");
        left.className = "roster-left";

        const dot = document.createElement("span");
        dot.className = `roster-dot ${ent.team === "RED" ? "red" : "blue"}`;

        const nameSpan = document.createElement("span");
        nameSpan.className = "roster-name";
        nameSpan.textContent = `${ent.name}`;

        left.append(dot, nameSpan);

        const statusSpan = document.createElement("span");
        statusSpan.className = "roster-status mono";
        statusSpan.textContent = ent.role;

        btn.append(left, statusSpan);
        btn.addEventListener("click", () => {
          this.callbacks.onSelect(ent.entity_id);
        });
        this.rosterContainer.appendChild(btn);
        this.rosterRows.set(ent.entity_id, {
          rowEl: btn,
          dotEl: dot,
          statusEl: statusSpan,
        });
      }
    }
  }

  private buildDetailSkeleton(): void {
    this.detailContainer.innerHTML = "";
    const emptyMsg = document.createElement("div");
    emptyMsg.id = "insp-empty";
    emptyMsg.className = "insp-empty";
    emptyMsg.textContent =
      "Click any drone in the 3D view or roster above (or press Tab) to inspect its policy, live telemetry, and kill-chain events.";

    const card = document.createElement("div");
    card.id = "insp-card";
    card.style.display = "none";

    const head = document.createElement("div");
    head.className = "insp-card-head";
    const headText = document.createElement("div");
    this.titleEl = document.createElement("div");
    this.titleEl.className = "insp-title mono";
    this.subtitleEl = document.createElement("div");
    this.subtitleEl.className = "insp-sub";
    headText.append(this.titleEl, this.subtitleEl);

    const actions = document.createElement("div");
    actions.className = "btn-group";
    this.btnChase = document.createElement("button");
    this.btnChase.type = "button";
    this.btnChase.textContent = "Follow (F)";
    this.btnChase.addEventListener("click", () => {
      if (this.selectedEntityId !== null) {
        this.callbacks.onFollowChase(this.selectedEntityId);
      }
    });
    this.btnOrbit = document.createElement("button");
    this.btnOrbit.type = "button";
    this.btnOrbit.textContent = "Focus";
    this.btnOrbit.addEventListener("click", () => {
      if (this.selectedEntityId !== null) {
        this.callbacks.onOrbitFocus(this.selectedEntityId);
      }
    });
    actions.append(this.btnChase, this.btnOrbit);
    head.append(headText, actions);
    card.appendChild(head);

    const grid = document.createElement("div");
    grid.className = "insp-grid";

    const addField = (label: string): HTMLElement => {
      const box = document.createElement("div");
      box.className = "insp-field";
      const lbl = document.createElement("span");
      lbl.className = "stat-label";
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "insp-val mono";
      box.append(lbl, val);
      grid.appendChild(box);
      return val;
    };

    const ctrlRow = document.createElement("div");
    ctrlRow.className = "insp-ctrl-box";
    const ctrlLbl = document.createElement("span");
    ctrlLbl.className = "stat-label";
    ctrlLbl.textContent = "Controlled By";
    this.controllerEl = document.createElement("div");
    this.controllerEl.className = "insp-ctrl-val mono";
    ctrlRow.append(ctrlLbl, this.controllerEl);
    card.appendChild(ctrlRow);

    this.statusValEl = addField("Status");
    this.modeBadgeEl = addField("Maneuver");
    this.speedEl = addField("Speed");
    this.altEl = addField("Alt (ASL / AGL)");
    this.headingEl = addField("Heading (ENU)");
    this.hpEl = addField("HP / Energy");
    this.rwrEl = addField("RWR");
    this.commsEl = addField("Comms / GNSS");
    this.ekfEl = addField("Blue EKF Error");
    card.appendChild(grid);

    const evHdr = document.createElement("div");
    evHdr.className = "insp-section-title";
    evHdr.textContent = "Kill-Chain Timeline (click to seek)";
    card.appendChild(evHdr);

    this.eventsListEl = document.createElement("div");
    this.eventsListEl.className = "insp-events";
    card.appendChild(this.eventsListEl);

    this.detailContainer.append(emptyMsg, card);
  }

  private resolveStatusLabel(st: EntityFrameState, t: number): {
    label: string;
    stateClass: "live" | "staged" | "dead";
  } {
    const death = this.deathEventById.get(st.entityId);
    if (death && t >= death.t - 1e-4) {
      return { label: death.cause, stateClass: "dead" };
    }
    if (!st.visible) {
      return { label: "STAGED", stateClass: "staged" };
    }
    if (!st.alive) {
      return { label: death?.cause ?? "DESTROYED", stateClass: "dead" };
    }
    const modeName =
      MANEUVER_MODE_NAMES[st.activeMode] ?? `MODE_${st.activeMode}`;
    return { label: modeName, stateClass: "live" };
  }

  update(sample: FrameSample): void {
    if (!this.run) return;

    // 1. Refresh roster status pills
    for (const st of sample.entityList) {
      const refs = this.rosterRows.get(st.entityId);
      if (!refs) continue;
      const { label, stateClass } = this.resolveStatusLabel(st, sample.t);
      refs.rowEl.classList.toggle("is-dead", stateClass === "dead");
      refs.rowEl.classList.toggle("is-staged", stateClass === "staged");
      refs.dotEl.classList.toggle("dead", stateClass === "dead");
      refs.dotEl.classList.toggle("staged", stateClass === "staged");
      refs.statusEl.textContent =
        stateClass === "live" && st.manifest.platform_type !== "STATIC_SITE"
          ? `${label} ${Math.round(st.velEnu.length())}m/s`
          : label;
    }

    // 2. Refresh selected detail card
    const emptyEl = this.detailContainer.querySelector("#insp-empty") as HTMLElement | null;
    const cardEl = this.detailContainer.querySelector("#insp-card") as HTMLElement | null;
    if (!emptyEl || !cardEl) return;

    if (this.selectedEntityId === null) {
      emptyEl.style.display = "block";
      cardEl.style.display = "none";
      return;
    }

    const st = sample.entities.get(this.selectedEntityId);
    if (!st) {
      emptyEl.style.display = "block";
      cardEl.style.display = "none";
      return;
    }

    emptyEl.style.display = "none";
    cardEl.style.display = "flex";

    const ctrl = this.controllerById.get(st.entityId);
    if (this.titleEl) {
      this.titleEl.textContent = `${st.manifest.name}  [slot ${st.manifest.slot}]`;
    }
    if (this.subtitleEl) {
      this.subtitleEl.textContent = `${st.manifest.team} • ${st.manifest.platform_type} • ${st.manifest.role}`;
    }
    if (this.controllerEl) {
      this.controllerEl.textContent = ctrl ? ctrl.summary : st.manifest.role;
    }

    const { label, stateClass } = this.resolveStatusLabel(st, sample.t);
    if (this.statusValEl) {
      this.statusValEl.textContent =
        stateClass === "live" ? "ACTIVE" : label;
      this.statusValEl.style.color =
        stateClass === "dead"
          ? "var(--red)"
          : stateClass === "staged"
            ? "var(--muted)"
            : "var(--green)";
    }

    const modeName =
      st.manifest.platform_type === "STATIC_SITE"
        ? "FIXED"
        : (MANEUVER_MODE_NAMES[st.activeMode] ?? `MODE_${st.activeMode}`);
    if (this.modeBadgeEl) {
      this.modeBadgeEl.textContent = st.visible ? modeName : "—";
      this.modeBadgeEl.style.color =
        modeName === "DIVING" || modeName === "TERMINAL"
          ? "var(--red)"
          : modeName === "EVADE"
            ? "var(--amber)"
            : "var(--text)";
    }

    const spd = st.velEnu.length();
    if (this.speedEl) {
      this.speedEl.textContent = st.visible ? `${spd.toFixed(1)} m/s` : "—";
    }

    if (this.altEl) {
      if (st.visible) {
        const ground = sampleTerrainElevation(
          this.run.heightmap,
          this.run.meta.terrain,
          st.posEnu.x,
          st.posEnu.y,
        );
        const agl = st.posEnu.z - ground;
        this.altEl.textContent = `${Math.round(st.posEnu.z)}m / ${Math.round(agl)}m`;
      } else {
        this.altEl.textContent = "—";
      }
    }

    if (this.headingEl) {
      if (st.visible && (Math.abs(st.velEnu.x) > 0.2 || Math.abs(st.velEnu.y) > 0.2)) {
        const yawDeg = (Math.atan2(st.velEnu.y, st.velEnu.x) * 180) / Math.PI;
        const navDeg = ((90 - yawDeg) % 360 + 360) % 360;
        this.headingEl.textContent = `${navDeg.toFixed(0)}° (yaw ${yawDeg.toFixed(0)}°)`;
      } else {
        this.headingEl.textContent = "—";
      }
    }

    if (this.hpEl) {
      this.hpEl.textContent = `${Math.round(st.hp * 100)}% / ${Math.round(st.energy * 100)}%`;
    }

    if (this.rwrEl) {
      const rwrLabel = RWR_STATE_NAMES[st.rwrState] ?? String(st.rwrState);
      this.rwrEl.textContent = rwrLabel;
      this.rwrEl.style.color =
        st.rwrState === 2
          ? "var(--red)"
          : st.rwrState === 1
            ? "var(--amber)"
            : "var(--muted)";
    }

    if (this.commsEl) {
      const cStr = st.commsLinked ? "OK" : "CUT";
      const gStr = st.gnssJammed ? "JAM" : "OK";
      this.commsEl.textContent = `${cStr} / ${gStr}`;
      this.commsEl.style.color =
        !st.commsLinked || st.gnssJammed ? "var(--amber)" : "var(--green)";
    }

    if (this.ekfEl) {
      if (st.visible && st.alive && st.manifest.team === "RED") {
        const nearest = findNearestTrack(st, sample.tracks, 900);
        if (nearest) {
          this.ekfEl.textContent = `T#${nearest.track.trackId} ±${nearest.distM.toFixed(0)}m${nearest.track.confirmed ? "" : " (tent)"}`;
          this.ekfEl.style.color = nearest.track.confirmed
            ? "var(--accent)"
            : "var(--amber)";
        } else {
          this.ekfEl.textContent = "Untracked";
          this.ekfEl.style.color = "var(--muted)";
        }
      } else {
        this.ekfEl.textContent = "—";
        this.ekfEl.style.color = "var(--muted)";
      }
    }

    // 3. Render clickable kill-chain event timeline when selection changes
    if (this.lastEventsEntityId !== this.selectedEntityId && this.eventsListEl) {
      this.lastEventsEntityId = this.selectedEntityId;
      this.eventsListEl.innerHTML = "";
      const evs = this.timelineEventsById.get(this.selectedEntityId) ?? [];
      if (evs.length === 0) {
        const none = document.createElement("div");
        none.className = "insp-empty";
        none.textContent = "No logged events for this slot.";
        this.eventsListEl.appendChild(none);
      } else {
        for (const ev of evs) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "insp-ev-row";
          btn.dataset.evT = String(ev.t);
          btn.textContent = formatInspectorEvent(
            ev,
            this.selectedEntityId,
            this.run.entitiesById,
          );
          btn.addEventListener("click", () => {
            this.callbacks.onSeek(ev.t);
          });
          this.eventsListEl.appendChild(btn);
        }
      }
    }

    // Highlight past vs future events along playback
    if (this.eventsListEl) {
      this.eventsListEl
        .querySelectorAll<HTMLButtonElement>(".insp-ev-row")
        .forEach((el) => {
          const et = Number(el.dataset.evT ?? "0");
          el.classList.toggle("past", et <= sample.t + 1e-4);
        });
    }
  }
}

export function findNearestTrack(
  st: EntityFrameState,
  tracks: TrackState[],
  maxDistM = 900,
): { track: TrackState; distM: number } | null {
  let best: TrackState | null = null;
  let bestDist = maxDistM;
  for (const tr of tracks) {
    if (tr.isFalseTrack) continue;
    const dx = tr.estEnu[0] - st.posEnu.x;
    const dy = tr.estEnu[1] - st.posEnu.y;
    const dz = tr.estEnu[2] - st.posEnu.z;
    const d = Math.hypot(dx, dy, dz);
    if (d < bestDist) {
      bestDist = d;
      best = tr;
    }
  }
  return best ? { track: best, distM: bestDist } : null;
}
