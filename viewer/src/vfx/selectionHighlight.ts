import * as THREE from "three";
import { findNearestTrack } from "../ui/inspector";
import type { FrameSample, LoadedRun } from "../types";

/**
 * Shared 3D selection overlay used by both EngineeringMode and CinematicMode:
 * renders the full flight trajectory ribbon and live pulsing selection ring
 * for the selected drone, plus an optional Truth-to-EKF-Track error line in C2 view.
 */
export class SelectionHighlight {
  readonly group = new THREE.Group();
  private selectedEntityId: number | null = null;
  private showTrackError: boolean;

  private pathGeo = new THREE.BufferGeometry();
  private pathMat = new THREE.LineBasicMaterial({
    color: 0x22d3ee,
    transparent: true,
    opacity: 0.88,
  });
  private pathLine: THREE.Line;

  private ringGeo: THREE.BufferGeometry;
  private ringMat = new THREE.LineBasicMaterial({
    color: 0x22d3ee,
    transparent: true,
    opacity: 0.95,
  });
  private ring: THREE.LineLoop;

  private trackPositions = new Float32Array(6);
  private trackGeo = new THREE.BufferGeometry();
  private trackMat = new THREE.LineDashedMaterial({
    color: 0xfacc15,
    dashSize: 16,
    gapSize: 10,
    transparent: true,
    opacity: 0.92,
  });
  private trackErrorLine: THREE.Line;

  constructor(showTrackError = false) {
    this.showTrackError = showTrackError;

    this.pathLine = new THREE.Line(this.pathGeo, this.pathMat);
    this.pathLine.frustumCulled = false;
    this.pathLine.renderOrder = 24;
    this.pathLine.visible = false;

    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < 36; i++) {
      const a = (i / 36) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a), 0, Math.sin(a)));
    }
    this.ringGeo = new THREE.BufferGeometry().setFromPoints(pts);
    this.ring = new THREE.LineLoop(this.ringGeo, this.ringMat);
    this.ring.renderOrder = 25;
    this.ring.visible = false;

    this.trackGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(this.trackPositions, 3),
    );
    this.trackErrorLine = new THREE.Line(this.trackGeo, this.trackMat);
    this.trackErrorLine.frustumCulled = false;
    this.trackErrorLine.renderOrder = 25;
    this.trackErrorLine.visible = false;

    this.group.add(this.pathLine, this.ring, this.trackErrorLine);
  }

  setSelectedEntity(run: LoadedRun | undefined, entityId: number | null): void {
    this.selectedEntityId = entityId;
    if (!run || entityId === null) {
      this.pathLine.visible = false;
      this.ring.visible = false;
      this.trackErrorLine.visible = false;
      return;
    }

    const ent = run.entitiesById.get(entityId);
    const traj = run.getEntityTrajectoryThree(entityId);
    if (traj.length >= 6) {
      this.pathGeo.setAttribute("position", new THREE.BufferAttribute(traj, 3));
      this.pathGeo.computeBoundingSphere();
      this.pathMat.color.setHex(ent?.team === "RED" ? 0xfb7185 : 0x38bdf8);
      this.pathLine.visible = true;
    } else {
      this.pathLine.visible = false;
    }
  }

  update(sample: FrameSample): void {
    if (this.selectedEntityId === null) {
      this.ring.visible = false;
      this.trackErrorLine.visible = false;
      return;
    }

    const st = sample.entities.get(this.selectedEntityId);
    if (!st || !st.visible) {
      this.ring.visible = false;
      this.trackErrorLine.visible = false;
      return;
    }

    const isStatic = st.manifest.platform_type === "STATIC_SITE";
    const pulse = 0.5 + 0.5 * Math.sin(sample.t * 8);
    const radius = isStatic ? 46 : 26 + 7 * pulse;
    this.ring.visible = true;
    this.ring.position.copy(st.posThree);
    this.ring.scale.set(radius, 1, radius);
    this.ringMat.color.setHex(
      !st.alive ? 0x94a3b8 : st.manifest.team === "RED" ? 0x22d3ee : 0xfacc15,
    );

    if (this.showTrackError && st.alive && st.manifest.team === "RED") {
      const nearest = findNearestTrack(st, sample.tracks, 900);
      if (nearest) {
        this.trackErrorLine.visible = true;
        this.trackPositions[0] = st.posThree.x;
        this.trackPositions[1] = st.posThree.y;
        this.trackPositions[2] = st.posThree.z;
        this.trackPositions[3] = nearest.track.estThree[0];
        this.trackPositions[4] = nearest.track.estThree[1];
        this.trackPositions[5] = nearest.track.estThree[2];
        (
          this.trackGeo.getAttribute("position") as THREE.BufferAttribute
        ).needsUpdate = true;
        this.trackErrorLine.computeLineDistances();
      } else {
        this.trackErrorLine.visible = false;
      }
    } else {
      this.trackErrorLine.visible = false;
    }
  }

  dispose(): void {
    this.pathGeo.dispose();
    this.pathMat.dispose();
    this.ringGeo.dispose();
    this.ringMat.dispose();
    this.trackGeo.dispose();
    this.trackMat.dispose();
  }
}
