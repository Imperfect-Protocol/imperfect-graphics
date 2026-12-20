/**
 * Camera — the scene's first-class citizen (LightAndGeometry's Camera,
 * plan §6): position + orientation axes + focal length, owning its
 * view-projection matrix. `adopt` copies one frame's pinhole data in
 * (the cockpit's cameraOf math — heading, pitch, bank axes); the VP
 * matrix and the projection helpers are THIS class's behaviour.
 *
 * The per-frame VP build is one-off CPU math (the plan's law: massive
 * math on GPU, one-offs on CPU); everything downstream — terrain quad
 * generation, the tile index, every vertex — reads the one uniform.
 */
import { multiplyIntoColumnMajor } from "../util/mat4";
import type { ViewCamera } from "./view-camera";

export type { ViewCamera } from "./view-camera";

const NEAR = 0.2;                        // the CPU path's depth cut
const FAR = 24000.0;                     // the world's draw distance K

export class Camera {
  private readonly vp = new Float32Array(16);
  private px = 0; private py = 0; private pz = 0;
  private W = 1; private H = 1;

  /** Take one frame's pinhole data (mutating adopt — no per-frame
   *  allocation) and rebuild the view-projection matrix. */
  adopt(cam: ViewCamera, focalPx: number): void {
    this.px = cam.px; this.py = cam.py; this.pz = cam.pz;
    this.W = Math.max(2, Math.ceil(cam.W));
    this.H = Math.max(2, Math.ceil(cam.H));
    const view = this.viewMatrix(cam);
    const projection = this.projectionMatrix(focalPx);
    multiplyIntoColumnMajor(projection, view, this.vp);
  }

  get position(): readonly [number, number, number] {
    return [this.px, this.py, this.pz];
  }

  get width(): number {
    return this.W;
  }

  get height(): number {
    return this.H;
  }

  /** The column-major VP matrix for the Frame uniform. */
  get viewProj(): Float32Array {
    return this.vp;
  }

  /** V, row-major: the axes as rows, translation folded in. */
  private viewMatrix(cam: ViewCamera): number[] {
    const r = [cam.rx, cam.ry, cam.rz];
    const u = [cam.ux, cam.uy, cam.uz];
    const m = [cam.fx, cam.fy, cam.fz];        // +forward: depth-positive
    const rt = -(r[0] * cam.px + r[1] * cam.py + r[2] * cam.pz);
    const ut = -(u[0] * cam.px + u[1] * cam.py + u[2] * cam.pz);
    const mt = -(m[0] * cam.px + m[1] * cam.py + m[2] * cam.pz);
    return [
      r[0], r[1], r[2], rt,
      u[0], u[1], u[2], ut,
      m[0], m[1], m[2], mt,
      0, 0, 0, 1,
    ];
  }

  /** P, row-major: ndc.x = x·(2f/W)/depth, ndc.y = y·(2f/H)/depth. */
  private projectionMatrix(focalPx: number): number[] {
    const p00 = (2.0 * focalPx) / this.W;
    const p11 = (2.0 * focalPx) / this.H;
    const p22 = FAR / (FAR - NEAR);            // depth [near, far] -> [0, 1]
    const p23 = (-FAR * NEAR) / (FAR - NEAR);
    return [
      p00, 0, 0, 0,
      0, p11, 0, 0,
      0, 0, p22, p23,
      0, 0, 1, 0,
    ];
  }
}
