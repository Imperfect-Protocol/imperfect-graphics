/**
 * IsoCamera — the isometric half of the pipeline's camera story (the
 * perspective twin is scene/camera.ts): a fixed-distance eye on a ring
 * around the world's origin, Z-up. `adopt` rebuilds an orthographic
 * view-projection; `adoptPerspective` builds a perspective projection
 * with a lens-like cone (default 1 radian) while keeping the same orbit,
 * pan, focus and screen-unproject helpers.
 *
 * Default elevation is 1 radian (a 1-radian camera cone), with `yaw`
 * orbiting the ring — -π/4 puts the world's +x axis to the screen's right.
 */
import { multiplyIntoColumnMajor } from "../util/mat4";

interface ViewBasis {
  readonly zx: number;
  readonly zy: number;
  readonly zz: number;
  readonly xx: number;
  readonly xy: number;
  readonly xz: number;
  readonly yx: number;
  readonly yy: number;
  readonly yz: number;
}

export class IsoCamera {
  private readonly vp = new Float32Array(16);
  private readonly target: [number, number, number] = [0, 0, 0];
  private readonly eye: [number, number, number] = [0, 0, 0];
  private readonly right: [number, number, number] = [1, 0, 0];
  private readonly up: [number, number, number] = [0, 0, 1];
  private readonly fwd: [number, number, number] = [0, 0, -1];
  private perspectiveMode = false;
  private tanHalfH = 0;
  private tanHalfV = 0;

  /** Orthographic projection (classic isometric). */
  adopt(halfExtent: number, aspect: number,
        yaw: number = -Math.PI / 4,
        elevation: number = 1.0): Float32Array {
    this.perspectiveMode = false;
    this.tanHalfH = 0;
    this.tanHalfV = 0;
    return this.build(halfExtent, aspect, yaw, elevation, false, 1.0);
  }

  /** Perspective projection with a horizontal field-of-view cone
   *  `coneAngle` radians (default 1 radian). Framing at the focus matches
   *  the orthographic halfExtent so zoom/pan stay consistent. */
  adoptPerspective(halfExtent: number, aspect: number,
                   yaw: number = -Math.PI / 4,
                   elevation: number = 1.0,
                   coneAngle: number = 1.0): Float32Array {
    this.perspectiveMode = true;
    const half = Math.max(0.05, coneAngle * 0.5);
    this.tanHalfH = Math.tan(half);
    this.tanHalfV = this.tanHalfH / Math.max(aspect, 0.2);
    return this.build(halfExtent, aspect, yaw, elevation, true, coneAngle);
  }

  get viewProj(): Float32Array {
    return this.vp;
  }

  /** Vertical half-angle tangent of the perspective cone (0 for ortho). */
  get tanHalfVertical(): number {
    return this.tanHalfV;
  }

  get perspective(): boolean {
    return this.perspectiveMode;
  }

  /** Re-focus on the world origin (undo a pan). */
  centre(): void {
    this.target[0] = 0.0;
    this.target[1] = 0.0;
    this.target[2] = 0.0;
  }

  /** Re-focus on a ground point. */
  centreOn(x: number, y: number): void {
    this.target[0] = x;
    this.target[1] = y;
    this.target[2] = 0.0;
  }

  /** The focus point the view was last adopted around. */
  get focus(): readonly [number, number, number] {
    return this.target;
  }

  /** Map a normalised screen position (sx, sy in [-1, 1], y up) onto the
   *  z = 0 ground plane. Uses the basis from the last `adopt`. */
  unproject(sx: number, sy: number, halfExtent: number, aspect: number): [number, number] {
    return this.perspectiveMode
      ? this.unprojectPerspective(sx, sy)
      : this.unprojectOrtho(sx, sy, halfExtent, aspect);
  }

  /** Slide the focus across the ground plane (z stays 0). `dx`/`dy` are
   *  screen displacement in metres — right and up — so a drag maps 1:1
   *  onto the image. The up axis is tilted out of the ground, so its
   *  XY part is scaled back to full length (screen-up tracking), which
   *  keeps the focus on the terrain rather than lifting it. */
  pan(dx: number, dy: number): void {
    const ux = this.up[0], uy = this.up[1];
    const ul2 = ux * ux + uy * uy;
    if (ul2 < 1e-9) {
      return;                              // top-down: no ground projection
    }
    this.target[0] += this.right[0] * dx + (ux / ul2) * dy;
    this.target[1] += this.right[1] * dx + (uy / ul2) * dy;
  }

  get position(): readonly [number, number, number] {
    return this.eye;
  }

  /** The view basis, for the Frame record's right/up/fwd rows. */
  get axes(): {
    right: readonly [number, number, number];
    up: readonly [number, number, number];
    fwd: readonly [number, number, number];
  } {
    return { right: this.right, up: this.up, fwd: this.fwd };
  }

  private build(halfExtent: number, aspect: number, yaw: number,
                elevation: number, perspective: boolean,
                coneAngle: number): Float32Array {
    const a = Math.max(aspect, 0.2);
    const dist = this.viewDistance(halfExtent, perspective, coneAngle);
    const dir = this.viewDirection(yaw, elevation);
    const eye = this.placeEye(dist, dir);
    const basis = this.establishBasis(dir);
    const view = this.viewMatrix(basis, eye);
    const projection = this.projectionMatrix(halfExtent, a, dist, perspective);
    multiplyIntoColumnMajor(projection, view, this.vp);
    return this.vp;
  }

  /** Perspective distance chosen so the focus-plane half-width equals
   *  halfExtent (same apparent framing as the orthographic camera). */
  private viewDistance(halfExtent: number, perspective: boolean,
                       coneAngle: number): number {
    return perspective
      ? halfExtent / Math.max(0.05, Math.tan(coneAngle * 0.5))
      : 100.0;
  }

  private viewDirection(yaw: number,
                        elevation: number): [number, number, number] {
    const ce = Math.cos(elevation);
    return [ce * Math.cos(yaw), ce * Math.sin(yaw), Math.sin(elevation)];
  }

  /** The eye offset from the focus: fixed for a given yaw/elevation, so a
   *  pan slides the view instead of re-aiming it. */
  private placeEye(dist: number, dir: readonly [number, number, number]):
      [number, number, number] {
    const eye: [number, number, number] = [
      this.target[0] + dist * dir[0],
      this.target[1] + dist * dir[1],
      this.target[2] + dist * dir[2],
    ];
    this.eye[0] = eye[0]; this.eye[1] = eye[1]; this.eye[2] = eye[2];
    return eye;
  }

  /** The view basis, Z-up (the pipeline's ground plane is XY):
   *  z = backward (eye - target), x = up × z, y = z × x. */
  private establishBasis(dir: readonly [number, number, number]): ViewBasis {
    let zx = dir[0], zy = dir[1], zz = dir[2];
    const zl = Math.hypot(zx, zy, zz);
    zx /= zl; zy /= zl; zz /= zl;
    let xx = -zy, xy = zx, xz = 0.0;
    const xl = Math.hypot(xx, xy);
    xx /= xl; xy /= xl;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    this.right[0] = xx; this.right[1] = xy; this.right[2] = xz;
    this.up[0] = yx; this.up[1] = yy; this.up[2] = yz;
    this.fwd[0] = -zx; this.fwd[1] = -zy; this.fwd[2] = -zz;
    return { zx, zy, zz, xx, xy, xz, yx, yy, yz };
  }

  /** V, row-major: the basis as rows, translation folded in. */
  private viewMatrix(basis: ViewBasis,
                     eye: readonly [number, number, number]): number[] {
    const rt = -(basis.xx * eye[0] + basis.xy * eye[1] + basis.xz * eye[2]);
    const ut = -(basis.yx * eye[0] + basis.yy * eye[1] + basis.yz * eye[2]);
    const mt = -(basis.zx * eye[0] + basis.zy * eye[1] + basis.zz * eye[2]);
    return [
      basis.xx, basis.xy, basis.xz, rt,
      basis.yx, basis.yy, basis.yz, ut,
      basis.zx, basis.zy, basis.zz, mt,
      0, 0, 0, 1,
    ];
  }

  private projectionMatrix(halfExtent: number, aspect: number,
                           dist: number, perspective: boolean): number[] {
    return perspective
      ? this.perspectiveProjection(aspect, dist)
      : IsoCamera.orthoProjection(halfExtent, aspect);
  }

  private perspectiveProjection(aspect: number, dist: number): number[] {
    const near = Math.max(1.0, dist * 0.1);
    const far = dist + 600.0;
    const f = 1.0 / Math.max(this.tanHalfV, 1e-6);
    const A = far / (near - far);
    const B = (far * near) / (near - far);
    // WebGPU clip depth [0, 1], right-handed view (-z forward)
    return [
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, A, B,
      0, 0, -1, 0,
    ];
  }

  private static orthoProjection(halfExtent: number,
                                 aspect: number): number[] {
    // the ortho projection, row-major (near 1, far 300: the world is small).
    // The view is right-handed, so a point d metres in front has view-space
    // z = -d. WebGPU's clip-space depth is [0, 1] (NOT OpenGL's [-1, 1]):
    // depth = (-z - near) / (far - near), which puts near at 0 and far at 1.
    // Mapping to [-1, 1] here clips the whole world out of the raster.
    const near = 1.0, far = 300.0;
    const halfH = halfExtent / aspect;
    return [
      1.0 / halfExtent, 0, 0, 0,
      0, 1.0 / halfH, 0, 0,
      0, 0, -1.0 / (far - near), -near / (far - near),
      0, 0, 0, 1,
    ];
  }

  private unprojectPerspective(sx: number, sy: number): [number, number] {
    const ray = this.perspectiveRay(sx, sy);
    if (Math.abs(ray[2]) < 1e-9) {
      return [this.target[0], this.target[1]];
    }
    const t = -this.eye[2] / ray[2];
    return [this.eye[0] + ray[0] * t, this.eye[1] + ray[1] * t];
  }

  private perspectiveRay(sx: number, sy: number):
      [number, number, number] {
    const rx = this.fwd[0]
      + this.right[0] * (sx * this.tanHalfH)
      + this.up[0] * (sy * this.tanHalfV);
    const ry = this.fwd[1]
      + this.right[1] * (sx * this.tanHalfH)
      + this.up[1] * (sy * this.tanHalfV);
    const rz = this.fwd[2]
      + this.right[2] * (sx * this.tanHalfH)
      + this.up[2] * (sy * this.tanHalfV);
    return [rx, ry, rz];
  }

  private unprojectOrtho(sx: number, sy: number, halfExtent: number,
                         aspect: number): [number, number] {
    const X = sx * halfExtent;
    const Y = sy * (halfExtent / Math.max(aspect, 0.2));
    const xx = this.right[0], xy = this.right[1];
    const yx = this.up[0], yy = this.up[1];
    const det = xx * yy - xy * yx;
    if (Math.abs(det) < 1e-9) {
      return [this.target[0], this.target[1]];
    }
    return [
      (X * yy - Y * xy) / det + this.target[0],
      (Y * xx - X * yx) / det + this.target[1],
    ];
  }
}
