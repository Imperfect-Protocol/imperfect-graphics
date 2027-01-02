/**
 * Unit grass blade: a 2-segment tapered strip in the XZ plane, width 1
 * at the base narrowing to a point at z = 1 (rows at z = 0, 0.5, 1).
 * Instanced with per-tuft lean/bend/width in the grass shader.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

export class BladeGeometry extends Geometry {
  constructor() {
    const verts = new Vertices(["position", "normal", "uv"]);
    const push = (x: number, z: number, u: number): void =>
      verts.push(x, 0, z, 0, -0.35, 0.94, u, z);
    const rows: readonly (readonly [number, number])[] = [
      [0.5, 0], [0.38, 0.5], [0.0, 1],
    ];
    for (const [w, z] of rows) {
      push(-w, z, 0);
      push(w, z, 1);
    }
    const idx: number[] = [
      0, 1, 2, 2, 1, 3,
      2, 3, 4, 4, 3, 5,
    ];
    super("blade", verts, idx);
  }
}
