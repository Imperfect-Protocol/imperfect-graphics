/**
 * Unit sphere ball centred at the origin, radius 1, smooth radial
 * normals. Used for near-field tree foliage balls; instanced and
 * scaled per leaf cluster.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

export class BallGeometry extends Geometry {
  constructor(segments = 10, rings = 6) {
    const verts = new Vertices(["position", "normal", "uv"]);
    const push = (x: number, y: number, z: number,
                   u: number, v: number): void =>
      verts.push(x, y, z, x, y, z, u, v);
    const idx: number[] = [];
    const row = segments + 1;
    for (let r = 0; r <= rings; r++) {
      const phi = (r / rings) * Math.PI;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      for (let s = 0; s <= segments; s++) {
        const theta = (s / segments) * Math.PI * 2;
        push(sinP * Math.cos(theta), sinP * Math.sin(theta), cosP,
          s / segments, r / rings);
      }
    }
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < segments; s++) {
        const a = r * row + s;
        const b = a + row;
        idx.push(a, b, a + 1);
        idx.push(a + 1, b, b + 1);
      }
    }
    super("ball", verts, idx);
  }
}
