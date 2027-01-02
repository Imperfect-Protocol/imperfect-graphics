/**
 * Unit tapered branch/trunk segment along +Z: base radius 1 at z = 0
 * with a root flare, four rings and eight sides so near-field tree
 * branches read as solid wood rather than thin sticks. Open ends are
 * hidden by the parent branch and the leaf cones.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

export class BranchGeometry extends Geometry {
  constructor(segments = 8) {
    const verts = new Vertices(["position", "normal", "uv"]);
    const push = (x: number, y: number, z: number,
                   nx: number, ny: number, nz: number,
                   u: number, v: number): void =>
      verts.push(x, y, z, nx, ny, nz, u, v);
    const idx: number[] = [];
    const rings: readonly (readonly [number, number])[] = [
      [0.0, 1.0], [0.12, 0.95], [0.55, 0.72], [1.0, 0.42],
    ];
    const firstOfRing: number[] = [];
    for (let j = 0; j < rings.length; j++) {
      const ring = rings[j]!;
      const prev = rings[Math.max(0, j - 1)]!;
      const next = rings[Math.min(rings.length - 1, j + 1)]!;
      const dz = Math.max(1e-4, next[0] - prev[0]);
      const slope = -(next[1] - prev[1]) / dz;
      const nl = 1 / Math.hypot(1, slope);
      firstOfRing.push(verts.length);
      for (let i = 0; i <= segments; i++) {
        const a = (i / segments) * Math.PI * 2;
        const c = Math.cos(a);
        const s = Math.sin(a);
        push(c * ring[1], s * ring[1], ring[0],
          c * nl, s * nl, slope * nl, i / segments, ring[0]);
      }
    }
    for (let j = 0; j < rings.length - 1; j++) {
      const base = firstOfRing[j]!;
      const top = firstOfRing[j + 1]!;
      for (let i = 0; i < segments; i++) {
        idx.push(base + i, top + i, base + i + 1);
        idx.push(base + i + 1, top + i, top + i + 1);
      }
    }
    super("branch", verts, idx);
  }
}
