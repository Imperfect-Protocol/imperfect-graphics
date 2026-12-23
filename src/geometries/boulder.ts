/**
 * The boulder geometry — one low-poly faceted icosahedron, unit-sized
 * and centred at the origin. The flora kernel scales/rotates/distorts it
 * per instance into rocks of different shapes and sizes on rocky peaks.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

export class BoulderGeometry extends Geometry {
  constructor() {
    const verts = new Vertices(["position", "normal", "uv"]);
    const phi = (1.0 + Math.sqrt(5.0)) * 0.5;
    const raw: [number, number, number][] = [
      [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
      [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
      [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ];
    const p = raw.map(([x, y, z]): [number, number, number] => {
      const l = Math.hypot(x, y, z);
      return [x / l, y / l, z / l];
    });
    const faces: [number, number, number][] = [
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    const idx: number[] = [];
    for (const [a, b, c] of faces) {
      let pa = p[a]!, pb = p[b]!, pc = p[c]!;
      const ux = pb[0] - pa[0], uy = pb[1] - pa[1], uz = pb[2] - pa[2];
      const vx = pc[0] - pa[0], vy = pc[1] - pa[1], vz = pc[2] - pa[2];
      let nx = uy * vz - uz * vy;
      let ny = uz * vx - ux * vz;
      let nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const cx = pa[0] + pb[0] + pc[0];
      const cy = pa[1] + pb[1] + pc[1];
      const cz = pa[2] + pb[2] + pc[2];
      if (nx * cx + ny * cy + nz * cz < 0) {
        const tmp = pb; pb = pc; pc = tmp;
        nx = -nx; ny = -ny; nz = -nz;
      }
      const base = verts.length;
      for (const q of [pa, pb, pc]) {
        verts.push(q[0], q[1], q[2], nx, ny, nz, 0.5, 0.5);
      }
      idx.push(base, base + 1, base + 2);
    }
    super("boulder", verts, idx);
  }
}
