/**
 * GableGeometry — the unit ridge roof: a prism spanning x ∈ [-0.5, 0.5],
 * y ∈ [-0.5, 0.5], with eaves at z = 0 and the ridge at z = 1 along the
 * x axis. The structure clump scales it per house (and swaps x/y for a
 * ridge along y), shading every face by its own outward normal.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

export class GableGeometry extends Geometry {
  constructor() {
    const verts = new Vertices(["position", "normal", "uv"]);
    const indices: number[] = [];
    const quad = (a: number[], b: number[], c: number[], d: number[],
                  n: number[], uvs: number[][]): void => {
      const base = verts.length;
      for (const [point, uv] of [[a, uvs[0]], [b, uvs[1]],
        [c, uvs[2]], [d, uvs[3]]] as const) {
        verts.push(point[0]!, point[1]!, point[2]!,
          n[0]!, n[1]!, n[2]!, uv![0]!, uv![1]!);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    };
    const tri = (a: number[], b: number[], c: number[], n: number[]): void => {
      const base = verts.length;
      for (const point of [a, b, c]) {
        verts.push(point[0]!, point[1]!, point[2]!,
          n[0]!, n[1]!, n[2]!, 0.5, 0.5);
      }
      indices.push(base, base + 1, base + 2);
    };
    const n1 = 1.0 / Math.sqrt(5.0);
    // Roof slopes: z = 1 + 2y on the -y side, z = 1 - 2y on +y side.
    const s = 2.0 / Math.sqrt(5.0);
    quad([-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0, 1], [-0.5, 0, 1],
      [0, -s, n1], [[0, 0], [1, 0], [1, 1], [0, 1]]);
    quad([0.5, 0.5, 0], [-0.5, 0.5, 0], [-0.5, 0, 1], [0.5, 0, 1],
      [0, s, n1], [[0, 0], [1, 0], [1, 1], [0, 1]]);
    // Gable ends at x = ±0.5.
    tri([-0.5, 0.5, 0], [-0.5, -0.5, 0], [-0.5, 0, 1], [-1, 0, 0]);
    tri([0.5, -0.5, 0], [0.5, 0.5, 0], [0.5, 0, 1], [1, 0, 0]);
    // Underside (rarely seen, closes the mesh).
    quad([-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0],
      [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]]);
    super("gable", verts, indices);
  }
}
