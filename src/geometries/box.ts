/**
 * BoxGeometry — the unit cube, the isometric world's building block:
 * one box = one house, hall, market stall. Corners span
 * (-0.5,-0.5,-0.5)..(0.5,0.5,0.5); the box vertex shader scales each
 * instance's footprint and height, the fragment shades by normal·sun.
 * Each face carries 0..1 UVs for material textures.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

const FACES: Array<{ corners: number[][]; normal: number[] }> = [
  { corners: [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]], normal: [1, 0, 0] },
  { corners: [[-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5]], normal: [-1, 0, 0] },
  { corners: [[-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5]], normal: [0, 0, 1] },
  { corners: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]], normal: [0, 0, -1] },
  { corners: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], normal: [0, 1, 0] },
  { corners: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]], normal: [0, 0, -1] },
];

const FACE_UV: ReadonlyArray<readonly [number, number]> = [
  [0, 0], [1, 0], [1, 1], [0, 1],
];

export class BoxGeometry extends Geometry {
  constructor() {
    const verts = new Vertices(["position", "normal", "uv"]);
    const indices: number[] = [];
    FACES.forEach((face, f) => {
      face.corners.forEach((c, k) => {
        const uv = FACE_UV[k];
        verts.push(c[0], c[1], c[2],
          face.normal[0], face.normal[1], face.normal[2],
          uv[0], uv[1]);
      });
      indices.push(f * 4, f * 4 + 1, f * 4 + 2, f * 4, f * 4 + 2, f * 4 + 3);
    });
    super("box", verts, indices);
  }
}
