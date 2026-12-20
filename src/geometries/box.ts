/**
 * BoxGeometry — the unit cube, the isometric world's building block:
 * one box = one house, hall, market stall. Corners span
 * (-0.5,-0.5,-0.5)..(0.5,0.5,0.5); the box vertex shader scales each
 * instance's footprint and height, the fragment shades by normal·sun.
 * Each face carries 0..1 UVs for material textures.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

type Vec3 = readonly [number, number, number];

interface BoxFace {
  readonly corners: readonly Vec3[];
  readonly normal: Vec3;
}

interface MeshData {
  readonly vertices: Vertices;
  readonly indices: number[];
}

const FACES: readonly BoxFace[] = [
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
    const mesh = buildBox();
    super("box", mesh.vertices, mesh.indices);
  }
}

function buildBox(): MeshData {
  const vertices = new Vertices(["position", "normal", "uv"]);
  const indices: number[] = [];
  FACES.forEach((face, faceIndex) => {
    appendFace(vertices, indices, face, faceIndex);
  });
  return { vertices, indices };
}

function appendFace(vertices: Vertices, indices: number[],
                    face: BoxFace, faceIndex: number): void {
  face.corners.forEach((corner, k) => {
    const uv = FACE_UV[k];
    vertices.push(corner[0], corner[1], corner[2],
      face.normal[0], face.normal[1], face.normal[2],
      uv[0], uv[1]);
  });
  const base = faceIndex * 4;
  indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
}
