/**
 * The tree geometry — one instanced cone (the canopy; the trunk hides
 * under it), unit-sized: apex at (0, 0, 1), base circle of radius 1
 * at z = 0. The flora kernel scales it per instance (height h up,
 * radius r out — world Z is up, as everywhere in this codebase).
 * Built programmatically, like every mesh here (plan §6). Side faces
 * carry cylindrical 0..1 UVs; the base cap carries a planar disc UV.
 */
import { Geometry } from "../scene/geometry";
import { Vertices } from "../scene/vertices";

interface ConeMesh {
  readonly vertices: Vertices;
  readonly indices: number[];
}

export class ConeGeometry extends Geometry {
  constructor(segments = 8) {
    const mesh = buildCone(segments);
    super("cone", mesh.vertices, mesh.indices);
  }
}

function buildCone(segments: number): ConeMesh {
  const vertices = new Vertices(["position", "normal", "uv"]);
  const indices: number[] = [];
  appendSideRing(vertices, segments);
  const apex = vertices.length;
  vertices.push(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 1.0);
  appendSideIndices(indices, segments, apex);
  appendBaseCap(vertices, indices, segments);
  return { vertices, indices };
}

function appendSideRing(vertices: Vertices, segments: number): void {
  // side ring: the base verts first (angle = i/segments)
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * 2.0 * Math.PI;
    const c = Math.cos(a);
    const s = Math.sin(a);
    // the cone's side normal (unit): slope 1:1 cone of height = radius
    const nl = 1.0 / Math.SQRT2;
    vertices.push(c, s, 0.0, c * nl, s * nl, nl, i / segments, 0.0);
  }
}

function appendSideIndices(indices: number[], segments: number,
                           apex: number): void {
  for (let i = 0; i < segments; i++) {
    indices.push(i, apex, i + 1);
  }
}

function appendBaseCap(vertices: Vertices, indices: number[],
                       segments: number): void {
  // the base cap (drawn from below — rare, but the spin can look up)
  const capCentre = vertices.length;
  vertices.push(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.5);
  const capRing: number[] = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * 2.0 * Math.PI;
    const c = Math.cos(a);
    const s = Math.sin(a);
    capRing.push(vertices.length);
    vertices.push(c, s, 0.0, 0.0, 0.0, -1.0,
      0.5 + 0.5 * c, 0.5 + 0.5 * s);
  }
  for (let i = 0; i < segments; i++) {
    indices.push(capRing[i], capRing[i + 1], capCentre);
  }
}
