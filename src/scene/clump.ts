/**
 * Clump — a spatial group in the scene graph (LightAndGeometry's
 * Clump, plan §6 — their TODO for bounds is something we finish).
 * A clump owns children (nested clumps) and the geometries planted in
 * its space, and answers for its bounds. The pipeline's renderable
 * clumps (terrain, flora, sky) extend this with their kernel/draw
 * hooks — the graph stays backend-agnostic below that line.
 */
import type { Aabb } from "./aabb";
import type { Geometry } from "./geometry";

export type { Aabb } from "./aabb";

export class Clump {
  readonly children: Clump[] = [];
  protected readonly geometries: Geometry[] = [];

  constructor(readonly name: string,
              protected bounds: Aabb = {
                lo: [-Infinity, -Infinity, -Infinity],
                hi: [Infinity, Infinity, Infinity],
              }) {}

  /** Add a nested clump. */
  add(clump: Clump): void {
    this.children.push(clump);
  }

  /** Plant a geometry in this clump's space. */
  plant(geometry: Geometry): void {
    this.geometries.push(geometry);
  }

  /** The geometries planted here (not recursing — each clump draws
   *  what it owns; the renderer walks the tree). */
  geometriesOf(): readonly Geometry[] {
    return this.geometries;
  }

  /** The clump's bounds (subclasses recompute as their contents move —
   *  the terrain clump's bounds follow the camera). */
  boundsOf(): Aabb {
    return this.bounds;
  }

  /** Union of this box and a child's, for recomputation. */
  protected static union(a: Aabb, b: Aabb): Aabb {
    return {
      lo: Clump.minPoint(a.lo, b.lo),
      hi: Clump.maxPoint(a.hi, b.hi),
    };
  }

  private static minPoint(a: Aabb["lo"], b: Aabb["lo"]):
      [number, number, number] {
    return [
      Math.min(a[0], b[0]),
      Math.min(a[1], b[1]),
      Math.min(a[2], b[2]),
    ];
  }

  private static maxPoint(a: Aabb["hi"], b: Aabb["hi"]):
      [number, number, number] {
    return [
      Math.max(a[0], b[0]),
      Math.max(a[1], b[1]),
      Math.max(a[2], b[2]),
    ];
  }
}
