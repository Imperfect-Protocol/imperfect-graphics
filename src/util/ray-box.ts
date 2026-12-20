/** Ray–AABB and point–AABB CPU tests. */
import type { Aabb } from "../scene/clump";

/** Ray–AABB slab intersection, or null when the ray misses. The
 *  shadow-field kernel's march uses the WGSL twin of this test. */
export function rayAabb(ox: number, oy: number, oz: number,
                        dx: number, dy: number, dz: number,
                        box: Aabb): number | null {
  let tNear = 0.0;
  let tFar = Infinity;
  const o = [ox, oy, oz];
  const d = [dx, dy, dz];
  for (let axis = 0; axis < 3; axis++) {
    const interval = slabInterval(o[axis], d[axis],
      box.lo[axis], box.hi[axis]);
    if (interval === null) {
      return null;
    }
    tNear = Math.max(tNear, interval[0]);
    tFar = Math.min(tFar, interval[1]);
    if (tNear > tFar) {
      return null;
    }
  }
  return tNear;
}

/** Point–AABB containment. */
export function pointInBox(x: number, y: number, z: number,
                           box: Aabb): boolean {
  return x >= box.lo[0] && x <= box.hi[0]
      && y >= box.lo[1] && y <= box.hi[1]
      && z >= box.lo[2] && z <= box.hi[2];
}

function slabInterval(origin: number, direction: number,
                      lo: number, hi: number): [number, number] | null {
  if (Math.abs(direction) < 1e-12) {
    return origin < lo || origin > hi ? null : [-Infinity, Infinity];
  }
  const inv = 1.0 / direction;
  const t0 = (lo - origin) * inv;
  const t1 = (hi - origin) * inv;
  return t0 > t1 ? [t1, t0] : [t0, t1];
}
