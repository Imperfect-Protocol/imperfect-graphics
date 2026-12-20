/** CPU frustum-plane extraction and sphere culling tests. */

type Plane = [number, number, number, number];
type Vec4 = readonly [number, number, number, number];

/** One view-projection matrix (column-major, as the Frame uniform
 *  carries it) unrolled into six frustum planes, each [x, y, z, w]
 *  with the plane's normal pointing INWARD (inside: dot ≥ 0) and
 *  normalized so the w term is a true distance (required by
 *  sphereCulled). */
export function frustumPlanes(vp: ArrayLike<number>): Plane[] {
  // row r of M from column-major storage: m[r], m[4+r], m[8+r], m[12+r]
  const r0 = row(vp, 0);
  const r1 = row(vp, 1);
  const r2 = row(vp, 2);
  const r3 = row(vp, 3);
  // WebGPU clip depth is [0, w]: near plane is row2 >= 0, far is w - z >= 0.
  const raw: Vec4[] = [
    add(r3, r0), sub(r3, r0), add(r3, r1), sub(r3, r1), r2, sub(r3, r2),
  ];
  return raw.map(normalizePlane);
}

/** Whether a sphere (centre + radius) is wholly outside the frustum —
 *  the tile-index kernel's per-instance test, in CPU form for tests. */
export function sphereCulled(planes: readonly (readonly number[])[],
                              cx: number, cy: number, cz: number,
                              radius: number): boolean {
  for (const p of planes) {
    if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -radius) {
      return true;                       // behind one plane entirely
    }
  }
  return false;
}

function row(vp: ArrayLike<number>, r: number): Plane {
  return [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
}

function add(a: Vec4, b: Vec4): Plane {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
}

function sub(a: Vec4, b: Vec4): Plane {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
}

function normalizePlane([x, y, z, w]: Vec4): Plane {
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len, w / len];
}
