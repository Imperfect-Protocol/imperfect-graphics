/** Shared WGSL pieces for the direct and radiosity light-map bakes. */

export const WGSL_BAKE_OBB_STRUCTS = `struct Obb {
  center : vec4f,
  half   : vec4f,
  ax     : vec4f,
  ay     : vec4f,
  az     : vec4f,
};
struct ObbList {
  count : u32,
  p0    : u32,
  p1    : u32,
  p2    : u32,
  items : array<Obb>,
};
struct Surf { pos : vec3f, nrm : vec3f };
`;

export const WGSL_BAKE_GRID_FUNCTIONS = `fn gridVertex(ix : i32, iy : i32) -> Surf {
  let cols = i32(u.mapSize.z);
  let rows = i32(u.mapSize.w);
  let cx = clamp(ix, 0, cols);
  let cy = clamp(iy, 0, rows);
  let idx = u32(cy * (cols + 1) + cx) * 2u;
  let p = meshVerts[idx];
  let n = meshVerts[idx + 1u];
  return Surf(p.xyz, n.xyz);
}

fn gridSample(uv : vec2f) -> Surf {
  let cols = f32(u.mapSize.z);
  let rows = f32(u.mapSize.w);
  let g = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(cols, rows);
  let i = vec2i(floor(g));
  let f = g - vec2f(i);
  let a = gridVertex(i.x, i.y);
  let b = gridVertex(i.x + 1, i.y);
  let c = gridVertex(i.x, i.y + 1);
  let d = gridVertex(i.x + 1, i.y + 1);
  let p = mix(mix(a.pos, b.pos, f.x), mix(c.pos, d.pos, f.x), f.y);
  let n = normalize(mix(mix(a.nrm, b.nrm, f.x), mix(c.nrm, d.nrm, f.x), f.y));
  return Surf(p, n);
}

fn terrainHeight(xy : vec2f) -> f32 {
  let uv = (xy - u.grid.xy) / max(u.grid.zw, vec2f(1e-4));
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) {
    return -1e9;
  }
  let cols = f32(u.mapSize.z);
  let rows = f32(u.mapSize.w);
  let g = uv * vec2f(cols, rows);
  let i = vec2i(floor(g));
  let f = g - vec2f(i);
  let a = gridVertex(i.x, i.y).pos.z;
  let b = gridVertex(i.x + 1, i.y).pos.z;
  let c = gridVertex(i.x, i.y + 1).pos.z;
  let d = gridVertex(i.x + 1, i.y + 1).pos.z;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
`;

export const WGSL_BAKE_OBB_HIT_NORMAL = `fn obbHitNormal(q : vec3f, obb : Obb) -> vec3f {
  let rel = q - obb.center.xyz;
  let l = vec3f(dot(rel, obb.ax.xyz), dot(rel, obb.ay.xyz), dot(rel, obb.az.xyz));
  let d = abs(l / max(obb.half.xyz, vec3f(1e-5)));
  if (d.x >= d.y && d.x >= d.z) {
    return obb.ax.xyz * select(-1.0, 1.0, l.x >= 0.0);
  }
  if (d.y >= d.z) {
    return obb.ay.xyz * select(-1.0, 1.0, l.y >= 0.0);
  }
  return obb.az.xyz * select(-1.0, 1.0, l.z >= 0.0);
}
`;

/** Ray–OBB slab test in the box's local frame. The direct bake carries
 *  the explanatory header and inline hit note; the radiosity bake's
 *  copy is the same function without them. */
export function obbIntersectWgsl(withComments: boolean): string {
  const header = withComments
    ? `// Ray–OBB slab test in the box's local frame. Every OBB occludes,
// including the owner's own parts, so ground at building contact is
// shadowed instead of leaving a bright detached gap.
`
    : "";
  const inside = withComments
    ? "                 // origin inside: treat as immediate hit"
    : "";
  return `${header}fn obbIntersect(ro : vec3f, rd : vec3f, obb : Obb) -> f32 {
  let rel = ro - obb.center.xyz;
  let l = vec3f(dot(rel, obb.ax.xyz), dot(rel, obb.ay.xyz), dot(rel, obb.az.xyz));
  let d = vec3f(dot(rd, obb.ax.xyz), dot(rd, obb.ay.xyz), dot(rd, obb.az.xyz));
  var tmin = 0.0;
  var tmax = 1e9;
  for (var a = 0; a < 3; a++) {
    let o = l[a];
    let dir = d[a];
    let h = obb.half[a];
    if (abs(dir) < 1e-8) {
      if (o < -h || o > h) {
        return -1.0;
      }
    } else {
      var t1 = (-h - o) / dir;
      var t2 = (h - o) / dir;
      if (t1 > t2) {
        let tmp = t1; t1 = t2; t2 = tmp;
      }
      tmin = max(tmin, t1);
      tmax = min(tmax, t2);
      if (tmin > tmax) {
        return -1.0;
      }
    }
  }
  if (tmax < 0.001) {
    return -1.0;
  }
  if (tmin < 0.001) {
    return 0.001;${inside}
  }
  return tmin;
}
`;
}
