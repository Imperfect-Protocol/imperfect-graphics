/** WGSL direct-light-map bake kernel. */
import {
  obbIntersectWgsl, WGSL_BAKE_GRID_FUNCTIONS, WGSL_BAKE_OBB_HIT_NORMAL,
  WGSL_BAKE_OBB_STRUCTS,
} from "./bake-common-wgsl";

export const BAKE_WGSL = /* wgsl */ `
struct BakeUniforms {
  sunDir : vec4f,   // xyz = unit toward sun, w = bias
  mapSize: vec4f,   // map width, map height, mesh cols, mesh rows
  grid   : vec4f,   // originX, originY, sizeX, sizeY
  extent : vec4f,   // meshArea, reflectance, sourceAlbedo, scale
  opts   : vec4f,   // maxDistance, unused, unused, unused
  extra  : vec4f,
  sun1   : vec4f,
  sun2   : vec4f,
  sun3   : vec4f,
  sun4   : vec4f,
};
${WGSL_BAKE_OBB_STRUCTS}
@group(0) @binding(0) var<uniform> u : BakeUniforms;
@group(0) @binding(1) var<storage, read> meshVerts : array<vec4f>;
@group(0) @binding(2) var<storage, read> obbs : ObbList;

${WGSL_BAKE_GRID_FUNCTIONS}
${obbIntersectWgsl(true)}
${WGSL_BAKE_OBB_HIT_NORMAL}
fn terrainOccluded(ro : vec3f, rd : vec3f) -> bool {
  let maxDist = u.opts.x;
  let steps = 24;
  let step = maxDist / f32(steps);
  for (var i = 1; i <= steps; i++) {
    let t = f32(i) * step;
    let p = ro + rd * t;
    let h = terrainHeight(p.xy);
    if (h > -1e8 && p.z < h - 0.02) {
      return true;
    }
  }
  return false;
}

fn blocked(ro : vec3f, rd : vec3f) -> bool {
  let maxDist = u.opts.x;
  let count = obbs.count;
  for (var i = 0u; i < count; i++) {
    let t = obbIntersect(ro, rd, obbs.items[i]);
    if (t > 0.0 && t < maxDist) {
      return true;
    }
  }
  return terrainOccluded(ro, rd);
}

fn directDirection(s : Surf, L : vec3f) -> f32 {
  let ndl = max(dot(s.nrm, L), 0.0);
  if (ndl <= 0.0) {
    return 0.0;
  }
  let ro = s.pos + s.nrm * u.sunDir.w;
  if (blocked(ro, L)) {
    return 0.0;
  }
  return ndl;
}

@group(0) @binding(3) var directOut : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn bakeDirect(@builtin(global_invocation_id) gid : vec3u) {
  let w = u32(u.mapSize.x);
  let h = u32(u.mapSize.y);
  if (gid.x >= w || gid.y >= h) {
    return;
  }
  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let s = gridSample(uv);
  let acc = directDirection(s, normalize(u.sunDir.xyz))
    + directDirection(s, normalize(u.sun1.xyz))
    + directDirection(s, normalize(u.sun2.xyz))
    + directDirection(s, normalize(u.sun3.xyz))
    + directDirection(s, normalize(u.sun4.xyz));
  textureStore(directOut, vec2i(gid.xy), vec4f(acc / 5.0, 0.0, 0.0, 1.0));
}
`;
