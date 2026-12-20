/** WGSL radiosity-bounce bake kernel. */
import {
  obbIntersectWgsl, WGSL_BAKE_GRID_FUNCTIONS, WGSL_BAKE_OBB_HIT_NORMAL,
  WGSL_BAKE_OBB_STRUCTS,
} from "./bake-common-wgsl";

export const RADIOSITY_WGSL = /* wgsl */ `
struct BakeUniforms {
  sunDir : vec4f,
  mapSize: vec4f,
  grid   : vec4f,
  extent : vec4f,   // meshArea, reflectance, sourceAlbedo, scale
  opts   : vec4f,
  extra  : vec4f,
  sun1   : vec4f,
  sun2   : vec4f,
  sun3   : vec4f,
  sun4   : vec4f,
};
${WGSL_BAKE_OBB_STRUCTS}struct FirstHit {
  hit : bool,
  t : f32,
  q : vec3f,
  n : vec3f,
  terrain : bool,
};

@group(0) @binding(0) var<uniform> u : BakeUniforms;
@group(0) @binding(1) var<storage, read> meshVerts : array<vec4f>;
@group(0) @binding(2) var<storage, read> obbs : ObbList;
@group(0) @binding(3) var directTex : texture_2d<f32>;
@group(0) @binding(4) var prevTex : texture_2d<f32>;
@group(0) @binding(5) var radioOut : texture_storage_2d<r32float, write>;

${WGSL_BAKE_GRID_FUNCTIONS}
${obbIntersectWgsl(false)}
${WGSL_BAKE_OBB_HIT_NORMAL}
fn traceFirst(ro : vec3f, rd : vec3f) -> FirstHit {
  var best = FirstHit(false, 1e9, vec3f(0.0), vec3f(0.0), false);
  let maxDist = u.opts.x;
  let count = obbs.count;
  for (var i = 0u; i < count; i++) {
    let t = obbIntersect(ro, rd, obbs.items[i]);
    if (t > 0.001 && t < best.t && t < maxDist) {
      let q = ro + rd * t;
      best = FirstHit(true, t, q, obbHitNormal(q, obbs.items[i]), false);
    }
  }
  let steps = 32;
  let step = maxDist / f32(steps);
  for (var i = 1; i <= steps; i++) {
    let t = f32(i) * step;
    if (t >= best.t) {
      break;
    }
    let p = ro + rd * t;
    let h = terrainHeight(p.xy);
    if (h > -1e8 && p.z < h - 0.02) {
      let e = 0.75;
      let hx = terrainHeight(p.xy + vec2f(e, 0.0)) - terrainHeight(p.xy - vec2f(e, 0.0));
      let hy = terrainHeight(p.xy + vec2f(0.0, e)) - terrainHeight(p.xy - vec2f(0.0, e));
      let n = normalize(vec3f(-hx / (2.0 * e), -hy / (2.0 * e), 1.0));
      best = FirstHit(true, t, p, n, true);
      break;
    }
  }
  return best;
}

fn sampleMap(tex : texture_2d<f32>, uv : vec2f) -> f32 {
  let dims = vec2f(textureDimensions(tex));
  let p = uv * dims - vec2f(0.5);
  let i = floor(p);
  let f = p - i;
  let maxI = vec2i(dims) - vec2i(1);
  let i0 = clamp(vec2i(i), vec2i(0), maxI);
  let i1 = clamp(vec2i(i) + vec2i(1), vec2i(0), maxI);
  let a = textureLoad(tex, i0, 0).r;
  let b = textureLoad(tex, vec2i(i1.x, i0.y), 0).r;
  let c = textureLoad(tex, vec2i(i0.x, i1.y), 0).r;
  let d = textureLoad(tex, i1, 0).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn radioDirection(s : Surf, L : vec3f) -> vec2f {
  let ro = s.pos + s.nrm * u.sunDir.w;
  let ndl = max(dot(s.nrm, L), 0.0);
  var directLow = 0.0;
  var bounce = 0.0;
  if (ndl > 0.0) {
    let hit = traceFirst(ro, L);
    if (!hit.hit) {
      // lower-resolution copy of the direct shadow light map
      directLow = ndl;
    } else {
      // source texel energy: direct + previous bounce sampled at the
      // hit's ground projection (inside a building footprint the direct
      // map is the lit owner texel, so walls feed fill into their shadow)
      let huv = (hit.q.xy - u.grid.xy) / max(u.grid.zw, vec2f(1e-4));
      var source = 0.0;
      if (huv.x >= 0.0 && huv.y >= 0.0 && huv.x <= 1.0 && huv.y <= 1.0) {
        source = sampleMap(directTex, huv) + sampleMap(prevTex, huv);
      } else {
        source = u.extent.z * max(dot(hit.n, L), 0.0);
      }
      let d = hit.q - s.pos;
      let r = max(length(d), 1e-4);
      let dir = d / r;
      let cosR = max(dot(s.nrm, dir), 0.0);
      let cosS = max(dot(hit.n, -dir), 0.0);
      let areaSource = u.extent.x / max(f32(u32(u.mapSize.x) * u32(u.mapSize.y)), 1.0);
      let geom = cosR * cosS / (3.14159265 * (r * r + 0.05)) * areaSource * u.extent.w;
      let transfer = min(geom, 1.0);
      bounce = clamp(u.extent.y * source * transfer, 0.0, 1.0);
    }
  }
  return vec2f(directLow, bounce);
}

@compute @workgroup_size(8, 8)
fn bakeRadiosity(@builtin(global_invocation_id) gid : vec3u) {
  let w = u32(u.mapSize.x);
  let h = u32(u.mapSize.y);
  if (gid.x >= w || gid.y >= h) {
    return;
  }
  let uv = (vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / vec2f(f32(w), f32(h));
  let s = gridSample(uv);
  let total = radioDirection(s, normalize(u.sunDir.xyz))
    + radioDirection(s, normalize(u.sun1.xyz))
    + radioDirection(s, normalize(u.sun2.xyz))
    + radioDirection(s, normalize(u.sun3.xyz))
    + radioDirection(s, normalize(u.sun4.xyz));
  let directLow = total.x / 5.0;
  let bounce = total.y / 5.0;
  // radiosity map = lower-res direct shadow map + bounce fill
  textureStore(radioOut, vec2i(gid.xy), vec4f(clamp(directLow + bounce, 0.0, 1.0), 0.0, 0.0, 1.0));
}
`;
