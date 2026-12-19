/**
 * LightMapBaker — GPU directional light map + radiosity bounce map.
 *
 * Direct bake (G2): one compute thread per texel. A regular mesh grid
 * maps UV → surface point/normal by bilinear interpolation, a ray is
 * cast toward the directional sun, and occluders are tested with
 * ray–OBB slab tests plus a terrain-heightfield ray march for
 * self-occlusion. Writes `Ld = V · max(0, N·L)` to an r32float storage
 * texture. Submitted once on demand; the returned texture is locked and
 * reused as a shader binding until the next bake.
 *
 * Radiosity bake (G3): a lower-res second map that also carries a
 * lower-resolution copy of the direct shadow ray trace (visibility ·
 * N·L) to add light. For each shadowed texel the ray toward the light
 * finds the first occluder hit q; bounce energy is transferred with
 *   E = B_s · cos_s · cos_r / (π (r² + ε)) · A_s
 *   B_r = ρ_r · E
 * using both cosines, source area A_s = meshArea / (W·H), reflectance
 * and an energy-conservation clamp. Jacobi ping-pong passes read the
 * previous map and write the next; pass 1 gathers from directly-lit
 * sources, later passes from the previous bounce too.
 */
import type { GpuDevice } from "../core/gpu-device";
import { BakeQueue } from "../core/bake-queue";
import { GpuBuffer } from "../core/kernel-queue";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline, WgpuTexture,
  WgpuTextureView, WgpuSampler,
} from "../types";
import { BUF, STAGE, TEXU } from "../types";

/** A regular UV-grid mesh covering the light map's parameterization.
 *  `vertices` holds (cols+1)×(rows+1) records of 6 floats:
 *  position xyz + normal xyz. UV of vertex (i,j) is (i/cols, j/rows). */
export interface LightMapMesh {
  cols: number;
  rows: number;
  vertices: Float32Array;
  originX: number;
  originY: number;
  sizeX: number;
  sizeY: number;
  /** Total surface area of the mesh (used for source texel area A_s). */
  area: number;
}

/** An oriented box occluder. `axes` are the local x/y/z unit axes in
 *  world space; omit for an axis-aligned box. */
export interface LightMapObb {
  center: readonly [number, number, number];
  half: readonly [number, number, number];
  axes?: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ];
  /** Optional owner footprint [minX, minY, maxX, maxY] (kept for OBB
   *  metadata; all parts occlude receivers, including the owner). */
  footprint?: readonly [number, number, number, number];
}

export interface LightMapBakeInput {
  mesh: LightMapMesh;
  occluders?: readonly LightMapObb[];
  /** Unit vector pointing TOWARD the sun. */
  sunDir: readonly [number, number, number];
  /** Optional jittered sun directions for soft shadows (up to 5). Missing
   *  entries fall back to sunDir. */
  sunDirs?: readonly (readonly [number, number, number])[];
  /** Map width/height in texels (square); default 480 direct. */
  resolution?: number;
  /** Surface offset along the normal, default 0.03. */
  bias?: number;
  /** Maximum occlusion distance in world units, default 40. */
  maxDistance?: number;
}

export interface RadiosityBakeInput extends LightMapBakeInput {
  /** The direct map to gather directly-lit energy from. */
  direct: LightMapTexture;
  /** Jacobi passes; default 3. */
  passes?: number;
  /** Receiver reflectance ρ_r (< 1), default 0.35. */
  reflectance?: number;
  /** Analytic source albedo for OBB hits, default 0.7. */
  sourceAlbedo?: number;
  /** Overall transfer scale, default 1.0. */
  scale?: number;
}

/** Light maps keep a 3-level mip chain (full, half, quarter). */
export const LIGHT_MAP_MIP_LEVELS = 3;

const SMOOTH7_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<r32float, write>;

// 7×7 log-normal ring kernel: radial weights follow a log-normal
// distribution peaking around a ring of radius 3.
fn ringWeight(dx : i32, dy : i32) -> f32 {
  let r = sqrt(f32(dx * dx + dy * dy));
  if (r < 1.5 || r > 3.5) { return 0.0; }
  let lr = log(max(r, 0.001));
  let d = lr - log(3.0);
  return exp(-(d * d) / (2.0 * 0.30 * 0.30));
}

@compute @workgroup_size(8, 8)
fn smooth7(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let srcDims = vec2i(textureDimensions(srcTex));
  let maxI = srcDims - vec2i(1);
  let center = vec2i(gid.xy);
  var sum = 0.0;
  var total = 0.0;
  for (var dy = -3; dy <= 3; dy++) {
    for (var dx = -3; dx <= 3; dx++) {
      let w = ringWeight(dx, dy);
      if (w > 0.0) {
        let c = clamp(center + vec2i(dx, dy), vec2i(0), maxI);
        sum += textureLoad(srcTex, c, 0).r * w;
        total += w;
      }
    }
  }
  textureStore(dstTex, center, vec4f(sum / max(total, 1.0), 0.0, 0.0, 1.0));
}
`;

const LIGHT_MIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), 0).r;
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), 0).r;
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), 0).r;
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), 0).r;
  let avg = (c00 + c10 + c01 + c11) * 0.25;
  textureStore(dstTex, vec2i(gid.xy), vec4f(avg, 0.0, 0.0, 1.0));
}
`;

/** A baked r32float light map: GPU texture + view + size. */
export class LightMapTexture {
  constructor(
    readonly width: number,
    readonly height: number,
    readonly format: string,
    readonly raw: WgpuTexture,
    readonly view: WgpuTextureView,
    readonly sampler: WgpuSampler | null = null,
  ) {}

  dispose(): void {
    this.raw.destroy();
  }
}

const BAKE_WGSL = /* wgsl */ `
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
struct Obb {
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

@group(0) @binding(0) var<uniform> u : BakeUniforms;
@group(0) @binding(1) var<storage, read> meshVerts : array<vec4f>;
@group(0) @binding(2) var<storage, read> obbs : ObbList;

fn gridVertex(ix : i32, iy : i32) -> Surf {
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

// Ray–OBB slab test in the box's local frame. Every OBB occludes,
// including the owner's own parts, so ground at building contact is
// shadowed instead of leaving a bright detached gap.
fn obbIntersect(ro : vec3f, rd : vec3f, obb : Obb) -> f32 {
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
    return 0.001;                 // origin inside: treat as immediate hit
  }
  return tmin;
}

fn obbHitNormal(q : vec3f, obb : Obb) -> vec3f {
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

const RADIOSITY_WGSL = /* wgsl */ `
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
struct Obb {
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
struct FirstHit {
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

fn gridVertex(ix : i32, iy : i32) -> Surf {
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

fn obbIntersect(ro : vec3f, rd : vec3f, obb : Obb) -> f32 {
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
    return 0.001;
  }
  return tmin;
}

fn obbHitNormal(q : vec3f, obb : Obb) -> vec3f {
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

const CLEAR_WGSL = /* wgsl */ `
@group(0) @binding(0) var clearOut : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn clearMap(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(clearOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  textureStore(clearOut, vec2i(gid.xy), vec4f(0.0));
}
`;

interface PreparedBake {
  uniform: GpuBuffer;
  mesh: GpuBuffer;
  obbs: GpuBuffer;
  obbCount: number;
  meshCols: number;
  meshRows: number;
}

export class LightMapBaker {
  private readonly bakeQueue: BakeQueue;
  private readonly directLayout: WgpuBindGroupLayout;
  private readonly radioLayout: WgpuBindGroupLayout;
  private readonly clearLayout: WgpuBindGroupLayout;
  private readonly directPipeline: WgpuComputePipeline;
  private readonly radioPipeline: WgpuComputePipeline;
  private readonly clearPipeline: WgpuComputePipeline;
  private readonly mipLayout: WgpuBindGroupLayout;
  private readonly mipPipeline: WgpuComputePipeline;
  private readonly smoothPipeline: WgpuComputePipeline;

  constructor(private readonly gpu: GpuDevice) {
    const dev = gpu.device;
    this.bakeQueue = new BakeQueue(gpu);
    this.directLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
    this.radioLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 4, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 5, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
    this.clearLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
    this.directPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.directLayout] }),
      compute: {
        module: dev.createShaderModule({ code: BAKE_WGSL }),
        entryPoint: "bakeDirect",
      },
    });
    this.radioPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.radioLayout] }),
      compute: {
        module: dev.createShaderModule({ code: RADIOSITY_WGSL }),
        entryPoint: "bakeRadiosity",
      },
    });
    this.clearPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.clearLayout] }),
      compute: {
        module: dev.createShaderModule({ code: CLEAR_WGSL }),
        entryPoint: "clearMap",
      },
    });
    this.mipLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 1, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
    this.mipPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.mipLayout] }),
      compute: {
        module: dev.createShaderModule({ code: LIGHT_MIP_WGSL }),
        entryPoint: "mipgen",
      },
    });
    this.smoothPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.mipLayout] }),
      compute: {
        module: dev.createShaderModule({ code: SMOOTH7_WGSL }),
        entryPoint: "smooth7",
      },
    });
  }

  /** Encode a 7×7 log-normal ring-kernel smoothing pass into a fresh mip-chained map. */
  private encodeSmooth7(encoder: ReturnType<GpuDevice["device"]["createCommandEncoder"]>,
                        raw: WgpuTexture, width: number, height: number): WgpuTexture {
    const dev = this.gpu.device;
    const out = dev.createTexture({
      size: { width, height },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.STORAGE_BINDING | TEXU.COPY_SRC,
      mipLevelCount: LIGHT_MAP_MIP_LEVELS,
    });
    const srcView = raw.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const dstView = out.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const group = dev.createBindGroup({
      layout: this.mipLayout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.smoothPipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    pass.end();
    this.encodeMips(encoder, out, width, height);
    return out;
  }

  /** Encode the 2×2 box-filter mip chain for a baked light map. */
  private encodeMips(encoder: ReturnType<GpuDevice["device"]["createCommandEncoder"]>,
                     raw: WgpuTexture, width: number, height: number): void {
    const dev = this.gpu.device;
    for (let level = 1; level < LIGHT_MAP_MIP_LEVELS; level++) {
      const w = Math.max(1, width >> level);
      const h = Math.max(1, height >> level);
      const srcView = raw.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
      const dstView = raw.createView({ baseMipLevel: level, mipLevelCount: 1 });
      const group = dev.createBindGroup({
        layout: this.mipLayout,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: dstView },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.mipPipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
      pass.end();
    }
  }

  /** Bake the direct directional light map (r32float, on demand). */
  bakeDirect(input: LightMapBakeInput): LightMapTexture {
    const resolution = Math.max(1, Math.floor(input.resolution ?? 480));
    const width = resolution;
    const height = resolution;
    const prepared = this.prepare(input, width, height, 0.35, 0.7, 1.0);
    const tex = this.gpu.device.createTexture({
      size: { width, height },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.STORAGE_BINDING | TEXU.COPY_SRC,
      mipLevelCount: LIGHT_MAP_MIP_LEVELS,
    });
    const storageView = tex.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const group: WgpuBindGroup = this.gpu.device.createBindGroup({
      layout: this.directLayout,
      entries: [
        { binding: 0, resource: { buffer: prepared.uniform.raw } },
        { binding: 1, resource: { buffer: prepared.mesh.raw } },
        { binding: 2, resource: { buffer: prepared.obbs.raw } },
        { binding: 3, resource: storageView },
      ],
    });
    let smoothTex: WgpuTexture | null = null;
    this.bakeQueue.run((encoder) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.directPipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      pass.end();
      smoothTex = this.encodeSmooth7(encoder, tex, width, height);
    });
    tex.destroy();
    const out = smoothTex!;
    return new LightMapTexture(width, height, "r32float", out, out.createView());
  }

  /** Bake the lower-res radiosity bounce map with Jacobi ping-pong
   *  passes (default resolution 48, passes 3). */
  bakeRadiosity(input: RadiosityBakeInput): LightMapTexture {
    const resolution = Math.max(1, Math.floor(input.resolution ?? 48));
    const width = resolution;
    const height = resolution;
    const passes = Math.max(0, Math.floor(input.passes ?? 3));
    const prepared = this.prepare(input, width, height,
      input.reflectance ?? 0.35, input.sourceAlbedo ?? 0.7, input.scale ?? 1.0);
    const makeTarget = (): { tex: WgpuTexture; view: WgpuTextureView; full: WgpuTextureView } => {
      const tex = this.gpu.device.createTexture({
        size: { width, height },
        format: "r32float",
        usage: TEXU.TEXTURE_BINDING | TEXU.STORAGE_BINDING | TEXU.COPY_SRC,
        mipLevelCount: LIGHT_MAP_MIP_LEVELS,
      });
      return {
        tex,
        view: tex.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
        full: tex.createView(),
      };
    };
    const a = makeTarget();
    const b = makeTarget();
    let read = a;
    let write = b;
    const clearGroup = this.gpu.device.createBindGroup({
      layout: this.clearLayout,
      entries: [{ binding: 0, resource: read.view }],
    });
    const radioGroups = new Map<WgpuTextureView, WgpuBindGroup>();
    const groupFor = (prev: WgpuTextureView,
                      out: WgpuTextureView): WgpuBindGroup => {
      const key = out;
      const cached = radioGroups.get(key);
      if (cached !== undefined) return cached;
      const group = this.gpu.device.createBindGroup({
        layout: this.radioLayout,
        entries: [
          { binding: 0, resource: { buffer: prepared.uniform.raw } },
          { binding: 1, resource: { buffer: prepared.mesh.raw } },
          { binding: 2, resource: { buffer: prepared.obbs.raw } },
          { binding: 3, resource: input.direct.view },
          { binding: 4, resource: prev },
          { binding: 5, resource: out },
        ],
      });
      radioGroups.set(key, group);
      return group;
    };
    let smoothTex: WgpuTexture | null = null;
    this.bakeQueue.run((encoder) => {
      // zero the initial read map
      const clearPass = encoder.beginComputePass();
      clearPass.setPipeline(this.clearPipeline);
      clearPass.setBindGroup(0, clearGroup);
      clearPass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      clearPass.end();
      for (let p = 0; p < passes; p++) {
        const group = groupFor(read.view, write.view);
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.radioPipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        pass.end();
        const tmp = read;
        read = write;
        write = tmp;
      }
      smoothTex = this.encodeSmooth7(encoder, read.tex, width, height);
    });
    a.tex.destroy();
    b.tex.destroy();
    const out = smoothTex!;
    return new LightMapTexture(width, height, "r32float", out, out.createView());
  }

  /** Upload the mesh/OBB/uniform resources shared by both kernels. */
  private prepare(input: LightMapBakeInput, mapW: number, mapH: number,
                  reflectance: number, sourceAlbedo: number,
                  scale: number): PreparedBake {
    const mesh = input.mesh;
    const cols = mesh.cols;
    const rows = mesh.rows;
    const vertCount = (cols + 1) * (rows + 1);
    const packed = new Float32Array(vertCount * 8);
    for (let i = 0; i < vertCount; i++) {
      const o = i * 6;
      const d = i * 8;
      packed[d] = mesh.vertices[o];
      packed[d + 1] = mesh.vertices[o + 1];
      packed[d + 2] = mesh.vertices[o + 2];
      packed[d + 3] = 0;
      packed[d + 4] = mesh.vertices[o + 3];
      packed[d + 5] = mesh.vertices[o + 4];
      packed[d + 6] = mesh.vertices[o + 5];
      packed[d + 7] = 0;
    }
    const meshBuf = GpuBuffer.seeded(this.gpu, packed, BUF.STORAGE);

    const occ = input.occluders ?? [];
    // A runtime-sized array binding needs room for at least one element
    // even when the list is empty (16B header + 80B Obb = 96B minimum).
    const obbSlots = Math.max(1, occ.length);
    const obbBytes = new ArrayBuffer(16 + obbSlots * 80);
    const header = new Uint32Array(obbBytes, 0, 4);
    header[0] = occ.length;
    const obbFloats = new Float32Array(obbBytes, 16, obbSlots * 20);
    occ.forEach((obb, i) => {
      const o = i * 20;
      const axes = obb.axes ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      let footprint = obb.footprint;
      if (footprint === undefined) {
        const ex = Math.abs(axes[0][0]) * obb.half[0]
          + Math.abs(axes[1][0]) * obb.half[1]
          + Math.abs(axes[2][0]) * obb.half[2];
        const ey = Math.abs(axes[0][1]) * obb.half[0]
          + Math.abs(axes[1][1]) * obb.half[1]
          + Math.abs(axes[2][1]) * obb.half[2];
        footprint = [
          obb.center[0] - ex, obb.center[1] - ey,
          obb.center[0] + ex, obb.center[1] + ey,
        ];
      }
      obbFloats[o] = obb.center[0];
      obbFloats[o + 1] = obb.center[1];
      obbFloats[o + 2] = obb.center[2];
      obbFloats[o + 3] = footprint[0];
      obbFloats[o + 4] = obb.half[0];
      obbFloats[o + 5] = obb.half[1];
      obbFloats[o + 6] = obb.half[2];
      obbFloats[o + 7] = footprint[1];
      for (let a = 0; a < 3; a++) {
        const base = o + 8 + a * 4;
        obbFloats[base] = axes[a][0];
        obbFloats[base + 1] = axes[a][1];
        obbFloats[base + 2] = axes[a][2];
        obbFloats[base + 3] = a === 0 ? footprint[2]
          : a === 1 ? footprint[3] : 0;
      }
    });
    const obbBuf = GpuBuffer.seeded(this.gpu, new Uint8Array(obbBytes), BUF.STORAGE);

    const sun = input.sunDir;
    const len = Math.hypot(sun[0], sun[1], sun[2]) || 1;
    const uniforms = new Float32Array(40);
    uniforms[0] = sun[0] / len;
    uniforms[1] = sun[1] / len;
    uniforms[2] = sun[2] / len;
    uniforms[3] = input.bias ?? 0.03;
    uniforms[4] = mapW;
    uniforms[5] = mapH;
    uniforms[6] = cols;
    uniforms[7] = rows;
    uniforms[8] = mesh.originX;
    uniforms[9] = mesh.originY;
    uniforms[10] = mesh.sizeX;
    uniforms[11] = mesh.sizeY;
    uniforms[12] = mesh.area;
    uniforms[13] = reflectance;
    uniforms[14] = sourceAlbedo;
    uniforms[15] = scale;
    uniforms[16] = input.maxDistance ?? 40;
    const sunDirs = input.sunDirs && input.sunDirs.length > 0 ? input.sunDirs : [sun];
    for (let i = 1; i < 5; i++) {
      const d = sunDirs[Math.min(i, sunDirs.length - 1)];
      const dl = Math.hypot(d[0], d[1], d[2]) || 1;
      const o = 20 + i * 4;
      uniforms[o] = d[0] / dl;
      uniforms[o + 1] = d[1] / dl;
      uniforms[o + 2] = d[2] / dl;
    }
    const uniformBuf = GpuBuffer.seeded(this.gpu, uniforms, BUF.UNIFORM);
    return {
      uniform: uniformBuf,
      mesh: meshBuf,
      obbs: obbBuf,
      obbCount: occ.length,
      meshCols: cols,
      meshRows: rows,
    };
  }
}
