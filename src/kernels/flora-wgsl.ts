/** FloraClump's WGSL: tree generation kernel and instanced cone draw. */
import { FAR_HALF } from "./terrain-shape";
import { TREE_MAX } from "./flora-shape";

export const WGSL_FLORA_GEN = /* wgsl */ `
struct Tree { x: f32, y: f32, z: f32, h: f32,
              r: f32, shade: f32, kind: f32, pad: f32 };
struct GenConsts { region : f32, lattice : f32, pad0 : u32, pad1 : u32 };
@group(1) @binding(0) var<storage, read_write> trees : array<Tree>;
@group(1) @binding(1) var<storage, read_write> treeCount : atomic<u32>;
@group(1) @binding(2) var<storage, read> consts : GenConsts;
const TREE_MAX : u32 = ${TREE_MAX};

// the tree density per biome (land.ts TREE_DENSITY):
// forest .85, grass .02, dry .008, rocky and water bare
const TREE_DENSITY = array<f32, 5>(0.02, 0.008, 0.0, 0.85, 0.0);

fn biomeAt(p : vec2f) -> u32 {
  let bx = i32(floor(p.x / TEXEL)) & (TEX - 1);
  let by = i32(floor(p.y / TEXEL)) & (TEX - 1);
  return textureLoad(biomeTex, vec2<i32>(bx, by), 0).r;
}

// nothing plants on the airfield's clear zone or the roads (land.ts
// Flora.excluded — the same numbers)
fn excluded(x : f32, y : f32) -> bool {
  if (x > -360.0 && x < 1560.0 && abs(y) < 125.0) {
    return true;
  }
  let d = roadDistances(vec2f(x, y));
  return abs(d.x) < 13.0 || abs(d.y) < 13.0;
}

@compute @workgroup_size(8, 8)
fn floraGen(@builtin(global_invocation_id) gid : vec3u) {
  let lx = i32(floor((frame.camPos.x - consts.region) / consts.lattice))
           + i32(gid.x);
  let ly = i32(floor((frame.camPos.y - consts.region) / consts.lattice))
           + i32(gid.y);
  // the cell's centre picks the biome, exactly as the CPU lattice does
  let centre = vec2f((f32(lx) + 0.5) * consts.lattice,
                     (f32(ly) + 0.5) * consts.lattice);
  let biome = biomeAt(centre);
  if (hash01v(lx, ly, 1) >= TREE_DENSITY[biome]) {
    return;
  }
  let x = (f32(lx) + 0.15 + 0.7 * hash01v(lx, ly, 2)) * consts.lattice;
  let y = (f32(ly) + 0.15 + 0.7 * hash01v(lx, ly, 3)) * consts.lattice;
  let x0 = frame.camPos.x - consts.region;
  let x1 = frame.camPos.x + consts.region;
  let y0 = frame.camPos.y - consts.region;
  let y1 = frame.camPos.y + consts.region;
  if (x < x0 || x > x1 || y < y0 || y > y1 || excluded(x, y)) {
    return;
  }
  if (biomeAt(vec2f(x, y)) == 4u) {
    return;                                // never a tree in the water
  }
  let slot = atomicAdd(&treeCount, 1u);
  if (slot >= TREE_MAX) {
    return;                                // the region overflowed
  }
  let conifer = hash01v(lx, ly, 6) < 0.45;
  trees[slot] = Tree(
    x, y,
    heightAt(vec2f(x, y)),
    7.0 + 4.0 * hash01v(lx, ly, 4),
    3.0 + 1.5 * hash01v(lx, ly, 5),
    hash01v(lx, ly, 7),
    select(0.0, 1.0, conifer),
    0.0);
}
`;

export const WGSL_FLORA_DRAW = /* wgsl */ `
struct TreeVOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
  @location(1) normal : vec3f,
  @location(2) shade : f32,
};
@group(1) @binding(0) var<storage, read> flags : array<u32>;

@vertex
fn treeVs(@location(0) p : vec3f,
          @location(1) n : vec3f,
          @location(2) a : vec4f,   // x, y, z, h
          @location(3) b : vec4f,   // r, shade, kind, pad
          @builtin(instance_index) ii : u32) -> TreeVOut {
  var out : TreeVOut;
  if (flags[ii] == 0u) {
    out.pos = vec4f(0.0, 0.0, 0.5, 1.0);
    out.world = vec3f(0.0);
    out.normal = vec3f(0.0, 0.0, 1.0);
    out.shade = 0.0;
    return out;
  }
  // the two habits: conifers narrow and tall, round canopies wide
  // and squashed — the instance's own dice (land.ts's kinds)
  let conifer = b.z >= 0.5;
  let sr = select(b.x * 1.35, b.x * 0.85, conifer);
  let sh = select(a.w * 0.7, a.w, conifer);
  out.world = a.xyz + vec3f(p.x * sr, p.y * sr, p.z * sh);
  out.normal = n;
  out.shade = b.y;
  out.pos = frame.viewProj * vec4f(out.world, 1.0);
  return out;
}

@fragment
fn treeFs(v : TreeVOut) -> @location(0) vec4f {
  let t = distance(v.world, frame.camPos.xyz);
  // the canopy: two greens mixed by the instance's hash
  var col = mix(vec3f(0.10, 0.17, 0.07), vec3f(0.15, 0.26, 0.10),
                v.shade);
  // VARIATION from the noise texture — every canopy its own mottle
  let n = textureSample(noiseTex, noiseSamp, v.world.xy / 512.0);
  col *= 0.80 + 0.40 * n.x;
  // the one sun's lambert, flat-shaded per cone facet
  let ndl = max(0.0, dot(normalize(v.normal), frame.sunDir.xyz));
  col *= 0.55 + 0.45 * ndl;
  // the mood's ambient: the forest dims with the hour, like its ground
  col *= frame.sunTint.w;
  // THE HOUR'S GRADE: the forest wears its ground's colour filter
  col *= gradeFilter(frame.grade.w);
  // the same haze law as the terrain: the forest melts with its ground
  if (frame.features.x > 0.5) {
    let mixF = clamp((t - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    col = mix(col, frame.fog.xyz / 255.0, mixF);
  }
  // THE PILOT'S IRIS: the forest dims with its ground
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;
