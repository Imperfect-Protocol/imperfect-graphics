/** TerrainClump's WGSL: quad generation kernel and terrain draw shaders. */
import { FAR_HALF } from "./terrain-shape";

export const WGSL_TERRAIN_GEN = /* wgsl */ `
struct Quad { x: f32, y: f32, size: f32, pad: f32 };
struct GenConsts { cols: i32, cell: f32, half: f32, nearHalf: f32,
                   nearCell: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(1) @binding(0) var<storage, read_write> quads : array<Quad>;
@group(1) @binding(1) var<storage, read> consts : GenConsts;

// One thread per grid slot: place the quad on the WORLD-SNAPPED grid
// around the camera. The origin snaps to the cell lattice — the grid
// re-anchors only when the camera crosses a cell boundary, so every
// quad keeps its world rectangle frame to frame and the tessellation
// never swims over the height field (the ocean-wave artifact). The
// far field's interior skip is a CONDITIONAL on the consts — the
// slots the near field covers are left unwritten.
@compute @workgroup_size(8, 8)
fn terrainQuadGen(@builtin(global_invocation_id) gid : vec3u) {
  let ix = i32(gid.x);
  let iy = i32(gid.y);
  if (ix >= consts.cols || iy >= consts.cols) {
    return;
  }
  let ox = floor(frame.camPos.x / consts.cell) * consts.cell;
  let oy = floor(frame.camPos.y / consts.cell) * consts.cell;
  let wx = ox + (f32(ix) - consts.half) * consts.cell;
  let wy = oy + (f32(iy) - consts.half) * consts.cell;
  // skip only quads FULLY inside the near field's world coverage:
  // straddling quads stay (no holes); the near field is the finer
  // surface and wins the depth test where they overlap
  if (consts.nearHalf > 0.0) {
    let nx = floor(frame.camPos.x / consts.nearCell) * consts.nearCell;
    let ny = floor(frame.camPos.y / consts.nearCell) * consts.nearCell;
    if (wx >= nx - consts.nearHalf && wx + consts.cell <= nx + consts.nearHalf
        && wy >= ny - consts.nearHalf && wy + consts.cell <= ny + consts.nearHalf) {
      return;
    }
  }
  let index = u32(iy) * u32(consts.cols) + u32(ix);
  quads[index] = Quad(wx, wy, consts.cell, 0.0);
}
`;

export const WGSL_TERRAIN_DRAW = /* wgsl */ `
struct TerrainVOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
};
@group(1) @binding(0) var<storage, read> flags : array<u32>;

// The quad: corners from the unit geometry, placement + size from the
// instance record, height from the shared heightAt — and the index
// map's flag: an invisible instance collapses to a degenerate triangle
// (a conditional on buffer data, in the shader, no CPU round trip).
@vertex
fn terrainVs(@location(0) corner : vec3f,
             @location(1) inst : vec3f,
             @builtin(instance_index) ii : u32) -> TerrainVOut {
  var out : TerrainVOut;
  if (flags[ii] == 0u) {
    out.pos = vec4f(0.0, 0.0, 0.5, 1.0);      // zero-area: clipped
    out.world = vec3f(0.0);
    return out;
  }
  let wx = inst.x + corner.x * inst.z;
  let wy = inst.y + corner.y * inst.z;
  let h = heightAt(vec2f(wx, wy));
  out.world = vec3f(wx, wy, h);
  out.pos = frame.viewProj * vec4f(out.world, 1.0);
  return out;
}

@fragment
fn terrainFs(v : TerrainVOut) -> @location(0) vec4f {
  let p = v.world;
  let t = distance(p, frame.camPos.xyz);
  // the biome that owns this ground point (the map's own texel)
  let bx = (i32(floor(p.x / TEXEL)) & (TEX - 1));
  let by = (i32(floor(p.y / TEXEL)) & (TEX - 1));
  let biome = i32(textureLoad(biomeTex, vec2<i32>(bx, by), 0).r);
  // the pixel's ground footprint (the CPU path's per-pixel steps, by
  // derivative) drives every box filter below — the exact CPU filter
  let wU = max(fwidth(p.x), 1e-4);
  let wV = max(fwidth(p.y), 1e-4);
  var col = groundColour(p.xy, wU, wV, t, biome, frame.camPos.w);
  // VARIATION from the noise texture: the land mottles, the water
  // shimmers — per-biome amounts, all procedural
  let n = textureSample(noiseTex, noiseSamp, p.xy / 512.0);
  if (biome == 4) {
    col *= 0.94 + 0.12 * n.y;
  } else {
    col *= 0.90 + 0.20 * n.x;
  }
  // relief (optional): the surface normal against the sun, normalised
  // so the flat plain keeps its palette exactly
  if (frame.features.y > 0.5) {
    let nrm = normalAt(p.xy);
    let ndl = max(0.0, dot(nrm, frame.sunDir.xyz));
    let flat = SHADE_AMBIENT + SHADE_SUN * frame.sunDir.z;
    col *= (SHADE_AMBIENT + SHADE_SUN * ndl) / flat;
  }
  // the mood's ambient: the whole composed ground (checker, roads,
  // runway, relief) dims with the hour — before the haze, which
  // always melts toward the mood's own fog
  col *= frame.sunTint.w;
  // THE HOUR'S GRADE: the ground wears the mood's colour (mean-1
  // filter — tint, not darken), before the haze melts it to the fog
  col *= gradeFilter(frame.grade.w);
  // haze: the ground melts to full fog BEFORE the far field's edge,
  // so the world dissolves into the sky with no visible rim
  if (frame.features.x > 0.5) {
    let mixF = clamp((t - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    col = mix(col, frame.fog.xyz / 255.0, mixF);
  }
  // THE PILOT'S IRIS: the tightened eye dims the ground with it
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;
