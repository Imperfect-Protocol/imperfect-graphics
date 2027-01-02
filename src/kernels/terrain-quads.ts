/**
 * TerrainQuadField — the terrain clump: ONE INFINITE GEOMETRY rendered
 * as a STREAM OF QUADS GENERATED ON THE GO (plan §3). A compute kernel
 * rewrites the quad instance buffers around the camera EVERY FRAME —
 * a near field at high resolution, a far field at coarse cells whose
 * interior (covered by the near field) the kernel SKIPS as a
 * conditional on the camera data. The buffer IS the terrain.
 *
 * The draw is the unit quad, instanced: the vertex shader displaces
 * each corner off the height texture (the shared WGSL heightAt — the
 * CPU path's exact hermite), collapses instances the index map flagged
 * invisible, and the fragment shader paints the ground's full law
 * (biome, noise variation, roads, runway, relief, haze).
 */
import { WGSL_GROUND, WGSL_COMMON } from "../core/wgsl";
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/kernel-queue";
import type { KernelQueue } from "../core/kernel-queue";
import { QuadGeometry } from "../geometries/quad";
import { RenderClump } from "../scene/scene";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline,
  WgpuRenderPassEncoder, WgpuRenderPipeline, WgpuTexture,
  WgpuTextureView,
} from "../types";
import { BUF, STAGE, TEXU } from "../types";
import type { TileIndexMap } from "./tile-index";

// --- the field's shape (plan §3: near + far, fixed cost) -------------

export const NEAR_N = 162;        // near grid slots per side at range x1 (160 core + seam ring)
export const NEAR_CELL = 12.0;    // one near-grid cell, m (fixed world size)
export const FAR_N = 128;         // far grid slots per side
export const FAR_CELL = 192.0;   // far cells, m (16x NEAR_CELL; 5 fit NEAR_HALF at x1)
/** Slider maximum: the near grid grows to 4x the core cell count. */
const NEAR_MAX_SCALE = 4;
const NEAR_MAX_N = (NEAR_N - 2) * NEAR_MAX_SCALE + 2;   // 642
const NEAR_HALF_CELLS = (NEAR_N - 2) / 2;               // 80 core cells
const NEAR_CELLS_PER_FAR = FAR_CELL / NEAR_CELL;        // 16
/** The near field's core half-extent, m — the far field's interior skip.
 *  The extra outer ring of near cells overlaps the far field by one near
 *  cell (12 m), so curved side-pane projection never exposes a crack
 *  between the near and far triangulations. */
export const NEAR_HALF = ((NEAR_N - 2) * NEAR_CELL) / 2.0;   // 960 m
/** Near-field core half-extent for a render-range slider value (matches
 *  TerrainClump.setRenderRange's quantized far-cell growth). */
export function nearHalfForRenderRange(scale: number): number {
  const s = Math.max(0.1, Math.min(NEAR_MAX_SCALE,
    Number.isFinite(scale) ? scale : 1.0));
  const units = Math.max(1, Math.round((NEAR_HALF_CELLS * s)
    / NEAR_CELLS_PER_FAR));
  const halfCells = Math.min((NEAR_MAX_N - 2) / 2,
    units * NEAR_CELLS_PER_FAR);
  return halfCells * NEAR_CELL;
}
/** The far field's half-extent — where the ground fully melts to fog. */
export const FAR_HALF = (FAR_N * FAR_CELL) / 2.0;      // 12288 m
/** Haze reference range and max far grid (enough to cover x4 haze). */
const HAZE_REFERENCE_RANGE = 2.4;
const FAR_MAX_N = 2 * (Math.ceil(
  (FAR_HALF * (NEAR_MAX_SCALE / HAZE_REFERENCE_RANGE) * 0.95)
  / FAR_CELL) + 1);                                      // 206
/** The terrain's shadow field: one cached corner-ray texture per
 *  altitude level, regenerated only when the displayed level changes. */
const SHADOW_PERIOD = 8192.0;
const SHADOW_CELL = 12.0;
const SHADOW_LEVELS = 6;
const SHADOW_REACH = 2000.0;
const SHADOW_STEP = 16.0;
const SHADOW_BIAS = 0.25;

/** One field's buffers + the three groups that view them. */
interface QuadSlot {
  instances: GpuBuffer;
  flags: GpuBuffer;
  count: number;
  cols: number;
  constsBuf: GpuBuffer;
  countBuf: GpuBuffer;
  genGroup: WgpuBindGroup;
  indexGroup: WgpuBindGroup;
  drawGroup: WgpuBindGroup;
}

const GEN_WGSL = /* wgsl */ `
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
  let nx = floor(frame.camPos.x / consts.nearCell) * consts.nearCell;
  let ny = floor(frame.camPos.y / consts.nearCell) * consts.nearCell;
  // Both grids share the near-field centre. FAR_CELL is a multiple of
  // NEAR_CELL and NEAR_HALF is a multiple of FAR_CELL, so every far-grid
  // vertex lands on a near-grid vertex and the LOD boundary is seam-free.
  let ox = nx;
  let oy = ny;
  let wx = ox + (f32(ix) - consts.half) * consts.cell;
  let wy = oy + (f32(iy) - consts.half) * consts.cell;
  let index = u32(iy) * u32(consts.cols) + u32(ix);
  // skip only quads FULLY inside the near field's world coverage:
  // straddling quads stay (no holes); the near field is the finer
  // surface and wins the depth test where they overlap. Clear skipped
  // slots so the index pass never re-renders a stale quad from an old
  // camera grid.
  if (consts.nearHalf > 0.0) {
    if (wx >= nx - consts.nearHalf && wx + consts.cell <= nx + consts.nearHalf
        && wy >= ny - consts.nearHalf && wy + consts.cell <= ny + consts.nearHalf) {
      quads[index] = Quad(0.0, 0.0, 0.0, 0.0);
      return;
    }
  }
  quads[index] = Quad(wx, wy, consts.cell, 0.0);
}
`;

const SHADOW_WGSL = /* wgsl */ `
@group(1) @binding(0) var shadowOut : texture_storage_2d<r32float, write>;

// One thread per shadow-field grid vertex. The main sun ray contributes
// 50%; four random rays inside a 30-degree cone around the sun contribute
// 12.5% each; store the total visibility in 0..1.
@compute @workgroup_size(8, 8)
fn shadowField(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(shadowOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let n = f32(dims.x);
  let cell = PERIOD / n;
  let p = vec2f(f32(gid.x), f32(gid.y)) * cell;
  let h = heightAt(p);
  let dir = normalize(frame.sunDir.xyz);
  if (dir.z <= 0.0) {
    textureStore(shadowOut, vec2i(gid.xy), vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let up = vec3f(0.0, 0.0, 1.0);
  let bx = normalize(cross(dir, up));
  let by = cross(dir, bx);
  let coneCos = cos(30.0 * DEG);
  let ix = i32(gid.x);
  let iy = i32(gid.y);
  var visibility = 0.0;
  for (var j = 0; j < 5; j++) {
    var rdir = dir;
    var weight = 0.5;
    if (j > 0) {
      let u = (f32(j - 1) + hash01v(ix, iy, 101 + j * 2)) / 4.0;
      let phi = hash01v(ix, iy, 102 + j * 2) * TAU;
      let cosTheta = 1.0 - u * (1.0 - coneCos);
      let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
      rdir = normalize(dir * cosTheta
        + (bx * cos(phi) + by * sin(phi)) * sinTheta);
      weight = 0.125;
    }
    if (rdir.z <= 0.0) {
      continue;
    }
    var rayVis = 1.0;
    var t = ${(SHADOW_STEP * 0.5).toFixed(1)};
    while (t < ${SHADOW_REACH.toFixed(1)}) {
      let q = vec3f(p.x + rdir.x * t, p.y + rdir.y * t,
                    h + ${SHADOW_BIAS.toFixed(2)} + rdir.z * t);
      if (q.z > 305.0) {
        break;                          // above the tallest terrain
      }
      if (q.z < heightAt(q.xy)) {
        rayVis = 0.0;
        break;
      }
      t += ${SHADOW_STEP.toFixed(1)};
    }
    visibility += weight * rayVis;
  }
  textureStore(shadowOut, vec2i(gid.xy), vec4f(visibility, 0.0, 0.0, 1.0));
}
`;

const DRAW_WGSL = /* wgsl */ `
struct TerrainVOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
  @location(1) depth : f32,
};
@group(1) @binding(0) var<storage, read> flags : array<u32>;
@group(2) @binding(0) var shadowTex : texture_2d<f32>;
@group(2) @binding(1) var shadowTexB : texture_2d<f32>;

fn shadowVisibility(p : vec2f) -> f32 {
  let dimsA = vec2i(textureDimensions(shadowTex));
  let nA = dimsA.x;
  let uA = p / (PERIOD / f32(nA));
  let iA = vec2i(floor(uA));
  let fA = uA - vec2f(iA);
  let ax0 = ((iA.x % nA) + nA) % nA;
  let ay0 = ((iA.y % nA) + nA) % nA;
  let ax1 = (ax0 + 1) % nA;
  let ay1 = (ay0 + 1) % nA;
  let a00 = textureLoad(shadowTex, vec2i(ax0, ay0), 0).r;
  let a10 = textureLoad(shadowTex, vec2i(ax1, ay0), 0).r;
  let a01 = textureLoad(shadowTex, vec2i(ax0, ay1), 0).r;
  let a11 = textureLoad(shadowTex, vec2i(ax1, ay1), 0).r;
  let a = mix(mix(a00, a10, fA.x), mix(a01, a11, fA.x), fA.y);
  let dimsB = vec2i(textureDimensions(shadowTexB));
  let nB = dimsB.x;
  let uB = p / (PERIOD / f32(nB));
  let iB = vec2i(floor(uB));
  let fB = uB - vec2f(iB);
  let bx0 = ((iB.x % nB) + nB) % nB;
  let by0 = ((iB.y % nB) + nB) % nB;
  let bx1 = (bx0 + 1) % nB;
  let by1 = (by0 + 1) % nB;
  let b00 = textureLoad(shadowTexB, vec2i(bx0, by0), 0).r;
  let b10 = textureLoad(shadowTexB, vec2i(bx1, by0), 0).r;
  let b01 = textureLoad(shadowTexB, vec2i(bx0, by1), 0).r;
  let b11 = textureLoad(shadowTexB, vec2i(bx1, by1), 0).r;
  let b = mix(mix(b00, b10, fB.x), mix(b01, b11, fB.x), fB.y);
  return mix(a, b, frame.features.w);
}

// Animated water mesh height: land uses the terrain height; water
// vertices ride the long-swell displacement above sea level.
fn meshHeightAt(p : vec2f) -> f32 {
  let base = heightAt(p);
  let water = smoothWeightsAt(p).water;
  if (water <= 0.001) {
    return base;
  }
  let depthM = waterDepthAt(p) * 10.0;
  let dist = distance(vec3f(p, base), frame.camPos.xyz);
  return base + waterMeshHeight(p, frame.glare.w, depthM, dist) * water;
}

// The far field's coarse mesh height at p (matches the far quads'
// 192 m triangulation exactly: diagonal (0,0)-(1,1), on the same
// near-centred lattice so far vertices coincide with near vertices).
fn farMeshHeightAt(p : vec2f) -> f32 {
  let cell = ${FAR_CELL.toFixed(1)};
  let nearCell = ${NEAR_CELL.toFixed(1)};
  let nx = floor(frame.camPos.x / nearCell) * nearCell;
  let ny = floor(frame.camPos.y / nearCell) * nearCell;
  let x0 = nx + floor((p.x - nx) / cell) * cell;
  let y0 = ny + floor((p.y - ny) / cell) * cell;
  let fx = (p.x - x0) / cell;
  let fy = (p.y - y0) / cell;
  let h00 = meshHeightAt(vec2f(x0, y0));
  let h10 = meshHeightAt(vec2f(x0 + cell, y0));
  let h01 = meshHeightAt(vec2f(x0, y0 + cell));
  let h11 = meshHeightAt(vec2f(x0 + cell, y0 + cell));
  if (fx >= fy) {
    return (1.0 - fx) * h00 + (fx - fy) * h10 + fy * h11;
  }
  return (1.0 - fy) * h00 + (fy - fx) * h01 + fx * h11;
}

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
    out.depth = 0.0;
    return out;
  }
  let wx = inst.x + corner.x * inst.z;
  let wy = inst.y + corner.y * inst.z;
  var h = meshHeightAt(vec2f(wx, wy));
  // Near-field LOD stitch: boundary vertices of the near tile are snapped
  // onto the far tile's edge segment — linear interpolation between the
  // two far-grid vertices that bound the segment (e.g. every second near
  // vertex when the near edge is subdivided 2:1). The remaining near edge
  // band blends toward the far surface so the LODs meet without cracks.
  if (inst.z < 100.0) {
    let nearHalf = frame.camPos.w;
    let nearCell = ${NEAR_CELL.toFixed(1)};
    let farCell = ${FAR_CELL.toFixed(1)};
    let nx = floor(frame.camPos.x / nearCell) * nearCell;
    let ny = floor(frame.camPos.y / nearCell) * nearCell;
    let left = nx - nearHalf;
    let right = nx + nearHalf;
    let bottom = ny - nearHalf;
    let top = ny + nearHalf;
    let eps = 0.001;
    if (abs(wx - left) < eps || abs(wx - right) < eps) {
      let edgeX = select(right, left, abs(wx - left) < eps);
      let y0 = ny + floor((wy - ny) / farCell) * farCell;
      let f = (wy - y0) / farCell;
      h = mix(meshHeightAt(vec2f(edgeX, y0)),
              meshHeightAt(vec2f(edgeX, y0 + farCell)), f);
    } else if (abs(wy - bottom) < eps || abs(wy - top) < eps) {
      let edgeY = select(top, bottom, abs(wy - bottom) < eps);
      let x0 = nx + floor((wx - nx) / farCell) * farCell;
      let f = (wx - x0) / farCell;
      h = mix(meshHeightAt(vec2f(x0, edgeY)),
              meshHeightAt(vec2f(x0 + farCell, edgeY)), f);
    } else {
      let edge = min(min(right - wx, wx - left),
                     min(top - wy, wy - bottom));
      let t = clamp(1.0 - edge / farCell, 0.0, 1.0);
      if (t > 0.0) {
        h = mix(h, farMeshHeightAt(vec2f(wx, wy)), t);
      }
    }
  }
  out.world = vec3f(wx, wy, h);
  var clip = paneProject(out.world);
  // The near seam ring overlaps the far mesh; a tiny NDC depth bias keeps
  // the near surface winning without raising its geometry.
  if (inst.z < 100.0) {
    clip.z -= 1e-6 * clip.w;
  }
  out.pos = clip;
  out.depth = clip.w;
  return out;
}

@fragment
fn terrainFs(v : TerrainVOut) -> @location(0) vec4f {
  // Curved side panes map screen x to azimuth (not a projective plane),
  // so a linearly interpolated v.world drifts across a triangle and warps
  // the runway/ground paint. Reconstruct the exact surface point from
  // the pane ray and the fragment's interpolated forward depth (passing
  // clip.w as a varying yields the true perspective depth). Flat panes
  // keep the exact projective interpolation path.
  var p = v.world;
  if (abs(frame.pane.x) > 0.5) {
    let ray = paneRay(v.pos.xy);
    let along = dot(ray, frame.fwd.xyz);
    if (abs(along) > 1e-5) {
      p = frame.camPos.xyz + ray * (v.depth / along);
    }
  }
  let t = distance(p, frame.camPos.xyz);
  // the pixel's ground footprint (the CPU path's per-pixel steps, by
  // derivative) drives every box filter below — the exact CPU filter
  let wU = max(fwidth(p.x), 1e-4);
  let wV = max(fwidth(p.y), 1e-4);
  var col = smoothGroundColour(p.xy, wU, wV, t, frame.glare.w);
  let waterMix = smoothWeightsAt(p.xy).water;
  // VARIATION from the noise texture: the land mottles, the water
  // shimmers — blended by the smooth water weight
  let n = textureSample(noiseTex, noiseSamp, p.xy / 512.0);
  col *= mix(0.90 + 0.20 * n.x, 1.0, waterMix);
  // relief (optional): the surface normal against the sun, normalised
  // so the flat plain keeps its palette exactly
  if (frame.features.y > 0.5) {
    let nrm = normalAt(p.xy);
    let ndl = max(0.0, dot(nrm, frame.sunDir.xyz));
    let flat = SHADE_AMBIENT + SHADE_SUN * frame.sunDir.z;
    col *= (SHADE_AMBIENT + SHADE_SUN * ndl) / flat;
  }
  if (frame.features.z > 0.5) {
    let sh = shadowVisibility(p.xy);
    col *= mix(0.38, 1.0, sh);
  }
  // WATER: procedural wavy normal shading + sun specular + sky sheen
  let tRange = rangeDist(t);
  let waterDetail = waterMix * clamp((1400.0 - tRange) / 140.0, 0.0, 1.0);
  if (waterMix > 0.001) {
    let sun = normalize(frame.sunDir.xyz);
    let waterDepthM = waterDepthAt(p.xy) * 10.0;
    let wn = waterEffectiveNormal(p.xy, frame.glare.w, waterDepthM, t,
      max(wU, wV));
    let waterShade = (11.0 / 16.0)
      + (5.0 / 16.0) * max(dot(wn, sun), 0.0);
    col *= mix(1.0, waterShade, waterDetail);
    let viewDir = normalize(frame.camPos.xyz - p);
    let refl = reflect(-sun, wn);
    let rdotv = max(dot(refl, viewDir), 0.0);
    let spec = pow(rdotv, 61.0) * 3.0 + pow(rdotv, 7.0) * (1.0 / 2.0);
    let sunGate = clamp(sun.z * 3.0 + 1.0 / 3.0, 0.0, 1.0)
      * clamp(frame.fog.w, 0.0, 1.0);
    let sunTint = frame.sunTint.xyz / 255.0;
    let specColour = mix(vec3f(1.0), sunTint, 1.0 / 3.0);
    col += specColour * spec * sunGate * waterDetail;
    let fresnel = pow(1.0 - max(dot(wn, viewDir), 0.0), 4.0);
    let skyRefl = mix(frame.fog.xyz, frame.zenith.xyz, 1.0 / 3.0) / 255.0;
    col += skyRefl * fresnel * (1.0 / 5.0) * sunGate * waterDetail;
    // Procedural shore lace: foam only where the heightmap is shallow.
    let shoreGate = clamp(1.0 - waterDepthM / 3.0, 0.0, 1.0);
    let lace = waterValue(waterPrimeRot(p.xy, 17.0) * 17.0
      + vec2f(frame.glare.w / 7.0, -frame.glare.w / 11.0), 757u);
    let foam = shoreGate
      * clamp((lace - 3.0 / 5.0) * 5.0, 0.0, 1.0) * waterDetail;
    col += vec3f(233.0, 241.0, 251.0) / 255.0 * foam * (1.0 / 3.0);
  }
  // the mood's ambient: the whole composed ground (roads,
  // runway, relief) dims with the hour — before the haze, which
  // always melts toward the mood's own fog
  col *= frame.sunTint.w;
  // THE HOUR'S GRADE: the ground wears the mood's colour (mean-1
  // filter — tint, not darken), before the haze melts it to the fog
  col *= gradeFilter(frame.grade.w);
  // Dynamic aircraft landing/taxi spot lights add light to terrain texels.
  col += headlightIllumination(p) * 0.55;
  // haze: the ground melts to full fog BEFORE the far field's edge,
  // so the world dissolves into the sky with no visible rim
  if (frame.features.x > 0.5) {
    let mixF = clamp((hazeDist(t) - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    // Haze is the mood's own fog over both land and water, so distant
    // water dissolves into the horizon exactly like the terrain.
    let hazeTarget = frame.fog.xyz / 255.0;
    col = mix(col, hazeTarget, mixF);
  }
  // HDR glare: lift darkness and desaturate when looking into the sun
  col = hdrGlare(col);
  // THE PILOT'S IRIS: the tightened eye dims the ground with it
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;

interface ShadowField {
  readonly level: number;
  readonly size: number;
  readonly texture: WgpuTexture;
  readonly view: WgpuTextureView;
  readonly computeGroup: WgpuBindGroup;
  sunKey: string;
  dirty: boolean;
}

export class TerrainClump extends RenderClump {
  get nearCount(): number {
    return this.near.count;
  }
  get farCount(): number {
    return this.far.count;
  }
  private nearHalfWorld = NEAR_HALF;
  private lastRangeScale = -1;
  private readonly quad = new QuadGeometry();
  private readonly genPipeline: WgpuComputePipeline;
  private readonly renderPipeline: WgpuRenderPipeline;
  private readonly genLayout: WgpuBindGroupLayout;
  private readonly drawLayout: WgpuBindGroupLayout;
  private readonly near: QuadSlot;
  private readonly far: QuadSlot;
  private readonly shadowWriteLayout: WgpuBindGroupLayout;
  private readonly shadowSampleLayout: WgpuBindGroupLayout;
  private readonly shadowPipeline: WgpuComputePipeline;
  private readonly shadowFields = new Map<number, ShadowField>();
  private readonly shadowPairGroups = new Map<string, WgpuBindGroup>();
  private readonly shadowFallback: WgpuBindGroup;
  private shadowLow = 0;
  private shadowHigh = 0;
  private shadowBlend = 0;
  private shadowEnabled = false;

  constructor(private readonly gpu: GpuDevice,
              canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout,
              private readonly tiles: TileIndexMap) {
    super("terrain");
    const dev = gpu.device;

    // --- the generation pipeline (compute) --------------------------
    this.genLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 1, visibility: STAGE.COMPUTE,
          buffer: { type: "read-only-storage" } },
      ],
    });
    this.genPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.genLayout],
      }),
      compute: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + GEN_WGSL,
        }),
        entryPoint: "terrainQuadGen",
      },
    });

    // --- the corner-ray shadow field (per level, cached) ------------
    this.shadowWriteLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
    this.shadowSampleLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.FRAGMENT,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 1, visibility: STAGE.FRAGMENT,
          texture: { sampleType: "unfilterable-float" } },
      ],
    });
    this.shadowPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.shadowWriteLayout],
      }),
      compute: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + SHADOW_WGSL,
        }),
        entryPoint: "shadowField",
      },
    });
    const fallbackTexture = dev.createTexture({
      size: { width: 1, height: 1 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING,
    });
    const fallbackTextureB = dev.createTexture({
      size: { width: 1, height: 1 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING,
    });
    this.shadowFallback = dev.createBindGroup({
      layout: this.shadowSampleLayout,
      entries: [
        { binding: 0, resource: fallbackTexture.createView() },
        { binding: 1, resource: fallbackTextureB.createView() },
      ],
    });

    // --- the draw pipeline (raster) ----------------------------------
    this.drawLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.VERTEX,
          buffer: { type: "read-only-storage" } },
      ],
    });
    this.renderPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.drawLayout,
                           this.shadowSampleLayout],
      }),
      vertex: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + WGSL_GROUND + DRAW_WGSL,
        }),
        entryPoint: "terrainVs",
        buffers: [
          { arrayStride: this.quad.stride, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
          ] },
          { arrayStride: 16, stepMode: "instance", attributes: [
            { shaderLocation: 1, offset: 0, format: "float32x3" },
          ] },
        ],
      },
      fragment: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + WGSL_GROUND + DRAW_WGSL,
        }),
        entryPoint: "terrainFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });

    // --- the two fields' buffers + groups ----------------------------
    // The near buffer is sized for the x4 maximum; its active grid
    // columns/count shrink or grow with the render-range slider while
    // the cell size stays fixed at 12 m.
    this.near = this.fieldSlot(NEAR_MAX_N, NEAR_CELL, 0.0);
    this.far = this.fieldSlot(FAR_MAX_N, FAR_CELL, NEAR_HALF);
    this.setRenderRange(1.0);
  }

  /** The near field's current core half-extent, m. */
  get nearHalf(): number {
    return this.nearHalfWorld;
  }

  /** Follow the render-range slider: keep 12 m near cells and 192 m far
   *  cells, but grow/shrink the near grid's coverage (quantized to whole
   *  far cells so the LOD seam stays aligned). */
  setRenderRange(scale: number): void {
    const s = Math.max(0.1, Math.min(NEAR_MAX_SCALE,
      Number.isFinite(scale) ? scale : 1.0));
    if (s === this.lastRangeScale) {
      return;
    }
    this.lastRangeScale = s;
    const units = Math.max(1, Math.round((NEAR_HALF_CELLS * s)
      / NEAR_CELLS_PER_FAR));
    const halfCells = Math.min((NEAR_MAX_N - 2) / 2,
      units * NEAR_CELLS_PER_FAR);
    const nearHalf = halfCells * NEAR_CELL;
    const cols = halfCells * 2 + 2;
    this.nearHalfWorld = nearHalf;
    this.writeQuadConsts(this.near, cols, NEAR_CELL, 0.0);
    this.writeCount(this.near, cols * cols);
    // Far grid follows haze: keep the base 128 slots when haze fits, and
    // grow (still 192 m cells) when the scaled haze needs more reach.
    const hazeFull = FAR_HALF * (s / HAZE_REFERENCE_RANGE) * 0.95;
    const farHalfCells = Math.min((FAR_MAX_N - 2) / 2, Math.max(
      FAR_N / 2, Math.ceil(nearHalf / FAR_CELL),
      Math.ceil(hazeFull / FAR_CELL) + 1));
    const farCols = farHalfCells * 2;
    this.writeQuadConsts(this.far, farCols, FAR_CELL, nearHalf);
    this.writeCount(this.far, farCols * farCols);
  }

  private writeQuadConsts(slot: QuadSlot, n: number, cell: number,
                          nearHalf: number): void {
    const consts = new ArrayBuffer(32);
    const words = new Uint32Array(consts);
    const floats = new Float32Array(consts);
    words[0] = n;
    floats[1] = cell;
    floats[2] = n / 2.0;
    floats[3] = nearHalf;
    floats[4] = NEAR_CELL;
    this.gpu.queue.writeBuffer(slot.constsBuf.raw, 0, new Uint8Array(consts));
    slot.cols = n;
    slot.count = n * n;
  }

  private writeCount(slot: QuadSlot, count: number): void {
    slot.count = count;
    this.gpu.queue.writeBuffer(slot.countBuf.raw, 0,
      new Uint32Array([count]));
  }

  /** One field's instances, flags, and the three groups that view
   *  them: generation (write), the tile index (read + flag write),
   *  the draw (flag read). One buffer set, three views, one owner. */
  private fieldSlot(n: number, cell: number,
                    nearHalf: number): QuadSlot {
    const count = n * n;
    const instances = GpuBuffer.create(this.gpu, count * 16,
                                       BUF.STORAGE | BUF.VERTEX
                                       | BUF.COPY_SRC);
    const flags = GpuBuffer.create(this.gpu, count * 4,
                                    BUF.STORAGE | BUF.COPY_SRC);
    // half = n/2: the grid spans exactly -half*cell..+half*cell,
    // so the near field's edges meet the far field's kept ring
    // with no slit (the far skip test uses the same half-extent).
    // cols is an i32 in the shader: seeded through a u32 view so
    // the kernel reads the integer bits, not a float pattern
    const consts = new ArrayBuffer(32);
    const words = new Uint32Array(consts);
    const floats = new Float32Array(consts);
    words[0] = n;                    // cols (i32 in WGSL)
    floats[1] = cell;
    floats[2] = n / 2.0;
    floats[3] = nearHalf;            // 0.0 for near: skip disabled
    floats[4] = NEAR_CELL;           // the near lattice (far skip)
    const constsBuf = GpuBuffer.seeded(this.gpu, new Uint8Array(consts),
                                       BUF.STORAGE);
    const countBuf = GpuBuffer.create(this.gpu, 16,
                                      BUF.STORAGE | BUF.COPY_DST);
    const genGroup = this.gpu.device.createBindGroup({
      layout: this.genLayout,
      entries: [
        { binding: 0, resource: { buffer: instances.raw } },
        { binding: 1, resource: { buffer: constsBuf.raw } },
      ],
    });
    return {
      instances, flags, count, cols: n, constsBuf, countBuf,
      genGroup,
      indexGroup: this.tiles.quadGroupWithCount(instances, flags, countBuf),
      drawGroup: this.gpu.device.createBindGroup({
        layout: this.drawLayout,
        entries: [
          { binding: 0, resource: { buffer: flags.raw } },
        ],
      }),
    };
  }

  /** Select the active shadow level pair and invalidate cached fields if
   *  the sun mood changed. Fields are generated on demand by a compute
   *  pass — never per-frame once cached. */
  setShadow(eyeLevel: number, sunDir: readonly [number, number, number],
            enabled: boolean): void {
    this.shadowEnabled = enabled;
    const level = Math.max(0, Math.min(SHADOW_LEVELS - 1, eyeLevel));
    this.shadowLow = Math.floor(level);
    this.shadowHigh = Math.min(SHADOW_LEVELS - 1, this.shadowLow + 1);
    this.shadowBlend = level - this.shadowLow;
    if (!enabled) return;
    const sunKey = `${sunDir[0].toFixed(4)},${sunDir[1].toFixed(4)},${sunDir[2].toFixed(4)}`;
    for (const lvl of new Set([this.shadowLow, this.shadowHigh])) {
      let field = this.shadowFields.get(lvl);
      if (field === undefined) {
        field = this.createShadowField(lvl);
        this.shadowFields.set(lvl, field);
      }
      if (field.sunKey !== sunKey) {
        field.sunKey = sunKey;
        field.dirty = true;
      }
    }
  }

  /** Blend factor from the lower to the higher cached shadow level. */
  get shadowBlendFactor(): number {
    return this.shadowBlend;
  }

  private createShadowField(level: number): ShadowField {
    const cell = SHADOW_CELL * 2 ** level;
    const size = Math.max(2, Math.ceil(SHADOW_PERIOD / cell));
    const texture = this.gpu.device.createTexture({
      size: { width: size, height: size },
      format: "r32float",
      usage: TEXU.STORAGE_BINDING | TEXU.TEXTURE_BINDING,
    });
    const view = texture.createView();
    const computeGroup = this.gpu.device.createBindGroup({
      layout: this.shadowWriteLayout,
      entries: [{ binding: 0, resource: view }],
    });
    return { level, size, texture, view, computeGroup,
      sunKey: "", dirty: true };
  }

  override enqueueKernels(queue: KernelQueue): void {
    if (this.shadowEnabled) {
      for (const lvl of new Set([this.shadowLow, this.shadowHigh])) {
        const field = this.shadowFields.get(lvl);
        if (field !== undefined && field.dirty) {
          const wg = Math.ceil(field.size / 8);
          queue.enqueue(this.shadowPipeline, [this.group0, field.computeGroup],
            [wg, wg, 1]);
          field.dirty = false;
        }
      }
    }
    const genWg = Math.ceil(this.near.cols / 8);
    const genWgF = Math.ceil(this.far.cols / 8);
    // generation, then each field's index-map pass — all queued in
    // order, flushed as one compute pass
    queue.enqueue(this.genPipeline, [this.group0, this.near.genGroup],
                  [genWg, genWg, 1]);
    queue.enqueue(this.genPipeline, [this.group0, this.far.genGroup],
                  [genWgF, genWgF, 1]);
    const inN = Math.ceil(this.near.count / 64);
    const inF = Math.ceil(this.far.count / 64);
    // phase 1: the index pass reads what the gen pass wrote — the
    // pass boundary between phases is the ordering barrier
    queue.enqueue(this.tiles.quadIndexPipeline,
                  [this.group0, this.near.indexGroup],
                  [inN, 1, 1], 1);
    queue.enqueue(this.tiles.quadIndexPipeline,
                  [this.group0, this.far.indexGroup],
                  [inF, 1, 1], 1);
  }

  private shadowPairGroup(): WgpuBindGroup | null {
    const lo = this.shadowFields.get(this.shadowLow);
    const hi = this.shadowFields.get(this.shadowHigh);
    if (lo === undefined || hi === undefined) {
      return null;
    }
    const key = `${this.shadowLow}:${this.shadowHigh}`;
    let group = this.shadowPairGroups.get(key);
    if (group === undefined) {
      group = this.gpu.device.createBindGroup({
        layout: this.shadowSampleLayout,
        entries: [
          { binding: 0, resource: lo.view },
          { binding: 1, resource: hi.view },
        ],
      });
      this.shadowPairGroups.set(key, group);
    }
    return group;
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.group0);
    const pair = this.shadowEnabled ? this.shadowPairGroup() : null;
    pass.setBindGroup(2, pair ?? this.shadowFallback);
    const vertexBuf = this.quad.vertexBufferOf(this.gpu);
    pass.setVertexBuffer(0, vertexBuf.raw);
    // the far field first — the near field wins the depth test where
    // the boundary quads overlap, and it is the finer surface
    const indices = this.quad.indexBufferOf(this.gpu);
    if (indices !== null) {
      pass.setIndexBuffer(indices.raw, "uint32");
    }
    pass.setBindGroup(1, this.far.drawGroup);
    pass.setVertexBuffer(1, this.far.instances.raw);
    pass.drawIndexed(this.quad.indexCount, this.far.count);
    pass.setBindGroup(1, this.near.drawGroup);
    pass.setVertexBuffer(1, this.near.instances.raw);
    pass.drawIndexed(this.quad.indexCount, this.near.count);
  }
}
