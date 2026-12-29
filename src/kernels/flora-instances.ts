/**
 * FloraClump — the biome's INSTANCING, generated on GPU (plan §3):
 * a compute kernel walks the planting lattice around the camera (20 m
 * cells), reads the BIOME from the biome texture, rolls the same
 * deterministic hash01 as land.ts in WGSL, and writes tree instances
 * straight to a buffer — dense in forest, lone on grass, none on
 * rock/water/roads/runway. The CPU rules, executed on GPU.
 *
 * The draw is one instanced cone: conifers narrow and tall, round
 * canopies wide and squashed (kind from the instance), tinted by the
 * instance's hash and the noise texture's variation, index-map flags
 * collapsing the hidden ones.
 */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/kernel-queue";
import type { KernelQueue } from "../core/kernel-queue";
import { WGSL_GROUND, WGSL_COMMON } from "../core/wgsl";
import { ConeGeometry } from "../geometries/cone";
import { BoulderGeometry } from "../geometries/boulder";
import { RenderClump } from "../scene/scene";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline,
  WgpuRenderPassEncoder, WgpuRenderPipeline,
} from "../types";
import { BUF, STAGE } from "../types";
import { TREE_MAX, type TileIndexMap } from "./tile-index";
import { FAR_HALF } from "./terrain-quads";   // the shared haze law's extent
export { TREE_MAX } from "./tile-index";
/** The planting region's half-extent around the camera, m. */
const REGION = 1536.0;
/** The planting lattice, m (land.ts SP). */
const LATTICE = 20.0;
const GEN_WGSL = /* wgsl */ `
struct Tree { x: f32, y: f32, z: f32, h: f32,
              r: f32, shade: f32, kind: f32, pad: f32 };
struct GenConsts { region : f32, lattice : f32, pad0 : u32, pad1 : u32 };
@group(1) @binding(0) var<storage, read_write> trees : array<Tree>;
@group(1) @binding(1) var<storage, read_write> treeCount : atomic<u32>;
@group(1) @binding(2) var<storage, read> consts : GenConsts;
@group(1) @binding(3) var<storage, read_write> boulders : array<Tree>;
@group(1) @binding(4) var<storage, read_write> boulderCount : atomic<u32>;
const TREE_MAX : u32 = ${TREE_MAX};
const BOULDER_MAX : u32 = 8192u;

// the tree density per biome (land.ts TREE_DENSITY):
// forest .85, grass .02, dry .008, rocky/water bare, bog .015
const TREE_DENSITY = array<f32, 6>(0.02, 0.008, 0.0, 0.85, 0.0, 0.015);

fn biomeAt(p : vec2f) -> u32 {
  let bx = i32(floor(p.x / TEXEL)) & (TEX - 1);
  let by = i32(floor(p.y / TEXEL)) & (TEX - 1);
  return textureLoad(biomeTex, vec2<i32>(bx, by), 0).r;
}

// any paved surface: runway, both taxiways, both aprons (world.ts)
fn onPaved(p : vec2f) -> bool {
  if (p.x >= RUN_NEAR && p.x <= RUN_FAR && abs(p.y) <= RUN_HALF) {
    return true;
  }
  if (p.x >= TAXI_T.x && p.x <= TAXI_T.y
      && p.y >= TAXI_T.z && p.y <= TAXI_T.w) {
    return true;
  }
  if (p.x >= TAXI_M.x && p.x <= TAXI_M.y
      && p.y >= TAXI_M.z && p.y <= TAXI_M.w) {
    return true;
  }
  if (p.x >= APRON_T.x && p.x <= APRON_T.y
      && p.y >= APRON_T.z && p.y <= APRON_T.w) {
    return true;
  }
  if (p.x >= APRON_M.x && p.x <= APRON_M.y
      && p.y >= APRON_M.z && p.y <= APRON_M.w) {
    return true;
  }
  return false;
}

// nothing plants on the airfield's clear ellipse, paved surfaces or
// roads (land.ts Flora.excluded — the exact same numbers)
fn excluded(x : f32, y : f32) -> bool {
  let fx = (x - FIELD_CX) / FIELD_RX;
  let fy = y / FIELD_RY;
  if (fx * fx + fy * fy < FIELD_RIM) {
    return true;
  }
  if (onPaved(vec2f(x, y))) {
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
  let x0 = frame.camPos.x - consts.region;
  let x1 = frame.camPos.x + consts.region;
  let y0 = frame.camPos.y - consts.region;
  let y1 = frame.camPos.y + consts.region;
  if (biome == 2u) {
    // Rocky terrain: scatter boulders of different shapes and sizes.
    if (hash01v(lx, ly, 41) >= 0.10) {
      return;
    }
    let bx = (f32(lx) + 0.15 + 0.7 * hash01v(lx, ly, 42)) * consts.lattice;
    let by = (f32(ly) + 0.15 + 0.7 * hash01v(lx, ly, 43)) * consts.lattice;
    if (bx < x0 || bx > x1 || by < y0 || by > y1
        || excluded(bx, by) || biomeAt(vec2f(bx, by)) != 2u) {
      return;
    }
    let slot = atomicAdd(&boulderCount, 1u);
    if (slot >= BOULDER_MAX) {
      return;
    }
    boulders[slot] = Tree(
      bx, by, heightAt(vec2f(bx, by)),
      1.0 + 2.2 * hash01v(lx, ly, 45),
      1.2 + 2.4 * hash01v(lx, ly, 44),
      hash01v(lx, ly, 48),
      hash01v(lx, ly, 46),
      hash01v(lx, ly, 47));
    return;
  }
  let forest = biome == 3u;
  let tries = select(1u, 3u, forest);
  for (var k = 0u; k < tries; k++) {
    let salt = 1 + k * 16u;
    if (hash01v(lx, ly, i32(salt)) >= TREE_DENSITY[biome]) {
      continue;
    }
    let fx = 0.15 + 0.7 * hash01v(lx, ly, i32(2u + k * 16u));
    let fy = 0.15 + 0.7 * hash01v(lx, ly, i32(3u + k * 16u));
    var x = (f32(lx) + fx) * consts.lattice;
    if (forest) {
      x = (f32(lx) + (f32(k) + fx) / 3.0) * consts.lattice;
    }
    let y = (f32(ly) + fy) * consts.lattice;
    if (x < x0 || x > x1 || y < y0 || y > y1 || excluded(x, y)) {
      continue;
    }
    if (biomeAt(vec2f(x, y)) == 4u) {
      continue;                            // never a tree in the water
    }
    let slot = atomicAdd(&treeCount, 1u);
    if (slot >= TREE_MAX) {
      return;                              // the region overflowed
    }
    let conifer = hash01v(lx, ly, i32(6u + k * 16u)) < 0.45;
    trees[slot] = Tree(
      x, y,
      heightAt(vec2f(x, y)),
      7.0 + 4.0 * hash01v(lx, ly, i32(4u + k * 16u)),
      3.0 + 1.5 * hash01v(lx, ly, i32(5u + k * 16u)),
      hash01v(lx, ly, i32(7u + k * 16u)),
      select(0.0, 1.0, conifer),
      0.0);
  }
}
`;

const DRAW_WGSL = /* wgsl */ `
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
  out.pos = paneProject(out.world);
  return out;
}

@fragment
fn treeFs(v : TreeVOut) -> @location(0) vec4f {
  let t = distance(v.world, frame.camPos.xyz);
  // the canopy: tree.jpg sampled palette (palette index 6)
  let n = textureSample(noiseTex, noiseSamp, v.world.xy / 512.0);
  let pick = clamp(0.5 * v.shade + 0.5 * n.x, 0.0, 1.0);
  let tRange = rangeDist(t);
  let strength = clamp((2000.0 - tRange) / 1800.0, 0.0, 1.0);
  let shade = mix(1.0, pick, strength);
  var col = weightedPalette(6, shade);
  // the one sun's lambert, flat-shaded per cone facet
  let ndl = max(0.0, dot(normalize(v.normal), frame.sunDir.xyz));
  col *= 0.55 + 0.45 * ndl;
  // the mood's ambient: the forest dims with the hour, like its ground
  col *= frame.sunTint.w;
  // THE HOUR'S GRADE: the forest wears its ground's colour filter
  col *= gradeFilter(frame.grade.w);
  // the same haze law as the terrain: the forest melts with its ground
  if (frame.features.x > 0.5) {
    let mixF = clamp((hazeDist(t) - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    col = mix(col, frame.fog.xyz / 255.0, mixF);
  }
  // HDR glare: lift darkness and desaturate when looking into the sun
  col = hdrGlare(col);
  // THE PILOT'S IRIS: the forest dims with its ground
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;

const BOULDER_DRAW_WGSL = /* wgsl */ `
struct BoulderVOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
  @location(1) normal : vec3f,
  @location(2) shade : f32,
};
@group(1) @binding(0) var<storage, read> bFlags : array<u32>;

@vertex
fn boulderVs(@location(0) p : vec3f,
             @location(1) n : vec3f,
             @location(2) a : vec4f,   // x, y, z, h
             @location(3) b : vec4f,   // r, shade, kind, pad
             @builtin(instance_index) ii : u32) -> BoulderVOut {
  var out : BoulderVOut;
  if (bFlags[ii] == 0u) {
    out.pos = vec4f(0.0, 0.0, 0.5, 1.0);
    out.world = vec3f(0.0);
    out.normal = vec3f(0.0, 0.0, 1.0);
    out.shade = 0.0;
    return out;
  }
  let ang = b.z * TAU;
  let c = cos(ang);
  let s = sin(ang);
  let seed = b.z * 17.0 + b.w * 31.0;
  let lump = 1.0 + 0.16 * sin(p.x * 7.0 + seed) * cos(p.y * 5.0 - seed);
  var q = p * lump;
  q.x *= (0.75 + 0.5 * b.w) * b.x;
  q.y *= (0.75 + 0.5 * b.z) * b.x;
  q.z *= a.w * 0.5;
  let rx = q.x * c - q.y * s;
  let ry = q.x * s + q.y * c;
  out.world = a.xyz + vec3f(rx, ry, q.z + a.w * 0.35);
  let nx = n.x * c - n.y * s;
  let ny = n.x * s + n.y * c;
  out.normal = normalize(vec3f(nx, ny, n.z));
  out.shade = b.y;
  out.pos = paneProject(out.world);
  return out;
}

@fragment
fn boulderFs(v : BoulderVOut) -> @location(0) vec4f {
  let t = distance(v.world, frame.camPos.xyz);
  var col = biomeColour(v.world.xy, 2, t);
  let ndl = max(0.0, dot(normalize(v.normal), frame.sunDir.xyz));
  col *= 0.55 + 0.45 * ndl;
  col *= frame.sunTint.w;
  col *= gradeFilter(frame.grade.w);
  if (frame.features.x > 0.5) {
    let mixF = clamp((hazeDist(t) - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    col = mix(col, frame.fog.xyz / 255.0, mixF);
  }
  col = hdrGlare(col);
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;

export class FloraClump extends RenderClump {
  private readonly cone = new ConeGeometry(8);
  private readonly boulder = new BoulderGeometry();
  private readonly genPipeline: WgpuComputePipeline;
  private readonly renderPipeline: WgpuRenderPipeline;
  private readonly boulderPipeline: WgpuRenderPipeline;
  private readonly genLayout: WgpuBindGroupLayout;
  private readonly drawLayout: WgpuBindGroupLayout;
  readonly treeCountBuf: GpuBuffer;
  readonly boulderCountBuf: GpuBuffer;
  private readonly genGroup: WgpuBindGroup;
  private readonly indexGroup: WgpuBindGroup;
  private readonly boulderIndexGroup: WgpuBindGroup;
  private readonly drawGroup: WgpuBindGroup;
  private readonly boulderDrawGroup: WgpuBindGroup;
  private readonly instances: GpuBuffer;
  private readonly flags: GpuBuffer;
  private readonly boulders: GpuBuffer;
  private readonly boulderFlags: GpuBuffer;
  private readonly zeroWord = new Uint32Array(1);

  constructor(private readonly gpu: GpuDevice,
              canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout,
              private readonly tiles: TileIndexMap) {
    super("flora");
    const dev = gpu.device;

    // --- generation (compute) ----------------------------------------
    this.genLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 1, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 2, visibility: STAGE.COMPUTE,
          buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 4, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
      ],
    });
    this.genPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.genLayout],
      }),
      compute: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + WGSL_GROUND + GEN_WGSL,
        }),
        entryPoint: "floraGen",
      },
    });

    // --- draw (raster) ------------------------------------------------
    this.drawLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.VERTEX,
          buffer: { type: "read-only-storage" } },
      ],
    });
    this.renderPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.drawLayout],
      }),
      vertex: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + DRAW_WGSL,
        }),
        entryPoint: "treeVs",
        buffers: [
          { arrayStride: this.cone.stride, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ] },
          { arrayStride: 32, stepMode: "instance", attributes: [
            { shaderLocation: 2, offset: 0, format: "float32x4" },
            { shaderLocation: 3, offset: 16, format: "float32x4" },
          ] },
        ],
      },
      fragment: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + DRAW_WGSL,
        }),
        entryPoint: "treeFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });

    this.boulderPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, this.drawLayout],
      }),
      vertex: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + BOULDER_DRAW_WGSL,
        }),
        entryPoint: "boulderVs",
        buffers: [
          { arrayStride: this.boulder.stride, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ] },
          { arrayStride: 32, stepMode: "instance", attributes: [
            { shaderLocation: 2, offset: 0, format: "float32x4" },
            { shaderLocation: 3, offset: 16, format: "float32x4" },
          ] },
        ],
      },
      fragment: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + BOULDER_DRAW_WGSL,
        }),
        entryPoint: "boulderFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });

    // --- the instance set ---------------------------------------------
    this.instances = GpuBuffer.create(gpu, TREE_MAX * 32,
                                      BUF.STORAGE | BUF.VERTEX);
    this.flags = GpuBuffer.create(gpu, TREE_MAX * 4, BUF.STORAGE);
    this.treeCountBuf = GpuBuffer.create(gpu, 4, BUF.STORAGE
                                            | BUF.COPY_DST);
    this.boulders = GpuBuffer.create(gpu, 8192 * 32,
                                     BUF.STORAGE | BUF.VERTEX);
    this.boulderFlags = GpuBuffer.create(gpu, 8192 * 4, BUF.STORAGE);
    this.boulderCountBuf = GpuBuffer.create(gpu, 4, BUF.STORAGE
                                               | BUF.COPY_DST);
    const consts = new Float32Array([REGION, LATTICE, 0, 0]);
    const constsBuf = GpuBuffer.seeded(gpu, consts, BUF.STORAGE);
    this.genGroup = dev.createBindGroup({
      layout: this.genLayout,
      entries: [
        { binding: 0, resource: { buffer: this.instances.raw } },
        { binding: 1, resource: { buffer: this.treeCountBuf.raw } },
        { binding: 2, resource: { buffer: constsBuf.raw } },
        { binding: 3, resource: { buffer: this.boulders.raw } },
        { binding: 4, resource: { buffer: this.boulderCountBuf.raw } },
      ],
    });
    this.indexGroup = tiles.treeGroup(this.instances, this.flags,
                                      this.treeCountBuf);
    this.boulderIndexGroup = tiles.treeGroup(this.boulders,
                                             this.boulderFlags,
                                             this.boulderCountBuf);
    this.drawGroup = dev.createBindGroup({
      layout: this.drawLayout,
      entries: [
        { binding: 0, resource: { buffer: this.flags.raw } },
      ],
    });
    this.boulderDrawGroup = dev.createBindGroup({
      layout: this.drawLayout,
      entries: [
        { binding: 0, resource: { buffer: this.boulderFlags.raw } },
      ],
    });
  }

  override enqueueKernels(queue: KernelQueue): void {
    // reset the count (a zero write; the kernel counts live), then
    // plant, then index — queued in order, one compute pass
    this.gpu.queue.writeBuffer(this.treeCountBuf.raw, 0, this.zeroWord);
    this.gpu.queue.writeBuffer(this.boulderCountBuf.raw, 0, this.zeroWord);
    const cells = Math.ceil((2.0 * REGION) / LATTICE) + 2;
    const wg = Math.ceil(cells / 8);
    queue.enqueue(this.genPipeline, [this.group0, this.genGroup], [wg, wg, 1]);
    const idxWg = Math.ceil(TREE_MAX / 64);
    // phase 1: the tree index reads the trees the gen pass planted
    queue.enqueue(this.tiles.treeIndexPipeline,
                  [this.group0, this.indexGroup],
                  [idxWg, 1, 1], 1);
    const bIdxWg = Math.ceil(8192 / 64);
    queue.enqueue(this.tiles.treeIndexPipeline,
                  [this.group0, this.boulderIndexGroup],
                  [bIdxWg, 1, 1], 1);
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.group0);
    const indices = this.cone.indexBufferOf(this.gpu);
    if (indices !== null) {
      pass.setIndexBuffer(indices.raw, "uint32");
    }
    pass.setVertexBuffer(0, this.cone.vertexBufferOf(this.gpu).raw);
    pass.setVertexBuffer(1, this.instances.raw);
    pass.setBindGroup(1, this.drawGroup);
    // every slot draws; the flags collapse the empty/stale/hidden ones
    pass.drawIndexed(this.cone.indexCount, TREE_MAX);
    pass.setPipeline(this.boulderPipeline);
    pass.setBindGroup(0, this.group0);
    const bIndices = this.boulder.indexBufferOf(this.gpu);
    if (bIndices !== null) {
      pass.setIndexBuffer(bIndices.raw, "uint32");
    }
    pass.setVertexBuffer(0, this.boulder.vertexBufferOf(this.gpu).raw);
    pass.setVertexBuffer(1, this.boulders.raw);
    pass.setBindGroup(1, this.boulderDrawGroup);
    pass.drawIndexed(this.boulder.indexCount, 8192);
  }
}
