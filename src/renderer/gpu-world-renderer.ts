/**
 * GpuWorldRenderer — the pipeline's conductor (plan §1–3). One frame:
 *   1. the camera adopts the cockpit's pinhole (one-off CPU math) and
 *      the Frame uniform is written — everything else is GPU;
 *   2. the scene's clumps queue their kernels (terrain quad
 *      generation, flora planting, the tile index map) and the kernel
 *      queue flushes them as ONE compute pass;
 *   3. one render pass: sky, then the terrain's quad stream, then the
 *      flora's instanced cones — every conditional decided in kernels.
 *
 * Built entirely programmatically — every pipeline, bind group,
 * buffer, texture and pass is constructed here in code (plan §6, the
 * LightAndGeometry philosophy). Node's harness has no navigator.gpu:
 * `create` returns null and the cockpit keeps its CPU path.
 */
import { GpuDevice } from "../core/gpu-device";
import {
  FLARE_COMPONENT_BYTES, FLARE_COMPONENT_PAYLOAD_BYTES,
} from "../core/flare-texture";
import { FrameRecord, GpuBuffer, KernelQueue } from "../core/kernel-queue";
import { hash01v } from "../core/wgsl";
import { FloraClump } from "../kernels/flora-instances";
import type { FloraDetailBuffers } from "../kernels/flora-detail";
import { StructureClump, type StructureInstance } from "../kernels/structures";
import { TerrainClump } from "../kernels/terrain-quads";
import { TILE_PX, TileIndexMap } from "../kernels/tile-index";
import { WATER_MAP_PAYLOAD_BYTES } from "../kernels/water-tiles";
import type { ViewCamera } from "../scene/camera";
import { Light } from "../scene/light";
import { Scene } from "../scene/scene";
import { SkyClump } from "../scene/sky-clump";
import type {
  WgpuBindGroup, WgpuCanvasContext, WgpuCanvasElement,
  WgpuRenderPipeline, WgpuSampler, WgpuTexture, WgpuTextureView,
} from "../types";
import { BUF, STAGE, TEXU } from "../types";
import type { RenderFeatures } from "./features";
import { DEFAULT_FEATURES } from "./features";
import {
  DEFAULT_TIME_OF_DAY, GROUND_GRADE, SKY_MOODS,
  type SkyMood, type TimeOfDay,
} from "./time-of-day";
import {
  CRASH_FLOOR_EYE_M, type AircraftSpotLight, type WorldRenderer,
} from "./world-renderer";

/** The altitude rung for the shadow field's level selection. */
const SHADOW_ALT_PER_LEVEL = 125.0 * 0.3048;
const SHADOW_LEVELS = 6;
/** The CPU path's draw distance — kept as the uniform's K. */
const K = 24000.0;
/** The off-screen HDR render target format. */
const HDR_FORMAT = "rgba16float";
/** Glare is rendered 20 dB brighter than the scene's HDR exposure. */
const GLARE_BOOST = 10 ** (20 / 20);
/** Zeroed water-map header: disables the CFD contribution (analytic only). */
const ZERO_WATER_HEADER = new Float32Array(4);

/** Log a renderer validation/creation failure without assuming DOM libs
 *  (the Node harness has no console in its ambient types). */
function logRendererError(message: string, detail: unknown): void {
  const sink = (globalThis as {
    console?: { error?: (...args: unknown[]) => void };
  }).console;
  const text = detail instanceof Error
    ? detail.message
    : (detail as { message?: string } | null)?.message ?? detail;
  sink?.error?.(message, text);
}

/** The world data the renderer uploads: the land-use plan's height
 *  and biome channels (land.ts owns their generation — the pipeline
 *  stays app-agnostic). */
export interface WorldTextures {
  heights: Float32Array;   // 512², metres above level 0
  biomes: Uint8Array;      // 512², Biome values
  /** 512² RGBA8 smooth render weights: water, dry, rocky, forest. */
  smooth: Uint8Array;
  /** 512² R8 smooth bog terrain weight (0..1). */
  bogs: Uint8Array;
  /** 512² R8 normalized water depth (0 shallow, 1 deep). */
  depths: Uint8Array;
  /** T43 near-field copies evaluated on 60°/120° rotated lattices. */
  smooth60: Uint8Array;
  smooth120: Uint8Array;
  bogs60: Uint8Array;
  bogs120: Uint8Array;
  depths60: Uint8Array;
  depths120: Uint8Array;
  heights60: Float32Array;
  heights120: Float32Array;
  /** 128×128 secondary vector field (vx, vy) interleaved. */
  erosionMap: Float32Array;
  /** Optional final terrain height sampler (after erosion and hex
   *  near-field) used to seat objects on the rendered terrain. */
  heightAt?: (x: number, y: number, distance: number) => number;
}

/** Periodic value noise for the variation texture — land.ts's vnoise
 *  scheme (integer frequency wraps, so the texture tiles with its
 *  repeat address mode). */
function vnoise(u: number, v: number, freq: number,
                salt: number): number {
  const gx = u * freq;
  const gy = v * freq;
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const smooth = (t: number): number =>
    t * t * t * (t * (t * 6 - 15) + 10);
  const fx = smooth(gx - x0);
  const fy = smooth(gy - y0);
  const wrap = (i: number): number => i - Math.floor(i / freq) * freq;
  const n00 = hash01v(wrap(x0), wrap(y0), salt);
  const n10 = hash01v(wrap(x0 + 1), wrap(y0), salt);
  const n01 = hash01v(wrap(x0), wrap(y0 + 1), salt);
  const n11 = hash01v(wrap(x0 + 1), wrap(y0 + 1), salt);
  const a = n00 + (n10 - n00) * fx;
  const b = n01 + (n11 - n01) * fx;
  return a + (b - a) * fy;
}

const TONE_WGSL = /* wgsl */ `
struct Frame {
  viewProj : mat4x4f,
  camPos   : vec4f,
  right    : vec4f,
  up       : vec4f,
  fwd      : vec4f,
  params   : vec4f,
  sunDir   : vec4f,
  features : vec4f,
  zenith   : vec4f,
  fog      : vec4f,
  sunTint  : vec4f,
  extras   : vec4f,
  grade    : vec4f,
  glare    : vec4f,
  pane     : vec4f,
  eyeFwd   : vec4f,
  eyeRight : vec4f,
  eyeUp    : vec4f,
  flareCenter : vec4f,
  viewCenter : vec4f,
};

@group(0) @binding(0) var hdrTex : texture_2d<f32>;
@group(0) @binding(1) var hdrSamp : sampler;
@group(0) @binding(2) var<uniform> tone : vec4f;
@group(0) @binding(3) var<uniform> frame : Frame;

// Shared pane ray law (kept for GPU-side projection helpers; the 2D lens
// flare itself is drawn on the whole-panel flareCanvas, not per pixel).
fn paneRay(px : vec2f) -> vec3f {
  let W = frame.up.w;
  let f = frame.right.w;
  let C = frame.viewCenter.xy;
  if (abs(frame.pane.x) < 0.5) {
    let a = (px.x - C.x) / f;
    let b = (C.y - px.y) / f;
    return normalize(frame.fwd.xyz + a * frame.right.xyz
                                      + b * frame.up.xyz);
  }
  let paneSide = sign(frame.pane.x);
  let edgeTan = frame.pane.y;
  let azSpan = frame.pane.z;
  let t = px.x / W;
  let edgeAz = atan(edgeTan);
  let az = select(-(edgeAz + (1.0 - t) * azSpan),
                  edgeAz + t * azSpan, paneSide > 0.0);
  let b = (C.y - px.y) / f;
  return normalize(frame.fwd.xyz + tan(az) * frame.right.xyz
                                    + b * frame.up.xyz);
}

@vertex
fn toneVs(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4f {
  var corners = array<vec2f, 3>(
    vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corners[vi], 0.0, 1.0);
}

@fragment
fn toneFs(@builtin(position) frag : vec4f) -> @location(0) vec4f {
  let dims = vec2f(textureDimensions(hdrTex));
  let uv = frag.xy / dims;
  let exposure = max(tone.x, 0.0);
  var hdr = textureSample(hdrTex, hdrSamp, uv).rgb;
  let luma = dot(hdr, vec3f(0.2126, 0.7152, 0.0722));
  hdr = mix(vec3f(luma), hdr, frame.glare.z);
  hdr *= exposure;
  return vec4f(hdr, 1.0);
}
`;

const FLARE_WGSL = /* wgsl */ `
struct FlareUniforms {
  pane : vec4f,
  delta : vec4f,
};
@group(0) @binding(0) var<uniform> flare : FlareUniforms;

struct FlareVOut {
  @builtin(position) pos : vec4f,
  @location(0) local : vec2f,
  @location(1) @interpolate(flat) color : vec4f,
  @location(2) @interpolate(flat) shape : vec4f,
};

@vertex
fn flareVs(@builtin(vertex_index) vi : u32,
           @location(0) center : vec2f,
           @location(1) radius : vec2f,
           @location(2) color : vec4f,
           @location(3) shape : vec4f) -> FlareVOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let local = corners[vi];
  let rot = shape.y;
  let c = cos(rot);
  let s = sin(rot);
  let rx = local.x * radius.x;
  let ry = local.y * radius.y;
  let off = vec2f(rx * c - ry * s, rx * s + ry * c);
  let panel = center + off + flare.delta.xy;
  let uv = (panel - flare.pane.xy) / max(flare.pane.zw, vec2f(1.0));
  var out : FlareVOut;
  out.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.local = local;
  out.color = color;
  out.shape = shape;
  return out;
}

fn discStop(r : f32) -> f32 {
  if (r <= 0.45) { return 1.0 - (1.0 - 0.55) * (r / 0.45); }
  return 0.55 * (1.0 - (r - 0.45) / 0.55);
}

fn hollowStop(r : f32) -> f32 {
  if (r <= 0.32) { return 0.10 * (r / 0.32); }
  if (r <= 0.62) { return mix(0.10, 0.75, (r - 0.32) / 0.30); }
  if (r <= 0.82) { return mix(0.75, 0.30, (r - 0.62) / 0.20); }
  return 0.30 * (1.0 - (r - 0.82) / 0.18);
}

@fragment
fn flareFs(v : FlareVOut) -> @location(0) vec4f {
  let kind = i32(v.shape.x + 0.5);
  var a = 0.0;
  if (kind == 3) {
    let lx = abs(v.local.x);
    let ly = abs(v.local.y);
    if (lx >= 1.0 || ly >= 1.0) { discard; }
    a = (1.0 - lx) * (1.0 - ly * ly);
  } else {
    let r = length(v.local);
    if (r >= 1.0) { discard; }
    if (kind == 0) {
      a = discStop(r);
    } else if (kind == 1) {
      a = hollowStop(r);
    } else if (kind == 2) {
      let inner = v.shape.z;
      let t = (r - inner) / max(1e-4, 1.0 - inner);
      if (t < 0.0 || t > 1.0) { discard; }
      a = 1.0 - abs(2.0 * t - 1.0);
    }
  }
  let alpha = v.color.a * a;
  return vec4f(v.color.rgb * alpha, 0.0);
}
`;

export class GpuWorldRenderer implements WorldRenderer {
  private readonly queue = new KernelQueue();
  private readonly record = new FrameRecord();
  private readonly scene = new Scene();
  private readonly tiles: TileIndexMap;
  private readonly terrain: TerrainClump;
  private readonly structures: StructureClump;
  private readonly flora: FloraClump;
  private structureInstances: readonly StructureInstance[] = [];
  private readonly frameUniform: GpuBuffer;
  private readonly sun = Light.sun();
  private depthTexture: WgpuTexture | null = null;
  private depthView: WgpuTextureView | null = null;
  private hdrTexture: WgpuTexture | null = null;
  private hdrView: WgpuTextureView | null = null;
  private hdrGroup: WgpuBindGroup | null = null;
  private readonly tonePipeline: WgpuRenderPipeline;
  private readonly hdrLayout: ReturnType<GpuDevice["device"]["createBindGroupLayout"]>;
  private readonly hdrSampler: WgpuSampler;
  private readonly toneUniform: GpuBuffer;
  private readonly flarePipeline: WgpuRenderPipeline;
  private readonly flareLayout: ReturnType<GpuDevice["device"]["createBindGroupLayout"]>;
  private readonly flareUniform: GpuBuffer;
  private readonly flareGroup: WgpuBindGroup;
  private readonly flareVertexBuffer: GpuBuffer;
  private readonly flarePaneData =
    new Float32Array([0, 0, 1, 1, 0, 0, 0, 0]);
  private flareComponentCount = 0;
  private fbW = 0;
  private fbH = 0;
  private lost = false;
  private features: RenderFeatures = { ...DEFAULT_FEATURES };
  /** The sky's mood — noon by default (the classic look, exactly). */
  private mood: SkyMood = SKY_MOODS[DEFAULT_TIME_OF_DAY];
  /** The pilot's iris this frame — 1.0 wide open (the uniform's
   *  extras.y; the whole world scales by it). */
  private exposure = 1.0;
  private glare = 0.0;
  private brightness = 1.0;
  private renderRange = 2.4;
  private flareMode = 2;
  private flareAlign = -1.0;
  private flareScale = 1.0;
  private flareCenter: readonly [number, number, number] | null = null;
  private aircraftLights: readonly AircraftSpotLight[] = [];
  private readonly erosionBuffer: GpuBuffer;
  private readonly waterTileBuffer: GpuBuffer;

  private constructor(private readonly gpu: GpuDevice,
                       private readonly canvas: WgpuCanvasElement,
                       private readonly context: WgpuCanvasContext,
                       private readonly format: string,
                       world: WorldTextures) {
    const dev = gpu.device;
    this.frameUniform = GpuBuffer.create(gpu, FrameRecord.BYTES,
                                         BUF.UNIFORM | BUF.COPY_DST);
    this.waterTileBuffer = GpuBuffer.create(gpu, WATER_MAP_PAYLOAD_BYTES,
      BUF.STORAGE | BUF.COPY_DST);

    // --- the world's three textures, uploaded once -------------------
    const allStages = STAGE.VERTEX | STAGE.FRAGMENT | STAGE.COMPUTE;
    const heightTexture = dev.createTexture({
      size: { width: 512, height: 512 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(heightTexture, world.heights, 512 * 4, 512, 512);
    const biomeTexture = dev.createTexture({
      size: { width: 512, height: 512 },
      format: "r8uint",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(biomeTexture, world.biomes, 512, 512, 512);
    const smoothTexture = dev.createTexture({
      size: { width: 512, height: 512 },
      format: "rgba8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(smoothTexture, world.smooth, 512 * 4, 512, 512);
    const bogTexture = dev.createTexture({
      size: { width: 512, height: 512 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(bogTexture, world.bogs, 512, 512, 512);
    const depthTexture = dev.createTexture({
      size: { width: 512, height: 512 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(depthTexture, world.depths, 512, 512, 512);
    const height60Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(height60Texture, world.heights60, 768 * 4, 768, 768);
    const height120Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(height120Texture, world.heights120, 768 * 4, 768, 768);
    this.erosionBuffer = GpuBuffer.seeded(gpu, world.erosionMap, BUF.STORAGE);
    const smooth60Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "rgba8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(smooth60Texture, world.smooth60, 768 * 4, 768, 768);
    const smooth120Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "rgba8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(smooth120Texture, world.smooth120, 768 * 4, 768, 768);
    const bog60Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(bog60Texture, world.bogs60, 768, 768, 768);
    const bog120Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(bog120Texture, world.bogs120, 768, 768, 768);
    const depth60Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(depth60Texture, world.depths60, 768, 768, 768);
    const depth120Texture = dev.createTexture({
      size: { width: 768, height: 768 },
      format: "r8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(depth120Texture, world.depths120, 768, 768, 768);
    const noiseTexture = dev.createTexture({
      size: { width: 256, height: 256 },
      format: "rgba8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(noiseTexture, this.noiseData(), 256 * 4, 256, 256);

    // --- group 0: the frame uniform + the world's textures ------------
    const group0Layout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: allStages,
          buffer: { type: "uniform" } },
        { binding: 1, visibility: allStages,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 2, visibility: allStages,
          texture: { sampleType: "uint" } },
        { binding: 3, visibility: STAGE.FRAGMENT,
          texture: { sampleType: "float" } },
        { binding: 4, visibility: allStages,
          sampler: { type: "filtering" } },
        { binding: 5, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 6, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 7, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 8, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 9, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 10, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 11, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 12, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 13, visibility: allStages,
          texture: { sampleType: "float" } },
        { binding: 14, visibility: allStages,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 15, visibility: allStages,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 16, visibility: allStages,
          buffer: { type: "read-only-storage" } },
        { binding: 17, visibility: allStages,
          buffer: { type: "read-only-storage" } },
      ],
    });
    const group0 = dev.createBindGroup({
      layout: group0Layout,
      entries: [
        { binding: 0, resource: { buffer: this.frameUniform.raw } },
        { binding: 1, resource: heightTexture.createView() },
        { binding: 2, resource: biomeTexture.createView() },
        { binding: 3, resource: noiseTexture.createView() },
        { binding: 4,
          resource: dev.createSampler({
            addressModeU: "repeat", addressModeV: "repeat",
            magFilter: "linear", minFilter: "linear",
          }) },
        { binding: 5, resource: smoothTexture.createView() },
        { binding: 6, resource: depthTexture.createView() },
        { binding: 7, resource: bogTexture.createView() },
        { binding: 8, resource: smooth60Texture.createView() },
        { binding: 9, resource: smooth120Texture.createView() },
        { binding: 10, resource: bog60Texture.createView() },
        { binding: 11, resource: bog120Texture.createView() },
        { binding: 12, resource: depth60Texture.createView() },
        { binding: 13, resource: depth120Texture.createView() },
        { binding: 14, resource: height60Texture.createView() },
        { binding: 15, resource: height120Texture.createView() },
        { binding: 16, resource: { buffer: this.erosionBuffer.raw } },
        { binding: 17, resource: { buffer: this.waterTileBuffer.raw } },
      ],
    });

    // --- the HDR tone-map pass: rgba16float world -> canvas -----------
    this.hdrLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.FRAGMENT,
          texture: { sampleType: "float" } },
        { binding: 1, visibility: STAGE.FRAGMENT,
          sampler: { type: "filtering" } },
        { binding: 2, visibility: STAGE.FRAGMENT,
          buffer: { type: "uniform" } },
        { binding: 3, visibility: STAGE.FRAGMENT,
          buffer: { type: "uniform" } },
      ],
    });
    this.toneUniform = GpuBuffer.create(gpu, 16,
      BUF.UNIFORM | BUF.COPY_DST);
    this.hdrSampler = dev.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      magFilter: "linear", minFilter: "linear",
    });
    this.flareLayout = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.VERTEX,
          buffer: { type: "uniform" } },
      ],
    });
    this.flareUniform = GpuBuffer.create(gpu, 32,
      BUF.UNIFORM | BUF.COPY_DST);
    this.flareGroup = dev.createBindGroup({
      layout: this.flareLayout,
      entries: [
        { binding: 0, resource: { buffer: this.flareUniform.raw } },
      ],
    });
    this.flareVertexBuffer = GpuBuffer.create(gpu,
      FLARE_COMPONENT_PAYLOAD_BYTES, BUF.VERTEX | BUF.COPY_DST);
    this.flarePipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [this.flareLayout],
      }),
      vertex: {
        module: dev.createShaderModule({ code: FLARE_WGSL }),
        entryPoint: "flareVs",
        buffers: [
          { arrayStride: FLARE_COMPONENT_BYTES, stepMode: "instance",
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float16x2" },
              { shaderLocation: 1, offset: 4, format: "float16x2" },
              { shaderLocation: 2, offset: 8, format: "float16x4" },
              { shaderLocation: 3, offset: 16, format: "float16x4" },
            ] },
        ],
      },
      fragment: {
        module: dev.createShaderModule({ code: FLARE_WGSL }),
        entryPoint: "flareFs",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "one", dstFactor: "one", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
          },
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
    }) as unknown as WgpuRenderPipeline;
    this.tonePipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [this.hdrLayout],
      }),
      vertex: {
        module: dev.createShaderModule({ code: TONE_WGSL }),
        entryPoint: "toneVs",
      },
      fragment: {
        module: dev.createShaderModule({ code: TONE_WGSL }),
        entryPoint: "toneFs",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    }) as unknown as WgpuRenderPipeline;

    // --- the scene: sky, terrain, flora — the clump order IS the
    //     draw order -----------------------------------------------------
    this.tiles = new TileIndexMap(gpu, group0Layout);
    this.scene.setLights([this.sun]);
    this.scene.addClump(
      new SkyClump(gpu, HDR_FORMAT, group0, group0Layout));
    this.terrain = new TerrainClump(gpu, HDR_FORMAT, group0,
                                    group0Layout, this.tiles);
    this.scene.addClump(this.terrain);
    this.structures = new StructureClump(gpu, HDR_FORMAT, group0,
                                        group0Layout);
    this.scene.addClump(this.structures);
    this.flora = new FloraClump(gpu, HDR_FORMAT, group0, group0Layout,
                                this.tiles, world);
    this.scene.addClump(this.flora);
  }

  /** Acquire the device and build the pipeline, or null when WebGPU
   *  is unavailable (headless Node, older browsers) — the caller then
   *  keeps the CPU path. Never throws. A `shared` device (another
   *  renderer's, e.g. the side viewports') is reused instead of
   *  acquiring a new one: one device, many canvases. */
  static async create(canvas: WgpuCanvasElement | null,
                      world: WorldTextures,
                      shared?: GpuDevice | null):
    Promise<GpuWorldRenderer | null> {
    if (canvas === null) {
      return null;
    }
    const gpu = shared !== null && shared !== undefined
      ? shared
      : await GpuDevice.create();
    if (gpu === null) {
      return null;
    }
    const context = canvas.getContext("webgpu");
    if (context === null) {
      return null;
    }
    const device = gpu.device;
    const scoped = typeof device.pushErrorScope === "function"
      && typeof device.popErrorScope === "function";
    if (scoped) {
      device.pushErrorScope!("validation");
    }
    const popValidation = async (): Promise<unknown> => {
      if (!scoped) {
        return null;
      }
      try {
        return await device.popErrorScope!();
      } catch {
        return null;
      }
    };
    try {
      const format = gpu.canvasFormat;
      context.configure({ device, format, alphaMode: "opaque" });
      const renderer = new GpuWorldRenderer(gpu, canvas, context, format,
                                            world);
      const validationError = await popValidation();
      if (validationError !== null && validationError !== undefined) {
        logRendererError(
          "GpuWorldRenderer: WebGPU validation error; falling back to CPU",
          validationError);
        return null;
      }
      gpu.onLost(() => {
        renderer.lost = true;               // ready flips: CPU fallback
      });
      return renderer;
    } catch (error) {
      await popValidation();
      logRendererError(
        "GpuWorldRenderer: renderer creation failed; falling back to CPU",
        error);
      return null;
    }
  }

  get ready(): boolean {
    return !this.lost && this.gpu.ready;
  }

  /** The device this renderer runs on — the side viewports' own
   *  renderers are created on it (one device, many canvases). */
  get gpuDevice(): GpuDevice {
    return this.gpu;
  }

  /** The toolbar's toggles (plan §5) — read into the frame uniform. */
  setFeatures(features: RenderFeatures): void {
    this.features = { ...features };
  }

  /** Upload the next water heightmap published by the Water CFD Thread ring. */
  setWaterMap(map: Float32Array): void {
    if (!this.ready || map.byteLength > WATER_MAP_PAYLOAD_BYTES) {
      return;
    }
    this.gpu.queue.writeBuffer(this.waterTileBuffer.raw, 0, map);
  }

  /** Clear the CFD water map so only the procedural water renders. */
  clearWaterMap(): void {
    if (!this.ready) {
      return;
    }
    this.gpu.queue.writeBuffer(this.waterTileBuffer.raw, 0, ZERO_WATER_HEADER);
  }

  /** Upload the next Flare Renderer Worker half-float component records. */
  setFlareComponents(bytes: Uint8Array, count: number): void {
    if (!this.ready) {
      return;
    }
    this.flareComponentCount = Math.max(0, Math.min(
      Math.floor(count), Math.floor(FLARE_COMPONENT_PAYLOAD_BYTES
        / FLARE_COMPONENT_BYTES)));
    if (this.flareComponentCount > 0
        && bytes.byteLength >= FLARE_COMPONENT_PAYLOAD_BYTES) {
      this.gpu.queue.writeBuffer(this.flareVertexBuffer.raw, 0, bytes);
    }
  }

  /** Which panel pixel rectangle this renderer's canvas covers. */
  setFlarePane(x: number, y: number, width: number, height: number): void {
    this.flarePaneData[0] = x;
    this.flarePaneData[1] = y;
    this.flarePaneData[2] = width;
    this.flarePaneData[3] = height;
  }

  /** Main-thread sun alignment offset: targetSun - flareImageSun (panel px). */
  setFlareDelta(dx: number, dy: number): void {
    this.flarePaneData[4] = dx;
    this.flarePaneData[5] = dy;
  }

  /** The time-of-day dropdown: the mood the uniform carries. */
  setTimeOfDay(tod: TimeOfDay): void {
    this.mood = SKY_MOODS[tod];
  }

  /** The pilot's iris: the exposure every clump's shader scales by. */
  setExposure(level: number): void {
    this.exposure = level;
  }

  setGlare(level: number): void {
    this.glare = Math.max(0.0, Math.min(1.0, level));
  }

  setBrightness(level: number): void {
    this.brightness = Math.max(0.01, Math.min(10.0, level));
  }

  setRenderRange(scale: number): void {
    this.renderRange = Math.max(0.1, Math.min(4.0,
      Number.isFinite(scale) ? scale : 1.0));
  }

  setAircraftLights(lights: readonly AircraftSpotLight[]): void {
    this.aircraftLights = lights;
  }

  setStructures(instances: readonly StructureInstance[]): void {
    this.structureInstances = instances;
  }

  /** Worker-generated near-field L-system detail buffers (null falls back
   *  to the local CPU generator). */
  setFloraDetail(buffers: FloraDetailBuffers | null): void {
    this.flora.setFloraDetail(buffers);
  }

  setFlare(mode: number): void {
    this.flareMode = Math.max(0, Math.min(2, Math.round(mode)));
  }

  setFlareAlign(align: number): void {
    this.flareAlign = align;
  }

  setFlareScale(scale: number): void {
    this.flareScale = Math.max(0.0, Math.min(2.5,
      Number.isFinite(scale) ? scale : 0.0));
  }

  setFlareCenter(direction: readonly [number, number, number]): void {
    this.flareCenter = direction;
  }

  get featuresOf(): RenderFeatures {
    return { ...this.features };
  }

  renderFrame(cam: ViewCamera, eyeHeight: number): void {
    if (!this.ready) {
      return;
    }
    // One frame in flight at a time on the shared device: skip while the
    // previous frame's GPU work is still running instead of queueing.
    if (!this.gpu.claimFrame()) {
      return;
    }
    this.resize();
    // the camera adopts this frame's pinhole in FRAMEBUFFER units: the
    // focal scales from CSS px, and the record's W/H follow it — the VP
    // and every screen-space law share one consistent space
    const scaleX = this.fbW / Math.max(1, cam.W);
    const scaleY = this.fbH / Math.max(1, cam.H);
    const focalFb = cam.f * scaleX;
    const cxFb = cam.cx * scaleX;
    const cyFb = cam.cy * scaleY;
    this.scene.camera.adopt(
      { ...cam, f: focalFb, cx: cxFb, cy: cyFb,
        W: this.fbW, H: this.fbH }, focalFb);
    // the shadow field's altitude level from the eye height
    const eyeLevel = Math.max(0.0, Math.min(SHADOW_LEVELS - 1.0,
      Math.log2(Math.max(eyeHeight, 1e-6) / SHADOW_ALT_PER_LEVEL)));
    const pos = this.scene.camera.position;
    const now = (globalThis.performance?.now?.() ?? Date.now()) / 1000.0;
    this.flora.setCamera([pos[0], pos[1], pos[2]], now);
    this.terrain.setRenderRange(this.renderRange);
    this.record.viewProj = this.scene.camera.viewProj;
    this.record.setCamPos([pos[0], pos[1], pos[2]], this.terrain.nearHalf);
    this.record.setRight([cam.rx, cam.ry, cam.rz], focalFb);
    this.record.setUp([cam.ux, cam.uy, cam.uz], this.fbW);
    this.record.setFwd([cam.fx, cam.fy, cam.fz], this.fbH);
    this.record.setParams(K, Math.ceil(this.fbW / TILE_PX),
                          Math.ceil(this.fbH / TILE_PX), TILE_PX);
    this.record.setSunDir(this.mood.sunDir);
    this.terrain.setShadow(eyeLevel, this.mood.sunDir,
                           this.features.sunShadows);
    this.record.setFeatures([
      this.features.haze ? 1 : 0, this.features.relief ? 1 : 0,
      this.features.sunShadows ? 1 : 0,
      this.terrain.shadowBlendFactor,
    ]);
    this.record.setHexTerrain(this.features.hexTerrain);
    this.record.setErosion(this.features.erosion);
    this.record.setLSystems(this.features.lsystems);
    this.flora.setLSystems(this.features.lsystems);
    this.record.setZenith(this.mood.zenith, this.mood.discSize);
    this.record.setFog(this.mood.fog, this.mood.brightness);
    this.record.setSunTint(this.mood.disc, this.mood.ambient);
    this.record.setExtras(this.renderRange,
                          this.exposure,
                          eyeHeight < CRASH_FLOOR_EYE_M ? 1 : 0);
    this.record.setGrade(this.mood.grade, GROUND_GRADE);
    this.record.setGlare(this.glare, GLARE_BOOST, this.mood.saturation, now);
    const curvedSide = cam.curvedSide ?? 0;
    this.record.setPane(curvedSide,
      curvedSide === 0 ? 0.0 : (cam.curvedEdgeTan ?? 0.0),
      curvedSide === 0 ? 0.0 : (cam.curvedSpan ?? 0.0),
      this.flareScale);
    this.record.setEyeAxes(
      cam.eyeForward ?? [cam.fx, cam.fy, cam.fz],
      cam.eyeRight ?? [cam.rx, cam.ry, cam.rz],
      cam.eyeUp ?? [cam.ux, cam.uy, cam.uz]);
    this.record.setFlareCenter(this.flareCenter ?? this.mood.sunDir);
    this.record.setViewCenter(cxFb, cyFb);
    this.record.setAircraftLights(this.aircraftLights);
    this.structures.setInstances(this.structureInstances);
    this.gpu.queue.writeBuffer(this.frameUniform.raw, 0,
                               this.record.data);
    this.gpu.queue.writeBuffer(this.toneUniform.raw, 0,
      new Float32Array([this.brightness, this.flareMode,
                        this.flareAlign, 0.0]));
    this.gpu.queue.writeBuffer(this.flareUniform.raw, 0,
      this.flarePaneData);
    this.tiles.clear();

    // phase one: the kernel queue — generation + the index map, one
    // compute pass; phase two: the one render pass, clumps in order
    const encoder = this.gpu.device.createCommandEncoder();
    this.scene.generate(this.queue, encoder);
    const hdrView = this.hdrView as WgpuTextureView;
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: hdrView,
        clearValue: { r: 0.72, g: 0.78, b: 0.84, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthView as WgpuTextureView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    this.scene.draw(pass);
    pass.end();
    const tonePass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    tonePass.setPipeline(this.tonePipeline);
    tonePass.setBindGroup(0, this.hdrGroup as WgpuBindGroup);
    tonePass.draw(3);
    if (this.flareComponentCount > 0) {
      tonePass.setPipeline(this.flarePipeline);
      tonePass.setBindGroup(0, this.flareGroup);
      tonePass.setVertexBuffer(0, this.flareVertexBuffer.raw);
      tonePass.draw(6, this.flareComponentCount);
    }
    tonePass.end();
    this.gpu.queue.submit([encoder.finish()]);
  }

  /** Match the canvas's framebuffer to its client size (dpr-aware),
   *  recreating the depth attachment when it changes. */
  private resize(): void {
    const dpr = (globalThis as { devicePixelRatio?: number })
      .devicePixelRatio ?? 1;
    const w = Math.max(2, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.round(this.canvas.clientHeight * dpr));
    if (w === this.fbW && h === this.fbH) {
      return;
    }
    this.fbW = w;
    this.fbH = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.depthTexture?.destroy();
    this.depthTexture = this.gpu.device.createTexture({
      size: { width: w, height: h },
      format: "depth24plus",
      usage: TEXU.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();
    this.hdrTexture?.destroy();
    this.hdrTexture = this.gpu.device.createTexture({
      size: { width: w, height: h },
      format: HDR_FORMAT,
      usage: TEXU.RENDER_ATTACHMENT | TEXU.TEXTURE_BINDING,
    });
    this.hdrView = this.hdrTexture.createView();
    this.hdrGroup = this.gpu.device.createBindGroup({
      layout: this.hdrLayout,
      entries: [
        { binding: 0, resource: this.hdrView },
        { binding: 1, resource: this.hdrSampler },
        { binding: 2, resource: { buffer: this.toneUniform.raw } },
        { binding: 3, resource: { buffer: this.frameUniform.raw } },
      ],
    });
  }

  /** One texture's one-off upload: staging buffer → copy → submit. */
  private upload(texture: WgpuTexture, data: ArrayBufferView,
                  bytesPerRow: number, width: number, height: number): void {
    const staging = GpuBuffer.seeded(this.gpu, data, BUF.COPY_SRC);
    const encoder = this.gpu.device.createCommandEncoder();
    encoder.copyBufferToTexture(
      { buffer: staging.raw, bytesPerRow },
      { texture },
      { width, height });
    this.gpu.queue.submit([encoder.finish()]);
    staging.destroy();
  }

  /** The variation texture (256², tileable): broad mottle in r, fine
   *  grain in g, per-texel dither in b — the noise layer the terrain
   *  and canopy shaders sample (plan §3's GPU biome variation). */
  private noiseData(): Uint8Array {
    const n = 256;
    const data = new Uint8Array(n * n * 4);
    for (let y = 0; y < n; y++) {
      const v = (y + 0.5) / n;
      for (let x = 0; x < n; x++) {
        const u = (x + 0.5) / n;
        const i = (y * n + x) * 4;
        data[i] = Math.round(255 * vnoise(u, v, 8, 101));
        data[i + 1] = Math.round(255 * vnoise(u, v, 16, 102));
        data[i + 2] = Math.round(255 * hash01v(x, y, 103));
        data[i + 3] = 255;
      }
    }
    return data;
  }
}
