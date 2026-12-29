/**
 * StructureClump — the solid built world: control-tower boxes, hamlet
 * house walls + ridge roofs and airport floodlight poles/lamp heads.
 * Every instance is a depth-tested 3D primitive in the SAME HDR pass
 * as the terrain and flora, so hills, trees and buildings occlude one
 * another in the depth buffer instead of a 2D painter overlay.
 *
 * The app supplies world-space instances each frame; this clump owns
 * the GPU pipelines (unit box + unit gable prism), the instance buffer
 * and the depth state. Instance records are 48 bytes: base centre and
 * height, footprint and kind, linear RGB.
 */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/kernel-queue";
import { WGSL_COMMON } from "../core/wgsl";
import { BoxGeometry } from "../geometries/box";
import { GableGeometry } from "../geometries/gable";
import { RenderClump } from "../scene/scene";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuRenderPassEncoder,
  WgpuRenderPipeline,
} from "../types";
import { BUF } from "../types";
import { FAR_HALF } from "./terrain-quads";

/** One solid primitive: base-centre (x, y, z), footprint w×d, height h,
 *  linear RGB and kind (0 box, 1 gable ridge along x, 2 ridge along y). */
export interface StructureInstance {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly w: number;
  readonly d: number;
  readonly h: number;
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly kind: 0 | 1 | 2;
}

/** Capacity of the per-frame instance buffer. */
export const STRUCTURE_MAX = 512;
const FLOATS_PER_INSTANCE = 12;
const STRIDE = FLOATS_PER_INSTANCE * 4;

const STRUCTURE_WGSL = /* wgsl */ `
struct SolidVOut {
  @builtin(position) pos : vec4f,
  @location(0) world : vec3f,
  @location(1) normal : vec3f,
  @location(2) colour : vec3f,
};

@fragment
fn solidFs(v : SolidVOut) -> @location(0) vec4f {
  let t = distance(v.world, frame.camPos.xyz);
  let ndl = max(0.0, dot(normalize(v.normal), frame.sunDir.xyz));
  var col = v.colour * (0.58 + 0.52 * ndl);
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

@vertex
fn boxVs(@location(0) p : vec3f,
         @location(1) n : vec3f,
         @location(2) a : vec4f,   // x, y, base z, height
         @location(3) b : vec4f,   // w, d, kind, pad
         @location(4) c : vec4f) -> SolidVOut { // r, g, b, pad
  var out : SolidVOut;
  if (b.z > 0.5) {
    out.pos = vec4f(0.0, 0.0, 0.5, 1.0);
    out.world = vec3f(0.0);
    out.normal = vec3f(0.0, 0.0, 1.0);
    out.colour = vec3f(0.0);
    return out;
  }
  out.world = vec3f(a.x + p.x * b.x, a.y + p.y * b.y,
                    a.z + (p.z + 0.5) * a.w);
  out.normal = n;
  out.colour = c.xyz;
  out.pos = paneProject(out.world);
  return out;
}

@vertex
fn gableVs(@location(0) p : vec3f,
           @location(1) n : vec3f,
           @location(2) a : vec4f,
           @location(3) b : vec4f,
           @location(4) c : vec4f) -> SolidVOut {
  var out : SolidVOut;
  if (b.z < 0.5) {
    out.pos = vec4f(0.0, 0.0, 0.5, 1.0);
    out.world = vec3f(0.0);
    out.normal = vec3f(0.0, 0.0, 1.0);
    out.colour = vec3f(0.0);
    return out;
  }
  var local = vec3f(p.x * b.x, p.y * b.y, p.z * a.w);
  var nrm = n;
  if (b.z > 1.5) {
    // Ridge along y: swap the unit prism's x/y (footprint stays w×d).
    local = vec3f(p.y * b.x, p.x * b.y, p.z * a.w);
    nrm = vec3f(n.y, n.x, n.z);
  }
  out.world = vec3f(a.x + local.x, a.y + local.y, a.z + local.z);
  out.normal = nrm;
  out.colour = c.xyz;
  out.pos = paneProject(out.world);
  return out;
}
`;

export class StructureClump extends RenderClump {
  private readonly box = new BoxGeometry();
  private readonly gable = new GableGeometry();
  private readonly boxPipeline: WgpuRenderPipeline;
  private readonly gablePipeline: WgpuRenderPipeline;
  private readonly instances: GpuBuffer;
  private readonly staging = new Float32Array(
    STRUCTURE_MAX * FLOATS_PER_INSTANCE);
  private count = 0;

  constructor(private readonly gpu: GpuDevice,
              canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout) {
    super("structures");
    const dev = gpu.device;
    const instanceLayout = {
      arrayStride: STRIDE,
      stepMode: "instance",
      attributes: [
        { shaderLocation: 2, offset: 0, format: "float32x4" },
        { shaderLocation: 3, offset: 16, format: "float32x4" },
        { shaderLocation: 4, offset: 32, format: "float32x4" },
      ],
    };
    const vertexModule = dev.createShaderModule({
      code: WGSL_COMMON + STRUCTURE_WGSL,
    });
    const pipelineOf = (entryPoint: string, geometryStride: number):
        WgpuRenderPipeline => dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout],
      }),
      vertex: {
        module: vertexModule,
        entryPoint,
        buffers: [
          { arrayStride: geometryStride, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ] },
          instanceLayout,
        ],
      },
      fragment: {
        module: vertexModule,
        entryPoint: "solidFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    }) as unknown as WgpuRenderPipeline;
    this.boxPipeline = pipelineOf("boxVs", this.box.stride);
    this.gablePipeline = pipelineOf("gableVs", this.gable.stride);
    this.instances = GpuBuffer.create(gpu, STRUCTURE_MAX * STRIDE,
                                      BUF.VERTEX | BUF.COPY_DST);
  }

  /** Replace this frame's solid instances (the renderer calls this
   *  before the frame is submitted). */
  setInstances(instances: readonly StructureInstance[]): void {
    const n = Math.min(instances.length, STRUCTURE_MAX);
    this.count = n;
    for (let i = 0; i < n; i++) {
      const it = instances[i]!;
      const o = i * FLOATS_PER_INSTANCE;
      this.staging[o] = it.x;
      this.staging[o + 1] = it.y;
      this.staging[o + 2] = it.z;
      this.staging[o + 3] = it.h;
      this.staging[o + 4] = it.w;
      this.staging[o + 5] = it.d;
      this.staging[o + 6] = it.kind;
      this.staging[o + 7] = 0;
      this.staging[o + 8] = it.r;
      this.staging[o + 9] = it.g;
      this.staging[o + 10] = it.b;
      this.staging[o + 11] = 0;
    }
    if (n > 0) {
      this.gpu.queue.writeBuffer(this.instances.raw, 0,
        this.staging.subarray(0, n * FLOATS_PER_INSTANCE));
    }
  }

  override enqueueKernels(): void {
    // static per-frame instances: no compute generation needed
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    if (this.count <= 0) {
      return;
    }
    pass.setBindGroup(0, this.group0);
    pass.setPipeline(this.boxPipeline);
    const boxIndices = this.box.indexBufferOf(this.gpu);
    if (boxIndices !== null) {
      pass.setIndexBuffer(boxIndices.raw, "uint32");
    }
    pass.setVertexBuffer(0, this.box.vertexBufferOf(this.gpu).raw);
    pass.setVertexBuffer(1, this.instances.raw);
    pass.drawIndexed(this.box.indexCount, this.count);
    pass.setPipeline(this.gablePipeline);
    const gableIndices = this.gable.indexBufferOf(this.gpu);
    if (gableIndices !== null) {
      pass.setIndexBuffer(gableIndices.raw, "uint32");
    }
    pass.setVertexBuffer(0, this.gable.vertexBufferOf(this.gpu).raw);
    pass.setVertexBuffer(1, this.instances.raw);
    pass.drawIndexed(this.gable.indexCount, this.count);
  }
}
