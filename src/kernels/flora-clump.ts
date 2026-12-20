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
import { GpuBuffer } from "../core/gpu-buffer";
import type { KernelQueue } from "../core/kernel-queue";
import { WGSL_CHECKER, WGSL_COMMON } from "../core/wgsl";
import { ConeGeometry } from "../geometries/cone";
import { RenderClump } from "../scene/render-clump";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline,
  WgpuRenderPassEncoder, WgpuRenderPipeline,
  WgpuRenderPipelineDescriptor,
} from "../types";
import { BUF, STAGE } from "../types";
import { LATTICE, REGION, TREE_MAX } from "./flora-shape";
import { WGSL_FLORA_DRAW, WGSL_FLORA_GEN } from "./flora-wgsl";
import type { TileIndexMap } from "./tile-index-map";

export class FloraClump extends RenderClump {
  private readonly cone = new ConeGeometry(8);
  private readonly genPipeline: WgpuComputePipeline;
  private readonly renderPipeline: WgpuRenderPipeline;
  private readonly genLayout: WgpuBindGroupLayout;
  private readonly drawLayout: WgpuBindGroupLayout;
  readonly treeCountBuf: GpuBuffer;
  private readonly genGroup: WgpuBindGroup;
  private readonly indexGroup: WgpuBindGroup;
  private readonly drawGroup: WgpuBindGroup;
  private readonly instances: GpuBuffer;
  private readonly flags: GpuBuffer;
  private readonly zeroWord = new Uint32Array(1);

  constructor(private readonly gpu: GpuDevice,
              canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout,
              private readonly tiles: TileIndexMap) {
    super("flora");
    const dev = gpu.device;
    this.genLayout = FloraClump.createGenLayout(dev);
    this.genPipeline = FloraClump.createGenPipeline(
      dev, group0Layout, this.genLayout);
    this.drawLayout = FloraClump.createDrawLayout(dev);
    this.renderPipeline = FloraClump.createRenderPipeline(
      dev, canvasFormat, group0Layout, this.drawLayout, this.cone.stride);
    this.instances = GpuBuffer.create(gpu, TREE_MAX * 32,
                                      BUF.STORAGE | BUF.VERTEX);
    this.flags = GpuBuffer.create(gpu, TREE_MAX * 4, BUF.STORAGE);
    this.treeCountBuf = GpuBuffer.create(gpu, 4,
                                         BUF.STORAGE | BUF.COPY_DST);
    this.genGroup = FloraClump.createGenGroup(
      gpu, this.genLayout, this.instances, this.treeCountBuf);
    this.indexGroup = tiles.treeGroup(this.instances, this.flags,
                                      this.treeCountBuf);
    this.drawGroup = FloraClump.createDrawGroup(
      dev, this.drawLayout, this.flags);
  }

  override enqueueKernels(queue: KernelQueue): void {
    // reset the count (a zero write; the kernel counts live), then
    // plant, then index — queued in order, one compute pass
    this.gpu.queue.writeBuffer(this.treeCountBuf.raw, 0, this.zeroWord);
    this.enqueueGeneration(queue);
    this.enqueueIndex(queue);
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.group0);
    this.bindGeometry(pass);
    pass.setBindGroup(1, this.drawGroup);
    // every slot draws; the flags collapse the empty/stale/hidden ones
    pass.drawIndexed(this.cone.indexCount, TREE_MAX);
  }

  private enqueueGeneration(queue: KernelQueue): void {
    const cells = Math.ceil((2.0 * REGION) / LATTICE) + 2;
    const wg = Math.ceil(cells / 8);
    queue.enqueue(this.genPipeline, [this.group0, this.genGroup], [wg, wg, 1]);
  }

  private enqueueIndex(queue: KernelQueue): void {
    const idxWg = Math.ceil(TREE_MAX / 64);
    // phase 1: the tree index reads the trees the gen pass planted
    queue.enqueue(this.tiles.treeIndexPipeline,
                  [this.group0, this.indexGroup],
                  [idxWg, 1, 1], 1);
  }

  private bindGeometry(pass: WgpuRenderPassEncoder): void {
    const indices = this.cone.indexBufferOf(this.gpu);
    if (indices !== null) {
      pass.setIndexBuffer(indices.raw, "uint32");
    }
    pass.setVertexBuffer(0, this.cone.vertexBufferOf(this.gpu).raw);
    pass.setVertexBuffer(1, this.instances.raw);
  }

  private static createGenLayout(dev: GpuDevice["device"]):
      WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 1, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 2, visibility: STAGE.COMPUTE,
          buffer: { type: "read-only-storage" } },
      ],
    });
  }

  private static createDrawLayout(dev: GpuDevice["device"]):
      WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.VERTEX,
          buffer: { type: "read-only-storage" } },
      ],
    });
  }

  private static createGenPipeline(dev: GpuDevice["device"],
                                   group0Layout: WgpuBindGroupLayout,
                                   genLayout: WgpuBindGroupLayout):
      WgpuComputePipeline {
    return dev.createComputePipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, genLayout],
      }),
      compute: {
        module: dev.createShaderModule({
          code: WGSL_COMMON + WGSL_CHECKER + WGSL_FLORA_GEN,
        }),
        entryPoint: "floraGen",
      },
    });
  }

  private static createRenderPipeline(
    dev: GpuDevice["device"], canvasFormat: string,
    group0Layout: WgpuBindGroupLayout, drawLayout: WgpuBindGroupLayout,
    coneStride: number,
  ): WgpuRenderPipeline {
    const code = WGSL_COMMON + WGSL_FLORA_DRAW;
    return dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, drawLayout],
      }),
      vertex: FloraClump.vertexState(dev, code, coneStride),
      fragment: FloraClump.fragmentState(dev, code, canvasFormat),
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });
  }

  private static vertexState(dev: GpuDevice["device"], code: string,
                             coneStride: number):
      WgpuRenderPipelineDescriptor["vertex"] {
    return {
      module: dev.createShaderModule({ code }),
      entryPoint: "treeVs",
      buffers: [
        { arrayStride: coneStride, attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
          { shaderLocation: 1, offset: 12, format: "float32x3" },
        ] },
        { arrayStride: 32, stepMode: "instance", attributes: [
          { shaderLocation: 2, offset: 0, format: "float32x4" },
          { shaderLocation: 3, offset: 16, format: "float32x4" },
        ] },
      ],
    };
  }

  private static fragmentState(dev: GpuDevice["device"], code: string,
                               canvasFormat: string):
      NonNullable<WgpuRenderPipelineDescriptor["fragment"]> {
    return {
      module: dev.createShaderModule({ code }),
      entryPoint: "treeFs",
      targets: [{ format: canvasFormat }],
    };
  }

  private static createGenGroup(gpu: GpuDevice, layout: WgpuBindGroupLayout,
                                instances: GpuBuffer,
                                treeCountBuf: GpuBuffer): WgpuBindGroup {
    const consts = new Float32Array([REGION, LATTICE, 0, 0]);
    const constsBuf = GpuBuffer.seeded(gpu, consts, BUF.STORAGE);
    return gpu.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: instances.raw } },
        { binding: 1, resource: { buffer: treeCountBuf.raw } },
        { binding: 2, resource: { buffer: constsBuf.raw } },
      ],
    });
  }

  private static createDrawGroup(dev: GpuDevice["device"],
                                 layout: WgpuBindGroupLayout,
                                 flags: GpuBuffer): WgpuBindGroup {
    return dev.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: flags.raw } },
      ],
    });
  }
}
