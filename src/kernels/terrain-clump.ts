/**
 * TerrainClump — the terrain clump: ONE INFINITE GEOMETRY rendered
 * as a STREAM OF QUADS GENERATED ON THE GO (plan §3). A compute kernel
 * rewrites the quad instance buffers around the camera EVERY FRAME —
 * a near field at checker resolution, a far field at 160 m cells whose
 * interior (covered by the near field) the kernel SKIPS as a
 * conditional on the camera data. The buffer IS the terrain.
 */
import type { GpuDevice } from "../core/gpu-device";
import type { KernelQueue } from "../core/kernel-queue";
import { WGSL_CHECKER, WGSL_COMMON } from "../core/wgsl";
import { QuadGeometry } from "../geometries/quad";
import { RenderClump } from "../scene/render-clump";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline,
  WgpuRenderPassEncoder, WgpuRenderPipeline,
  WgpuRenderPipelineDescriptor,
} from "../types";
import { STAGE } from "../types";
import { TerrainField } from "./terrain-field";
import {
  FAR_CELL, FAR_N, NEAR_CELL, NEAR_HALF, NEAR_N,
} from "./terrain-shape";
import { WGSL_TERRAIN_DRAW, WGSL_TERRAIN_GEN } from "./terrain-wgsl";
import type { TileIndexMap } from "./tile-index-map";

export class TerrainClump extends RenderClump {
  readonly nearCount = NEAR_N * NEAR_N;
  readonly farCount = FAR_N * FAR_N;
  private readonly quad = new QuadGeometry();
  private readonly genPipeline: WgpuComputePipeline;
  private readonly renderPipeline: WgpuRenderPipeline;
  private readonly genLayout: WgpuBindGroupLayout;
  private readonly drawLayout: WgpuBindGroupLayout;
  private readonly near: TerrainField;
  private readonly far: TerrainField;

  constructor(private readonly gpu: GpuDevice,
              canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout,
              private readonly tiles: TileIndexMap) {
    super("terrain");
    const dev = gpu.device;
    this.genLayout = TerrainClump.createGenLayout(dev);
    this.genPipeline = TerrainClump.createGenPipeline(
      dev, group0Layout, this.genLayout);
    this.drawLayout = TerrainClump.createDrawLayout(dev);
    this.renderPipeline = TerrainClump.createRenderPipeline(
      dev, canvasFormat, group0Layout, this.drawLayout, this.quad.stride);
    this.near = new TerrainField(
      gpu, this.genLayout, this.drawLayout, tiles,
      NEAR_N, NEAR_CELL, 0.0);
    this.far = new TerrainField(
      gpu, this.genLayout, this.drawLayout, tiles,
      FAR_N, FAR_CELL, NEAR_HALF);
  }

  override enqueueKernels(queue: KernelQueue): void {
    this.enqueueGeneration(queue);
    this.enqueueIndexing(queue);
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.group0);
    this.bindGeometry(pass);
    // the far field first — the near field wins the depth test where
    // the boundary quads overlap, and it is the finer surface
    this.drawField(pass, this.far);
    this.drawField(pass, this.near);
  }

  private enqueueGeneration(queue: KernelQueue): void {
    const genWg = Math.ceil(NEAR_N / 8);
    const genWgF = Math.ceil(FAR_N / 8);
    queue.enqueue(this.genPipeline, [this.group0, this.near.genGroup],
                  [genWg, genWg, 1]);
    queue.enqueue(this.genPipeline, [this.group0, this.far.genGroup],
                  [genWgF, genWgF, 1]);
  }

  private enqueueIndexing(queue: KernelQueue): void {
    const inN = Math.ceil(this.nearCount / 64);
    const inF = Math.ceil(this.farCount / 64);
    // phase 1: the index pass reads what the gen pass wrote — the
    // pass boundary between phases is the ordering barrier
    queue.enqueue(this.tiles.quadIndexPipeline,
                  [this.group0, this.near.indexGroup],
                  [inN, 1, 1], 1);
    queue.enqueue(this.tiles.quadIndexPipeline,
                  [this.group0, this.far.indexGroup],
                  [inF, 1, 1], 1);
  }

  private bindGeometry(pass: WgpuRenderPassEncoder): void {
    const vertexBuf = this.quad.vertexBufferOf(this.gpu);
    pass.setVertexBuffer(0, vertexBuf.raw);
    const indices = this.quad.indexBufferOf(this.gpu);
    if (indices !== null) {
      pass.setIndexBuffer(indices.raw, "uint32");
    }
  }

  private drawField(pass: WgpuRenderPassEncoder, field: TerrainField): void {
    pass.setBindGroup(1, field.drawGroup);
    pass.setVertexBuffer(1, field.instances.raw);
    pass.drawIndexed(this.quad.indexCount, field.count);
  }

  private static createGenLayout(dev: GpuDevice["device"]):
      WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          buffer: { type: "storage" } },
        { binding: 1, visibility: STAGE.COMPUTE,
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
          code: WGSL_COMMON + WGSL_TERRAIN_GEN,
        }),
        entryPoint: "terrainQuadGen",
      },
    });
  }

  private static createRenderPipeline(
    dev: GpuDevice["device"], canvasFormat: string,
    group0Layout: WgpuBindGroupLayout, drawLayout: WgpuBindGroupLayout,
    quadStride: number,
  ): WgpuRenderPipeline {
    const code = WGSL_COMMON + WGSL_CHECKER + WGSL_TERRAIN_DRAW;
    return dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout, drawLayout],
      }),
      vertex: TerrainClump.vertexState(dev, code, quadStride),
      fragment: TerrainClump.fragmentState(dev, code, canvasFormat),
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
    });
  }

  private static vertexState(dev: GpuDevice["device"], code: string,
                             quadStride: number):
      WgpuRenderPipelineDescriptor["vertex"] {
    return {
      module: dev.createShaderModule({ code }),
      entryPoint: "terrainVs",
      buffers: [
        { arrayStride: quadStride, attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
        ] },
        { arrayStride: 16, stepMode: "instance", attributes: [
          { shaderLocation: 1, offset: 0, format: "float32x3" },
        ] },
      ],
    };
  }

  private static fragmentState(dev: GpuDevice["device"], code: string,
                               canvasFormat: string):
      NonNullable<WgpuRenderPipelineDescriptor["fragment"]> {
    return {
      module: dev.createShaderModule({ code }),
      entryPoint: "terrainFs",
      targets: [{ format: canvasFormat }],
    };
  }
}
