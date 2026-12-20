/**
 * TileIndexMap — THE INDEX MAP (plan §3): the render surface is cut
 * into 32-px tiles, and a compute kernel PROJECTS every instance's
 * screen-space bounds into the tile grid, appending its index to each
 * tile's list (packed u32, atomics) and setting its visibility flag.
 * No camera→square rays: the projection replaces them, and the
 * rasterizer's own depth buffer answers occlusion for free.
 */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/gpu-buffer";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuBindGroupLayoutEntry,
  WgpuComputePipeline, WgpuPipelineLayout,
} from "../types";
import { BUF, STAGE } from "../types";
import { TILE_CAP, TILES_MAX } from "./tile-index-shape";
import {
  tileIndexShader, type TileIndexKind,
} from "./tile-index-wgsl";

/** The index map: one tile grid, shared by every instance set in the
 *  scene (terrain quads, trees) — each set registers through a bind
 *  group and the clumps queue the dispatches. */
export class TileIndexMap {
  readonly quadIndexPipeline: WgpuComputePipeline;
  readonly treeIndexPipeline: WgpuComputePipeline;
  private readonly layout: WgpuBindGroupLayout;
  private readonly counters: GpuBuffer;
  private readonly items: GpuBuffer;
  private readonly zeros: Uint32Array;

  constructor(private readonly gpu: GpuDevice,
              group0Layout: WgpuBindGroupLayout) {
    const dev = gpu.device;
    this.layout = TileIndexMap.createLayout(dev);
    const layout = dev.createPipelineLayout({
      bindGroupLayouts: [group0Layout, this.layout],
    });
    this.quadIndexPipeline = TileIndexMap.createPipeline(
      dev, layout, "quads", "indexQuads");
    this.treeIndexPipeline = TileIndexMap.createPipeline(
      dev, layout, "trees", "indexTrees");
    // the tile grid's own storage: counters (cleared every frame from
    // CPU — a zero-fill, never a read-back) + the packed item lists
    this.counters = GpuBuffer.create(gpu, TILES_MAX * 4,
                                     BUF.STORAGE | BUF.COPY_DST);
    this.items = GpuBuffer.create(gpu, TILES_MAX * TILE_CAP * 4,
                                  BUF.STORAGE);
    this.zeros = new Uint32Array(TILES_MAX);
  }

  /** The bind group for one quad instance set (terrain near/far). */
  quadGroup(instances: GpuBuffer, flags: GpuBuffer,
            count: number): WgpuBindGroup {
    const countBuf = GpuBuffer.seeded(this.gpu, new Uint32Array([count]),
                                      BUF.STORAGE);
    return this.group(instances, flags, countBuf);
  }

  /** The bind group for the tree set (count comes from the flora
   *  kernel's own buffer — read live in the kernel). */
  treeGroup(instances: GpuBuffer, flags: GpuBuffer,
            countBuf: GpuBuffer): WgpuBindGroup {
    return this.group(instances, flags, countBuf);
  }

  /** Clear the per-tile counters for a fresh frame (a plain zero
   *  write; the lists are overwritten by slot order). */
  clear(): void {
    this.gpu.queue.writeBuffer(this.counters.raw, 0, this.zeros);
  }

  private group(instances: GpuBuffer, flags: GpuBuffer,
                countBuf: GpuBuffer): WgpuBindGroup {
    return this.gpu.device.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: instances.raw } },
        { binding: 1, resource: { buffer: flags.raw } },
        { binding: 2, resource: { buffer: countBuf.raw } },
        { binding: 3, resource: { buffer: this.counters.raw } },
        { binding: 4, resource: { buffer: this.items.raw } },
      ],
    });
  }

  private static entry(binding: number,
                       type: "read-only-storage" | "storage"):
      WgpuBindGroupLayoutEntry {
    return { binding, visibility: STAGE.COMPUTE, buffer: { type } };
  }

  private static createLayout(dev: GpuDevice["device"]):
      WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        TileIndexMap.entry(0, "read-only-storage"),
        TileIndexMap.entry(1, "storage"),
        TileIndexMap.entry(2, "read-only-storage"),
        TileIndexMap.entry(3, "storage"),
        TileIndexMap.entry(4, "storage"),
      ],
    });
  }

  private static createPipeline(dev: GpuDevice["device"],
                                layout: WgpuPipelineLayout,
                                kind: TileIndexKind, entryPoint: string):
      WgpuComputePipeline {
    return dev.createComputePipeline({
      layout,
      compute: {
        module: dev.createShaderModule({ code: tileIndexShader(kind) }),
        entryPoint,
      },
    });
  }
}
