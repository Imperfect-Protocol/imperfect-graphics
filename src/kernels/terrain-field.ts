/** One terrain field's buffers and the three bind groups that view them. */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/gpu-buffer";
import type {
  WgpuBindGroup, WgpuBindGroupLayout,
} from "../types";
import { BUF } from "../types";
import { NEAR_CELL } from "./terrain-shape";
import type { TileIndexMap } from "./tile-index-map";

export class TerrainField {
  readonly instances: GpuBuffer;
  readonly flags: GpuBuffer;
  readonly count: number;
  readonly genGroup: WgpuBindGroup;
  readonly indexGroup: WgpuBindGroup;
  readonly drawGroup: WgpuBindGroup;

  constructor(gpu: GpuDevice, genLayout: WgpuBindGroupLayout,
              drawLayout: WgpuBindGroupLayout, tiles: TileIndexMap,
              n: number, cell: number, nearHalf: number) {
    this.count = n * n;
    this.instances = GpuBuffer.create(gpu, this.count * 16,
      BUF.STORAGE | BUF.VERTEX | BUF.COPY_SRC);
    this.flags = GpuBuffer.create(gpu, this.count * 4,
      BUF.STORAGE | BUF.COPY_SRC);
    this.genGroup = TerrainField.createGenGroup(
      gpu, genLayout, this.instances, n, cell, nearHalf);
    this.indexGroup = tiles.quadGroup(this.instances, this.flags, this.count);
    this.drawGroup = TerrainField.createDrawGroup(
      gpu, drawLayout, this.flags);
  }

  private static createGenGroup(gpu: GpuDevice,
                                layout: WgpuBindGroupLayout,
                                instances: GpuBuffer, n: number,
                                cell: number, nearHalf: number):
      WgpuBindGroup {
    const constsBuf = GpuBuffer.seeded(gpu,
      TerrainField.fieldConsts(n, cell, nearHalf), BUF.STORAGE);
    return gpu.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: instances.raw } },
        { binding: 1, resource: { buffer: constsBuf.raw } },
      ],
    });
  }

  private static createDrawGroup(gpu: GpuDevice,
                                 layout: WgpuBindGroupLayout,
                                 flags: GpuBuffer): WgpuBindGroup {
    return gpu.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: flags.raw } },
      ],
    });
  }

  /** half = n/2: the grid spans exactly -half*cell..+half*cell, so the
   *  near field's edges meet the far field's kept ring with no slit
   *  (the far skip test uses the same half-extent). cols is an i32 in
   *  the shader: seeded through a u32 view so the kernel reads the
   *  integer bits, not a float pattern. */
  private static fieldConsts(n: number, cell: number,
                             nearHalf: number): Uint8Array {
    const buffer = new ArrayBuffer(32);
    const words = new Uint32Array(buffer);
    const floats = new Float32Array(buffer);
    words[0] = n;                    // cols (i32 in WGSL)
    floats[1] = cell;
    floats[2] = n / 2.0;
    floats[3] = nearHalf;            // 0.0 for near: skip disabled
    floats[4] = NEAR_CELL;           // the near lattice (far skip)
    return new Uint8Array(buffer);
  }
}
