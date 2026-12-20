/** A GPU buffer with an owner: created once, written many times. */
import { BUF, type WgpuBuffer } from "../types";
import type { GpuDevice } from "./gpu-device";

export class GpuBuffer {
  private constructor(readonly raw: WgpuBuffer) {}

  /** Create an empty buffer with the given usage flags. */
  static create(device: GpuDevice, size: number, usage: number): GpuBuffer {
    return new GpuBuffer(device.device.createBuffer({
      size: Math.max(16, Math.ceil(size / 16) * 16),  // WebGPU aligns
      usage,
    }));
  }

  /** Create and immediately fill from CPU data (one-off uploads:
   *  the height/biome/noise textures' staging, uniform init). */
  static seeded(device: GpuDevice, data: ArrayBufferView,
                usage: number): GpuBuffer {
    const raw = device.device.createBuffer({
      size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
      usage: usage | BUF.COPY_DST,
      mappedAtCreation: true,
    });
    const bytes = data instanceof Uint8Array
      ? data
      : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    new Uint8Array(raw.getMappedRange()).set(bytes);
    raw.unmap();
    return new GpuBuffer(raw);
  }

  /** Queue a CPU-side write (per-frame uniforms, instance data). */
  write(device: GpuDevice, offset: number, data: ArrayBufferView): void {
    device.queue.writeBuffer(this.raw, offset, data);
  }

  destroy(): void {
    this.raw.destroy();
  }
}
