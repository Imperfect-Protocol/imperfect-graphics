/** CPU-side texture upload helpers: format sizing and row padding. */
import type { GpuDevice } from "../core/gpu-device";
import type { WgpuTexture } from "../types";
import type { TextureCreateOptions } from "./texture-options";

export function bytesPerPixel(format: string): number {
  if (format === "r32float" || format === "r32uint" || format === "r32sint") return 4;
  if (format === "rgba8unorm" || format === "rgba8unorm-srgb" || format === "bgra8unorm") return 4;
  if (format === "rg8unorm") return 2;
  if (format === "r8unorm" || format === "r8uint") return 1;
  return 4;
}

export function viewBytes(data: ArrayBufferView): Uint8Array {
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

export function gpuWriteRows(gpu: GpuDevice, raw: WgpuTexture,
                             padded: Uint8Array, bytesPerRow: number,
                             width: number, height: number): void {
  gpu.queue.writeTexture(
    { texture: raw, mipLevel: 0 },
    padded,
    { bytesPerRow, rowsPerImage: height },
    { width, height },
  );
}

/** Upload one CPU data block into level 0 of a freshly created texture. */
export function uploadTextureData(gpu: GpuDevice, raw: WgpuTexture,
                                  opts: TextureCreateOptions,
                                  format: string): void {
  if (opts.data === undefined) {
    return;
  }
  const bpp = bytesPerPixel(format);
  const bytesPerRow = opts.bytesPerRow ?? opts.width * bpp;
  if (opts.height <= 1) {
    gpu.queue.writeTexture(
      { texture: raw, mipLevel: 0 },
      opts.data,
      { bytesPerRow: Math.max(bytesPerRow, opts.width * bpp) },
      { width: opts.width, height: opts.height },
    );
  } else {
    uploadPaddedRows(gpu, raw, opts.data, bytesPerRow, opts.width, opts.height);
  }
}

function uploadPaddedRows(gpu: GpuDevice, raw: WgpuTexture,
                          data: ArrayBufferView, bytesPerRow: number,
                          width: number, height: number): void {
  // writeTexture wants 256-byte aligned rows for multi-row copies
  const aligned = Math.ceil(bytesPerRow / 256) * 256;
  const src = viewBytes(data);
  const padded = new Uint8Array(aligned * height);
  for (let y = 0; y < height; y++) {
    padded.set(src.subarray(y * bytesPerRow, (y + 1) * bytesPerRow),
      y * aligned);
  }
  gpuWriteRows(gpu, raw, padded, aligned, width, height);
}
