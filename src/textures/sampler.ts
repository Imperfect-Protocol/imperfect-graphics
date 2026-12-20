/**
 * Sampler — the small typed descriptor the texture layer uses for the
 * WebGPU sampler object. Kept DOM-free and structural like types.ts.
 */
import type { GpuDevice } from "../core/gpu-device";
import type { WgpuSampler } from "../types";

export interface SamplerOptions {
  addressModeU?: string;
  addressModeV?: string;
  addressModeW?: string;
  magFilter?: string;
  minFilter?: string;
  mipmapFilter?: string;
  lodMinClamp?: number;
  lodMaxClamp?: number;
  maxAnisotropy?: number;
  compare?: string;
}

export const DEFAULT_SAMPLER: SamplerOptions = {
  addressModeU: "clamp-to-edge",
  addressModeV: "clamp-to-edge",
  magFilter: "linear",
  minFilter: "linear",
  mipmapFilter: "linear",
};

/** Create a GPU sampler with sensible texture defaults (linear,
 *  clamp-to-edge, linear mip filtering). */
export function createSampler(gpu: GpuDevice,
                              options: SamplerOptions = {}): WgpuSampler {
  const opts = { ...DEFAULT_SAMPLER, ...options };
  return gpu.device.createSampler({
    addressModeU: opts.addressModeU,
    addressModeV: opts.addressModeV,
    addressModeW: opts.addressModeW,
    magFilter: opts.magFilter,
    minFilter: opts.minFilter,
    mipmapFilter: opts.mipmapFilter,
    lodMinClamp: opts.lodMinClamp,
    lodMaxClamp: opts.lodMaxClamp,
    maxAnisotropy: opts.maxAnisotropy,
    compare: opts.compare,
  });
}
