/** The device family: adapter, device, queue and external image sources. */
import type { WgpuBuffer } from "./buffer";
import type { WgpuTexture, WgpuSampler } from "./texture";
import type {
  WgpuBindGroup, WgpuBindGroupEntry, WgpuBindGroupLayout,
  WgpuBindGroupLayoutEntry, WgpuComputePipeline, WgpuPipelineLayout,
  WgpuRenderPipeline, WgpuRenderPipelineDescriptor, WgpuShaderModule,
} from "./pipeline";
import type {
  WgpuCommandBuffer, WgpuCommandEncoder,
} from "./command";

export interface WgpuAdapter {
  requestDevice(): Promise<WgpuDevice | null>;
}

export interface WgpuDevice {
  readonly queue: WgpuQueue;
  /** Resolves when the device is lost — the pipeline's fallback hook. */
  readonly lost: Promise<unknown>;
  createShaderModule(descriptor: { code: string }): WgpuShaderModule;
  createBuffer(descriptor: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): WgpuBuffer;
  createTexture(descriptor: {
    size: { width: number; height: number; depthOrArrayLayers?: number };
    format: string;
    usage: number;
    dimension?: string;
    mipLevelCount?: number;
    sampleCount?: number;
  }): WgpuTexture;
  createSampler(descriptor: {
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
  }): WgpuSampler;
  createBindGroupLayout(descriptor: {
    entries: WgpuBindGroupLayoutEntry[];
  }): WgpuBindGroupLayout;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: WgpuBindGroupLayout[];
  }): WgpuPipelineLayout;
  createComputePipeline(descriptor: {
    layout: WgpuPipelineLayout;
    compute: { module: WgpuShaderModule; entryPoint: string };
  }): WgpuComputePipeline;
  createRenderPipeline(descriptor: WgpuRenderPipelineDescriptor): WgpuRenderPipeline;
  createBindGroup(descriptor: {
    layout: WgpuBindGroupLayout;
    entries: WgpuBindGroupEntry[];
  }): WgpuBindGroup;
  createCommandEncoder(): WgpuCommandEncoder;
  destroy(): void;
}

/** A browser image source accepted by copyExternalImageToTexture
 *  (HTMLCanvasElement, ImageBitmap, HTMLImageElement, OffscreenCanvas …).
 *  Structural on purpose: the library never names DOM types. */
export type WgpuExternalImage = object;

export interface WgpuQueue {
  writeBuffer(buffer: WgpuBuffer, bufferOffset: number,
              data: ArrayBufferView): void;
  writeTexture(
    destination: {
      texture: WgpuTexture;
      mipLevel?: number;
      origin?: { x?: number; y?: number; z?: number };
      aspect?: string;
    },
    data: ArrayBufferView | ArrayBuffer,
    dataLayout: { offset?: number; bytesPerRow?: number; rowsPerImage?: number },
    size: { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  copyExternalImageToTexture(
    source: { source: WgpuExternalImage; origin?: { x?: number; y?: number };
              flipY?: boolean; premultipliedAlpha?: boolean },
    destination: {
      texture: WgpuTexture;
      mipLevel?: number;
      origin?: { x?: number; y?: number; z?: number };
      aspect?: string;
      colorSpace?: string;
      premultipliedAlpha?: boolean;
    },
    copySize: { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  submit(commandBuffers: WgpuCommandBuffer[]): void;
}
