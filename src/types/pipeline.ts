/** Shaders, layouts, bind groups and pipeline descriptors. */
import type { WgpuBuffer } from "./buffer";
import type { WgpuSampler, WgpuTextureView } from "./texture";

export type WgpuShaderModule = object;
export type WgpuBindGroupLayout = object;
export type WgpuPipelineLayout = object;

export interface WgpuBindGroupLayoutEntry {
  binding: number;
  visibility: number;
  buffer?: { type: string };
  texture?: { sampleType: string; viewDimension?: string };
  sampler?: { type: string };
  /** Non-zero only for storage-texture bindings. */
  storageTexture?: { access: string; format: string; viewDimension?: string };
}

export interface WgpuBindGroupEntry {
  binding: number;
  resource: { buffer: WgpuBuffer; offset?: number; size?: number }
           | WgpuTextureView | WgpuSampler;
}

export interface WgpuBindGroup {
  setPipeline(pipeline: WgpuComputePipeline
              | WgpuRenderPipeline): void;
  // (placeholder — never called; bind groups are opaque handles)
}

export interface WgpuComputePipeline {
  /* opaque */
}

export interface WgpuVertexAttribute {
  shaderLocation: number;
  offset: number;
  format: string;
}

export interface WgpuVertexBufferLayout {
  arrayStride: number;
  stepMode?: string;
  attributes: WgpuVertexAttribute[];
}

export interface WgpuColorTargetState {
  format: string;
  /** Optional blend state (e.g. the isometric grid's additive pass). */
  blend?: {
    color: { srcFactor: string; dstFactor: string; operation: string };
    alpha: { srcFactor: string; dstFactor: string; operation: string };
  };
}

export interface WgpuRenderPipelineDescriptor {
  layout: WgpuPipelineLayout;
  vertex: {
    module: WgpuShaderModule;
    entryPoint: string;
    buffers?: WgpuVertexBufferLayout[];
  };
  fragment?: {
    module: WgpuShaderModule;
    entryPoint: string;
    targets: WgpuColorTargetState[];
  };
  primitive?: { topology: string; cullMode?: string };
  depthStencil?: {
    format: string;
    depthWriteEnabled: boolean;
    depthCompare: string;
  };
}

export interface WgpuRenderPipeline {
  /* opaque */
}
