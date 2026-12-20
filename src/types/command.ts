/** Command encoding: compute/render passes, encoders and command buffers. */
import type { WgpuBuffer } from "./buffer";
import type { WgpuTexture, WgpuTextureView } from "./texture";
import type {
  WgpuBindGroup, WgpuComputePipeline, WgpuRenderPipeline,
} from "./pipeline";

export interface WgpuComputePassEncoder {
  setPipeline(pipeline: WgpuComputePipeline): void;
  setBindGroup(index: number, group: WgpuBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface WgpuRenderPassEncoder {
  setPipeline(pipeline: WgpuRenderPipeline): void;
  setBindGroup(index: number, group: WgpuBindGroup): void;
  setVertexBuffer(slot: number, buffer: WgpuBuffer, offset?: number): void;
  setIndexBuffer(buffer: WgpuBuffer, format: string): void;
  draw(vertexCount: number, instanceCount?: number): void;
  drawIndexed(indexCount: number, instanceCount?: number, firstIndex?: number): void;
  end(): void;
}

export interface WgpuCommandEncoder {
  beginComputePass(): WgpuComputePassEncoder;
  beginRenderPass(descriptor: {
    colorAttachments: {
      view: WgpuTextureView;
      clearValue: { r: number; g: number; b: number; a: number };
      loadOp: string;
      storeOp: string;
    }[];
    depthStencilAttachment?: {
      view: WgpuTextureView;
      depthClearValue: number;
      depthLoadOp: string;
      depthStoreOp: string;
    };
  }): WgpuRenderPassEncoder;
  copyBufferToTexture(
    source: { buffer: WgpuBuffer; bytesPerRow: number },
    destination: { texture: WgpuTexture },
    copySize: { width: number; height: number },
  ): void;
  finish(): WgpuCommandBuffer;
}

export interface WgpuCommandBuffer {
  /* opaque */
}
