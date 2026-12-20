/** Texture handles and views (the subset the pipeline uses). */

export interface WgpuTextureViewDescriptor {
  format?: string;
  dimension?: string;
  aspect?: string;
  baseMipLevel?: number;
  mipLevelCount?: number;
  baseArrayLayer?: number;
  arrayLayerCount?: number;
}

export interface WgpuTexture {
  createView(descriptor?: WgpuTextureViewDescriptor): WgpuTextureView;
  destroy(): void;
}

export type WgpuTextureView = object;
export type WgpuSampler = object;
