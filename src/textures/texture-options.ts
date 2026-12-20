/** Texture creation and image-upload option types. */
import type {
  WgpuExternalImage,
} from "../types";
import type { SamplerOptions } from "./sampler";

/** Rasterize an SVG string into a browser image source (canvas,
 *  ImageBitmap, …). Supplied by the app; the library never touches DOM. */
export type TextureRasterizer =
  (svg: string, width: number, height: number) =>
    Promise<WgpuExternalImage> | WgpuExternalImage;

export interface TextureCreateOptions {
  width: number;
  height: number;
  format?: string;
  usage?: number;
  mipLevelCount?: number;
  /** Optional CPU upload for level 0 (bytesPerRow padded if needed). */
  data?: ArrayBufferView;
  bytesPerRow?: number;
  sampler?: SamplerOptions;
}

export interface TextureFromImageOptions {
  mipmaps?: boolean;
  format?: string;
  sampler?: SamplerOptions;
  flipY?: boolean;
}

export interface SVGTextureOptions extends TextureFromImageOptions {
  /** Required: the app's SVG → image rasterizer seam. */
  rasterizer: TextureRasterizer;
}

export interface TextureArrayCreateOptions {
  width: number;
  height: number;
  layers: number;
  format?: string;
  usage?: number;
  mipLevelCount?: number;
  sampler?: SamplerOptions;
}

export interface TextureArrayFromImagesOptions {
  format?: string;
  sampler?: SamplerOptions;
  flipY?: boolean;
  /** Number of mip levels to generate after upload (1 = none). */
  mipLevels?: number;
}

export interface SVGArrayOptions extends TextureArrayFromImagesOptions {
  rasterizer: TextureRasterizer;
}
