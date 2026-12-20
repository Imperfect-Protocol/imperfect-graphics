/**
 * Texture — one GPU texture with its view, sampler, size and format.
 *
 * The library owns the GPU side (creation, upload, one-time mip chain,
 * dispose); the app owns SVG authoring + rasterization behind the
 * `TextureRasterizer` callback. That keeps the shared library DOM-free:
 * the Node build compiles and runs without `Image`/`canvas`.
 */
import type { GpuDevice } from "../core/gpu-device";
import {
  TEXU, type WgpuExternalImage, type WgpuSampler, type WgpuTexture,
  type WgpuTextureView,
} from "../types";
import { MipmapGenerator } from "./mipmap-generator";
import { createSampler, type SamplerOptions } from "./sampler";
import { uploadTextureData } from "./texture-upload";
import type {
  SVGTextureOptions, TextureCreateOptions, TextureFromImageOptions,
} from "./texture-options";

export { TextureArray } from "./texture-array";
export { TextureCache } from "./texture-cache";
export type {
  SVGArrayOptions, SVGTextureOptions, TextureArrayCreateOptions,
  TextureArrayFromImagesOptions, TextureCreateOptions,
  TextureFromImageOptions, TextureRasterizer,
} from "./texture-options";

export class Texture {
  private constructor(
    readonly width: number,
    readonly height: number,
    readonly format: string,
    readonly mipLevelCount: number,
    readonly raw: WgpuTexture,
    readonly view: WgpuTextureView,
    readonly sampler: WgpuSampler,
  ) {}

  /** Create a GPU texture (optionally seeded from CPU data). */
  static create(gpu: GpuDevice, opts: TextureCreateOptions): Texture {
    const format = opts.format ?? "rgba8unorm";
    const mipLevelCount = opts.mipLevelCount ?? 1;
    const usage = opts.usage ?? (TEXU.TEXTURE_BINDING | TEXU.COPY_DST);
    const raw = gpu.device.createTexture({
      size: { width: opts.width, height: opts.height },
      format,
      usage,
      mipLevelCount,
    });
    uploadTextureData(gpu, raw, opts, format);
    return Texture.wrap(gpu, raw, opts.width, opts.height,
      format, mipLevelCount, opts.sampler);
  }

  /** Upload a browser image source once; optionally build the mip chain
   *  on the GPU in the same one-shot submit. */
  static fromImage(gpu: GpuDevice, image: WgpuExternalImage,
                   width: number, height: number,
                   opts: TextureFromImageOptions = {}): Texture {
    const format = opts.format ?? "rgba8unorm";
    const mipmaps = opts.mipmaps === true;
    const mipLevelCount = mipmaps
      ? Math.floor(Math.log2(Math.max(1, width, height))) + 1
      : 1;
    const raw = Texture.createImageTexture(
      gpu, image, width, height, format, mipLevelCount, opts.flipY);
    if (mipLevelCount > 1) {
      MipmapGenerator.generate(gpu, raw, format, width, height, mipLevelCount);
    }
    return Texture.wrap(gpu, raw, width, height,
      format, mipLevelCount, opts.sampler);
  }

  /** Rasterize an SVG through the app-supplied seam and upload once. */
  static async fromSVG(gpu: GpuDevice, svg: string,
                       width: number, height: number,
                       opts: SVGTextureOptions): Promise<Texture> {
    if (typeof opts.rasterizer !== "function") {
      throw new Error(
        "Texture.fromSVG requires an app-supplied rasterizer callback (SVG rasterization is browser-only)");
    }
    const image = await opts.rasterizer(svg, width, height);
    return Texture.fromImage(gpu, image, width, height, opts);
  }

  dispose(): void {
    this.raw.destroy();
  }

  private static createImageTexture(
    gpu: GpuDevice, image: WgpuExternalImage, width: number, height: number,
    format: string, mipLevelCount: number, flipY: boolean | undefined,
  ): WgpuTexture {
    // copyExternalImageToTexture requires COPY_DST | RENDER_ATTACHMENT
    const usage = TEXU.TEXTURE_BINDING | TEXU.COPY_DST | TEXU.RENDER_ATTACHMENT
      | (mipLevelCount > 1 ? TEXU.STORAGE_BINDING : 0);
    const raw = gpu.device.createTexture({
      size: { width, height },
      format,
      usage,
      mipLevelCount,
    });
    gpu.queue.copyExternalImageToTexture(
      { source: image, flipY: flipY ?? true },
      { texture: raw, mipLevel: 0 },
      { width, height },
    );
    return raw;
  }

  private static wrap(gpu: GpuDevice, raw: WgpuTexture, width: number,
                      height: number, format: string, mipLevelCount: number,
                      sampler: SamplerOptions | undefined): Texture {
    return new Texture(width, height, format, mipLevelCount,
      raw, raw.createView(), createSampler(gpu, sampler));
  }
}
