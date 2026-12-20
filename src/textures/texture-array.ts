/**
 * TextureArray — a 2D texture array: one layer per material map, all
 * sharing width, height and format. The app rasterizes each SVG at the
 * requested size once; the library uploads each canvas to its layer and
 * exposes a `texture_2d_array` view + sampler.
 */
import type { GpuDevice } from "../core/gpu-device";
import {
  TEXU, type WgpuExternalImage, type WgpuSampler, type WgpuTexture,
  type WgpuTextureView,
} from "../types";
import { MipmapGenerator } from "./mipmap-generator";
import { createSampler, type SamplerOptions } from "./sampler";
import type {
  SVGArrayOptions, TextureArrayCreateOptions,
  TextureArrayFromImagesOptions,
} from "./texture-options";

export class TextureArray {
  private constructor(
    readonly width: number,
    readonly height: number,
    readonly layers: number,
    readonly format: string,
    readonly raw: WgpuTexture,
    readonly view: WgpuTextureView,
    readonly sampler: WgpuSampler,
  ) {}

  static create(gpu: GpuDevice, opts: TextureArrayCreateOptions): TextureArray {
    const format = opts.format ?? "rgba8unorm";
    const mipLevelCount = Math.max(1, opts.mipLevelCount ?? 1);
    const usage = opts.usage ?? (TEXU.TEXTURE_BINDING | TEXU.COPY_DST);
    const raw = gpu.device.createTexture({
      size: { width: opts.width, height: opts.height, depthOrArrayLayers: opts.layers },
      format,
      usage,
      dimension: "2d",
      mipLevelCount,
    });
    return TextureArray.wrap(gpu, raw, opts.width, opts.height, opts.layers,
      format, opts.sampler);
  }

  static fromImages(gpu: GpuDevice, images: WgpuExternalImage[],
                    width: number, height: number,
                    opts: TextureArrayFromImagesOptions = {}): TextureArray {
    const layers = Math.max(1, images.length);
    const format = opts.format ?? "rgba8unorm";
    const maxLevels = Math.floor(Math.log2(Math.max(1, width, height))) + 1;
    const mipLevelCount = Math.min(maxLevels, Math.max(1, opts.mipLevels ?? 1));
    const raw = TextureArray.createImageTexture(
      gpu, layers, width, height, format, mipLevelCount);
    TextureArray.copyImages(gpu, raw, images, width, height, opts.flipY);
    if (mipLevelCount > 1) {
      MipmapGenerator.generateArray(gpu, raw, format, width, height,
        layers, mipLevelCount);
    }
    return TextureArray.wrap(gpu, raw, width, height, layers, format, opts.sampler);
  }

  static async fromSVGs(gpu: GpuDevice, svgs: string[],
                        width: number, height: number,
                        opts: SVGArrayOptions): Promise<TextureArray> {
    if (typeof opts.rasterizer !== "function") {
      throw new Error(
        "TextureArray.fromSVGs requires an app-supplied rasterizer callback (SVG rasterization is browser-only)");
    }
    const images: WgpuExternalImage[] = [];
    for (const svg of svgs) {
      images.push(await opts.rasterizer(svg, width, height));
    }
    return TextureArray.fromImages(gpu, images, width, height, opts);
  }

  dispose(): void {
    this.raw.destroy();
  }

  private static createImageTexture(
    gpu: GpuDevice, layers: number, width: number, height: number,
    format: string, mipLevelCount: number,
  ): WgpuTexture {
    const usage = TEXU.TEXTURE_BINDING | TEXU.COPY_DST | TEXU.RENDER_ATTACHMENT
      | (mipLevelCount > 1 ? TEXU.STORAGE_BINDING : 0);
    return gpu.device.createTexture({
      size: { width, height, depthOrArrayLayers: layers },
      format,
      usage,
      dimension: "2d",
      mipLevelCount,
    });
  }

  private static copyImages(gpu: GpuDevice, raw: WgpuTexture,
                            images: WgpuExternalImage[], width: number,
                            height: number, flipY: boolean | undefined): void {
    for (let layer = 0; layer < images.length; layer++) {
      gpu.queue.copyExternalImageToTexture(
        { source: images[layer], flipY: flipY ?? true },
        { texture: raw, mipLevel: 0, origin: { x: 0, y: 0, z: layer } },
        { width, height, depthOrArrayLayers: 1 },
      );
    }
  }

  private static wrap(gpu: GpuDevice, raw: WgpuTexture, width: number,
                      height: number, layers: number, format: string,
                      sampler: SamplerOptions | undefined): TextureArray {
    return new TextureArray(width, height, layers, format, raw,
      raw.createView({ dimension: "2d-array" }),
      createSampler(gpu, sampler));
  }
}
