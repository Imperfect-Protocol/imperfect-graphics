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
  type WgpuTextureView, type WgpuBindGroup, type WgpuComputePipeline,
} from "../types";
import { createSampler, type SamplerOptions } from "./sampler";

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

const MIPGEN_ARRAY_WGSL = (format: string, layers: number): string => /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d_array<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d_array<${format}, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= ${layers}u) {
    return;
  }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let layer = i32(gid.z);
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), layer, 0);
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), layer, 0);
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), layer, 0);
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), layer, 0);
  textureStore(dstTex, vec2i(gid.xy), layer, (c00 + c10 + c01 + c11) * 0.25);
}
`;

const MIPGEN_WGSL = (format: string): string => /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<${format}, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), 0);
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), 0);
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), 0);
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), 0);
  textureStore(dstTex, vec2i(gid.xy), (c00 + c10 + c01 + c11) * 0.25);
}
`;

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
    if (opts.data !== undefined) {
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
        // writeTexture wants 256-byte aligned rows for multi-row copies
        const aligned = Math.ceil(bytesPerRow / 256) * 256;
        const src = viewBytes(opts.data);
        const padded = new Uint8Array(aligned * opts.height);
        for (let y = 0; y < opts.height; y++) {
          padded.set(src.subarray(y * bytesPerRow, (y + 1) * bytesPerRow), y * aligned);
        }
        gpuWriteRows(gpu, raw, padded, aligned, opts.width, opts.height);
      }
    }
    const view = raw.createView();
    const sampler = createSampler(gpu, opts.sampler);
    return new Texture(opts.width, opts.height, format, mipLevelCount,
      raw, view, sampler);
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
      { source: image, flipY: opts.flipY ?? true },
      { texture: raw, mipLevel: 0 },
      { width, height },
    );
    if (mipLevelCount > 1) {
      generateMipmaps(gpu, raw, format, width, height, mipLevelCount);
    }
    const view = raw.createView();
    const sampler = createSampler(gpu, opts.sampler);
    return new Texture(width, height, format, mipLevelCount,
      raw, view, sampler);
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
}

/** One-shot GPU mip chain: each level averages the previous level's
 *  2×2 texels with a compute pass; one encoder, one submit. */
function generateMipmaps(gpu: GpuDevice, raw: WgpuTexture,
                         format: string, width: number, height: number,
                         mipLevelCount: number): void {
  const dev = gpu.device;
  const layout = dev.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 0x4, texture: { sampleType: "float" } },
      { binding: 1, visibility: 0x4,
        storageTexture: { access: "write-only", format } },
    ],
  });
  const pipeline: WgpuComputePipeline = dev.createComputePipeline({
    layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: {
      module: dev.createShaderModule({ code: MIPGEN_WGSL(format) }),
      entryPoint: "mipgen",
    },
  });
  const encoder = dev.createCommandEncoder();
  for (let level = 1; level < mipLevelCount; level++) {
    const w = Math.max(1, width >> level);
    const h = Math.max(1, height >> level);
    const srcView = raw.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
    const dstView = raw.createView({ baseMipLevel: level, mipLevelCount: 1 });
    const group: WgpuBindGroup = dev.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    pass.end();
  }
  gpu.queue.submit([encoder.finish()]);
}

/** One-shot mip chain for a texture array: each level averages the
 *  previous level's 2×2 texels per layer. */
function generateArrayMipmaps(gpu: GpuDevice, raw: WgpuTexture,
                              format: string, width: number, height: number,
                              layers: number, mipLevelCount: number): void {
  const dev = gpu.device;
  const layout = dev.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 0x4,
        texture: { sampleType: "float", viewDimension: "2d-array" } },
      { binding: 1, visibility: 0x4,
        storageTexture: { access: "write-only", format, viewDimension: "2d-array" } },
    ],
  });
  const pipeline: WgpuComputePipeline = dev.createComputePipeline({
    layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: {
      module: dev.createShaderModule({ code: MIPGEN_ARRAY_WGSL(format, layers) }),
      entryPoint: "mipgen",
    },
  });
  const encoder = dev.createCommandEncoder();
  for (let level = 1; level < mipLevelCount; level++) {
    const w = Math.max(1, width >> level);
    const h = Math.max(1, height >> level);
    const srcView = raw.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
    const dstView = raw.createView({ baseMipLevel: level, mipLevelCount: 1 });
    const group: WgpuBindGroup = dev.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), layers);
    pass.end();
  }
  gpu.queue.submit([encoder.finish()]);
}

function bytesPerPixel(format: string): number {
  if (format === "r32float" || format === "r32uint" || format === "r32sint") return 4;
  if (format === "rgba8unorm" || format === "rgba8unorm-srgb" || format === "bgra8unorm") return 4;
  if (format === "rg8unorm") return 2;
  if (format === "r8unorm" || format === "r8uint") return 1;
  return 4;
}

function viewBytes(data: ArrayBufferView): Uint8Array {
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

function gpuWriteRows(gpu: GpuDevice, raw: WgpuTexture, padded: Uint8Array,
                      bytesPerRow: number, width: number, height: number): void {
  gpu.queue.writeTexture(
    { texture: raw, mipLevel: 0 },
    padded,
    { bytesPerRow, rowsPerImage: height },
    { width, height },
  );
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

/** A 2D texture array: one layer per material map, all sharing width,
 *  height and format. The app rasterizes each SVG at the requested size
 *  once; the library uploads each canvas to its layer and exposes a
 *  `texture_2d_array` view + sampler. */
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
    const view = raw.createView({ dimension: "2d-array" });
    const sampler = createSampler(gpu, opts.sampler);
    return new TextureArray(opts.width, opts.height, opts.layers, format,
      raw, view, sampler);
  }

  static fromImages(gpu: GpuDevice, images: WgpuExternalImage[],
                    width: number, height: number,
                    opts: TextureArrayFromImagesOptions = {}): TextureArray {
    const layers = Math.max(1, images.length);
    const format = opts.format ?? "rgba8unorm";
    const maxLevels = Math.floor(Math.log2(Math.max(1, width, height))) + 1;
    const mipLevelCount = Math.min(maxLevels, Math.max(1, opts.mipLevels ?? 1));
    const usage = TEXU.TEXTURE_BINDING | TEXU.COPY_DST | TEXU.RENDER_ATTACHMENT
      | (mipLevelCount > 1 ? TEXU.STORAGE_BINDING : 0);
    const raw = gpu.device.createTexture({
      size: { width, height, depthOrArrayLayers: layers },
      format,
      usage,
      dimension: "2d",
      mipLevelCount,
    });
    for (let layer = 0; layer < images.length; layer++) {
      gpu.queue.copyExternalImageToTexture(
        { source: images[layer], flipY: opts.flipY ?? true },
        { texture: raw, mipLevel: 0, origin: { x: 0, y: 0, z: layer } },
        { width, height, depthOrArrayLayers: 1 },
      );
    }
    if (mipLevelCount > 1) {
      generateArrayMipmaps(gpu, raw, format, width, height, layers, mipLevelCount);
    }
    const view = raw.createView({ dimension: "2d-array" });
    const sampler = createSampler(gpu, opts.sampler);
    return new TextureArray(width, height, layers, format, raw, view, sampler);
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
}

/** id → Texture cache: SVG artwork rasterizes once and is reused across
 *  instances/buildings. Also carries the shared rasterizer seam. */
export class TextureCache {
  private readonly entries = new Map<string, Promise<Texture>>();
  private readonly resolved = new Map<string, Texture>();

  constructor(private readonly gpu: GpuDevice,
              private readonly rasterizer?: TextureRasterizer) {}

  /** Rasterize + upload an SVG once per id; subsequent calls reuse the
   *  same GPU texture. Failed creations are evicted so a later call can
   *  retry. */
  fromSVG(id: string, svg: string, width: number, height: number,
          opts: Partial<SVGTextureOptions> = {}): Promise<Texture> {
    const existing = this.entries.get(id);
    if (existing !== undefined) {
      return existing;
    }
    const rasterizer = opts.rasterizer ?? this.rasterizer;
    if (rasterizer === undefined) {
      return Promise.reject(new Error(
        `TextureCache.fromSVG(${id}) has no rasterizer`));
    }
    const created = Texture.fromSVG(this.gpu, svg, width, height, {
      ...opts, rasterizer,
    });
    return this.track(id, created);
  }

  /** Create-once general entry (e.g. a canvas atlas uploaded by the app). */
  get(id: string, make: () => Promise<Texture> | Texture): Promise<Texture> {
    const existing = this.entries.get(id);
    if (existing !== undefined) {
      return existing;
    }
    return this.track(id, Promise.resolve(make()));
  }

  private track(id: string, created: Promise<Texture>): Promise<Texture> {
    this.entries.set(id, created);
    void created.then((tex) => {
      this.resolved.set(id, tex);
    }).catch(() => {
      this.entries.delete(id);
    });
    return created;
  }

  peek(id: string): Texture | null {
    return this.resolved.get(id) ?? null;
  }

  async resolve(id: string): Promise<Texture | null> {
    const entry = this.entries.get(id);
    if (entry === undefined) return null;
    try {
      return await entry;
    } catch {
      return null;
    }
  }

  async dispose(): Promise<void> {
    const all = [...this.entries.values()];
    this.entries.clear();
    this.resolved.clear();
    for (const entry of all) {
      try {
        (await entry).dispose();
      } catch {
        // failed rasterization has nothing to dispose
      }
    }
  }
}
