/** Group-0 world resources: the three world textures and their bind group. */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/gpu-buffer";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuBuffer, WgpuTexture,
} from "../types";
import { BUF, STAGE, TEXU } from "../types";
import { VariationTexture } from "./variation-texture";
import type { WorldTextures } from "./world-textures";

export class WorldResources {
  readonly layout: WgpuBindGroupLayout;
  readonly group: WgpuBindGroup;
  private readonly textures: readonly WgpuTexture[];

  constructor(gpu: GpuDevice, frameBuffer: WgpuBuffer, world: WorldTextures) {
    const heightTexture = this.createHeightTexture(gpu, world);
    const biomeTexture = this.createBiomeTexture(gpu, world);
    const noiseTexture = this.createNoiseTexture(gpu);
    this.textures = [heightTexture, biomeTexture, noiseTexture];
    this.layout = WorldResources.createLayout(gpu.device);
    this.group = WorldResources.createGroup(gpu.device, this.layout,
      frameBuffer, this.textures);
  }

  private createHeightTexture(gpu: GpuDevice,
                              world: WorldTextures): WgpuTexture {
    const texture = gpu.device.createTexture({
      size: { width: 512, height: 512 },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(gpu, texture, world.heights, 512 * 4, 512, 512);
    return texture;
  }

  private createBiomeTexture(gpu: GpuDevice,
                             world: WorldTextures): WgpuTexture {
    const texture = gpu.device.createTexture({
      size: { width: 512, height: 512 },
      format: "r8uint",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(gpu, texture, world.biomes, 512, 512, 512);
    return texture;
  }

  private createNoiseTexture(gpu: GpuDevice): WgpuTexture {
    const texture = gpu.device.createTexture({
      size: { width: 256, height: 256 },
      format: "rgba8unorm",
      usage: TEXU.TEXTURE_BINDING | TEXU.COPY_DST,
    });
    this.upload(gpu, texture, VariationTexture.data(), 256 * 4, 256, 256);
    return texture;
  }

  /** One texture's one-off upload: staging buffer → copy → submit. */
  private upload(gpu: GpuDevice, texture: WgpuTexture, data: ArrayBufferView,
                 bytesPerRow: number, width: number, height: number): void {
    const staging = GpuBuffer.seeded(gpu, data, BUF.COPY_SRC);
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyBufferToTexture(
      { buffer: staging.raw, bytesPerRow },
      { texture },
      { width, height });
    gpu.queue.submit([encoder.finish()]);
    staging.destroy();
  }

  private static createLayout(dev: GpuDevice["device"]):
      WgpuBindGroupLayout {
    const allStages = STAGE.VERTEX | STAGE.FRAGMENT | STAGE.COMPUTE;
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: allStages,
          buffer: { type: "uniform" } },
        { binding: 1, visibility: allStages,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 2, visibility: allStages,
          texture: { sampleType: "uint" } },
        { binding: 3, visibility: STAGE.FRAGMENT,
          texture: { sampleType: "float" } },
        { binding: 4, visibility: STAGE.FRAGMENT,
          sampler: { type: "filtering" } },
      ],
    });
  }

  private static createGroup(dev: GpuDevice["device"],
                             layout: WgpuBindGroupLayout,
                             frameBuffer: WgpuBuffer,
                             textures: readonly WgpuTexture[]):
      WgpuBindGroup {
    return dev.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: textures[0].createView() },
        { binding: 2, resource: textures[1].createView() },
        { binding: 3, resource: textures[2].createView() },
        { binding: 4,
          resource: dev.createSampler({
            addressModeU: "repeat", addressModeV: "repeat",
            magFilter: "linear", minFilter: "linear",
          }) },
      ],
    });
  }
}
