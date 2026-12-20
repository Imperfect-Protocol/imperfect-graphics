/** One-shot GPU mip chain generation for 2D textures and arrays. */
import type { GpuDevice } from "../core/gpu-device";
import type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuComputePipeline,
  WgpuTexture,
} from "../types";
import { mipgenArrayShader, mipgenShader } from "./mipgen-wgsl";

export class MipmapGenerator {
  /** Each level averages the previous level's 2×2 texels with a compute
   *  pass; one encoder, one submit. */
  static generate(gpu: GpuDevice, raw: WgpuTexture, format: string,
                  width: number, height: number,
                  mipLevelCount: number): void {
    const dev = gpu.device;
    const layout = MipmapGenerator.createLayout(dev, format, false);
    const pipeline = MipmapGenerator.createPipeline(
      dev, layout, mipgenShader(format));
    MipmapGenerator.encodeLevels(gpu, raw, layout, pipeline,
      width, height, 1, mipLevelCount);
  }

  /** One-shot mip chain for a texture array: each level averages the
   *  previous level's 2×2 texels per layer. */
  static generateArray(gpu: GpuDevice, raw: WgpuTexture, format: string,
                       width: number, height: number, layers: number,
                       mipLevelCount: number): void {
    const dev = gpu.device;
    const layout = MipmapGenerator.createLayout(dev, format, true);
    const pipeline = MipmapGenerator.createPipeline(
      dev, layout, mipgenArrayShader(format, layers));
    MipmapGenerator.encodeLevels(gpu, raw, layout, pipeline,
      width, height, layers, mipLevelCount);
  }

  private static createLayout(dev: GpuDevice["device"], format: string,
                              array: boolean): WgpuBindGroupLayout {
    const texture = array
      ? { sampleType: "float", viewDimension: "2d-array" }
      : { sampleType: "float" };
    const storageTexture = array
      ? { access: "write-only", format, viewDimension: "2d-array" }
      : { access: "write-only", format };
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: 0x4, texture },
        { binding: 1, visibility: 0x4, storageTexture },
      ],
    });
  }

  private static createPipeline(dev: GpuDevice["device"],
                                layout: WgpuBindGroupLayout,
                                code: string): WgpuComputePipeline {
    return dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: {
        module: dev.createShaderModule({ code }),
        entryPoint: "mipgen",
      },
    });
  }

  private static encodeLevels(gpu: GpuDevice, raw: WgpuTexture,
                              layout: WgpuBindGroupLayout,
                              pipeline: WgpuComputePipeline,
                              width: number, height: number, layers: number,
                              mipLevelCount: number): void {
    const dev = gpu.device;
    const encoder = dev.createCommandEncoder();
    for (let level = 1; level < mipLevelCount; level++) {
      MipmapGenerator.encodeLevel(dev, encoder, raw, layout, pipeline,
        width, height, layers, level);
    }
    gpu.queue.submit([encoder.finish()]);
  }

  private static encodeLevel(
    dev: GpuDevice["device"],
    encoder: ReturnType<GpuDevice["device"]["createCommandEncoder"]>,
    raw: WgpuTexture, layout: WgpuBindGroupLayout,
    pipeline: WgpuComputePipeline, width: number, height: number,
    layers: number, level: number,
  ): void {
    const w = Math.max(1, width >> level);
    const h = Math.max(1, height >> level);
    const group = MipmapGenerator.levelGroup(dev, layout, raw, level);
    MipmapGenerator.dispatch(encoder, pipeline, group, w, h, layers);
  }

  private static levelGroup(dev: GpuDevice["device"],
                            layout: WgpuBindGroupLayout, raw: WgpuTexture,
                            level: number): WgpuBindGroup {
    const srcView = raw.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
    const dstView = raw.createView({ baseMipLevel: level, mipLevelCount: 1 });
    return dev.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
      ],
    });
  }

  private static dispatch(
    encoder: ReturnType<GpuDevice["device"]["createCommandEncoder"]>,
    pipeline: WgpuComputePipeline, group: WgpuBindGroup, width: number,
    height: number, layers: number,
  ): void {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), layers);
    pass.end();
  }
}
