/**
 * SkyClump — the scene's sky (plan §3 pass B): a fullscreen triangle
 * under everything, painting the gradient (fog at the horizon, zenith
 * overhead — the exact CPU constants) plus the sun's disc and glow at
 * its fixed world direction. No depth write: the terrain and trees
 * simply draw over it.
 */
import type { GpuDevice } from "../core/gpu-device";
import type { WgpuBindGroup, WgpuBindGroupLayout,
              WgpuRenderPassEncoder, WgpuRenderPipeline } from "../types";
import { WGSL_COMMON } from "../core/wgsl";
import { RenderClump } from "./render-clump";
import { WGSL_SKY } from "./sky-wgsl";

export class SkyClump extends RenderClump {
  private readonly pipeline: WgpuRenderPipeline;

  constructor(device: GpuDevice, canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout) {
    super("sky");
    this.pipeline = SkyClump.createPipeline(
      device, canvasFormat, group0Layout);
  }

  override enqueueKernels(): void {
    // the sky generates nothing — a pure draw
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group0);
    pass.draw(3);
  }

  private static createPipeline(device: GpuDevice, canvasFormat: string,
                                group0Layout: WgpuBindGroupLayout):
      WgpuRenderPipeline {
    const dev = device.device;
    return dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout],
      }),
      vertex: {
        module: dev.createShaderModule({ code: WGSL_COMMON + WGSL_SKY }),
        entryPoint: "skyVs",
      },
      fragment: {
        module: dev.createShaderModule({ code: WGSL_COMMON + WGSL_SKY }),
        entryPoint: "skyFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "always",
      },
    });
  }
}
