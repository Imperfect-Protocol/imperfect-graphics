/** The compute layouts and pipelines shared by the light-map baker. */
import type {
  WgpuBindGroupLayout, WgpuComputePipeline, WgpuDevice,
} from "../types";
import { STAGE } from "../types";
import { BAKE_WGSL } from "./wgsl/bake-direct-wgsl";
import { RADIOSITY_WGSL } from "./wgsl/bake-radiosity-wgsl";
import { CLEAR_WGSL } from "./wgsl/clear-wgsl";
import { LIGHT_MIP_WGSL } from "./wgsl/light-mip-wgsl";
import { SMOOTH7_WGSL } from "./wgsl/smooth7-wgsl";

export class BakePipelines {
  readonly directLayout: WgpuBindGroupLayout;
  readonly radioLayout: WgpuBindGroupLayout;
  readonly clearLayout: WgpuBindGroupLayout;
  readonly mipLayout: WgpuBindGroupLayout;
  readonly directPipeline: WgpuComputePipeline;
  readonly radioPipeline: WgpuComputePipeline;
  readonly clearPipeline: WgpuComputePipeline;
  readonly mipPipeline: WgpuComputePipeline;
  readonly smoothPipeline: WgpuComputePipeline;

  constructor(private readonly dev: WgpuDevice) {
    this.directLayout = BakePipelines.createDirectLayout(dev);
    this.radioLayout = BakePipelines.createRadioLayout(dev);
    this.clearLayout = BakePipelines.createClearLayout(dev);
    this.directPipeline = this.pipeline(
      this.directLayout, BAKE_WGSL, "bakeDirect");
    this.radioPipeline = this.pipeline(
      this.radioLayout, RADIOSITY_WGSL, "bakeRadiosity");
    this.clearPipeline = this.pipeline(
      this.clearLayout, CLEAR_WGSL, "clearMap");
    this.mipLayout = BakePipelines.createMipLayout(dev);
    this.mipPipeline = this.pipeline(
      this.mipLayout, LIGHT_MIP_WGSL, "mipgen");
    this.smoothPipeline = this.pipeline(
      this.mipLayout, SMOOTH7_WGSL, "smooth7");
  }

  private pipeline(layout: WgpuBindGroupLayout, code: string,
                   entryPoint: string): WgpuComputePipeline {
    const dev = this.dev;
    return dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: {
        module: dev.createShaderModule({ code }),
        entryPoint,
      },
    });
  }

  private static createDirectLayout(dev: WgpuDevice): WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
  }

  private static createRadioLayout(dev: WgpuDevice): WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 4, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 5, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
  }

  private static createClearLayout(dev: WgpuDevice): WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
  }

  private static createMipLayout(dev: WgpuDevice): WgpuBindGroupLayout {
    return dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE.COMPUTE,
          texture: { sampleType: "unfilterable-float" } },
        { binding: 1, visibility: STAGE.COMPUTE,
          storageTexture: { access: "write-only", format: "r32float" } },
      ],
    });
  }
}
