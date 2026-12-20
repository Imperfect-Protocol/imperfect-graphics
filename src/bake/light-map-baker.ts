/**
 * LightMapBaker — GPU directional light map + radiosity bounce map.
 *
 * Direct bake (G2): one compute thread per texel. A regular mesh grid
 * maps UV → surface point/normal by bilinear interpolation, a ray is
 * cast toward the directional sun, and occluders are tested with
 * ray–OBB slab tests plus a terrain-heightfield ray march for
 * self-occlusion. Writes `Ld = V · max(0, N·L)` to an r32float storage
 * texture. Submitted once on demand; the returned texture is locked and
 * reused as a shader binding until the next bake.
 *
 * Radiosity bake (G3): a lower-res second map that also carries a
 * lower-resolution copy of the direct shadow ray trace (visibility ·
 * N·L) to add light. For each shadowed texel the ray toward the light
 * finds the first occluder hit q; bounce energy is transferred with
 *   E = B_s · cos_s · cos_r / (π (r² + ε)) · A_s
 *   B_r = ρ_r · E
 * using both cosines, source area A_s = meshArea / (W·H), reflectance
 * and an energy-conservation clamp. Jacobi ping-pong passes read the
 * previous map and write the next; pass 1 gathers from directly-lit
 * sources, later passes from the previous bounce too.
 */
import { BakeQueue } from "../core/bake-queue";
import type { GpuDevice } from "../core/gpu-device";
import type {
  WgpuBindGroup, WgpuBindGroupEntry, WgpuBindGroupLayout,
  WgpuCommandEncoder, WgpuComputePipeline, WgpuTexture, WgpuTextureView,
} from "../types";
import { TEXU } from "../types";
import { BakePipelines } from "./bake-pipelines";
import { BakeResources } from "./bake-resources";
import {
  LIGHT_MAP_MIP_LEVELS, type LightMapBakeInput, type RadiosityBakeInput,
} from "./light-map-types";
import { LightMapTexture } from "./light-map-texture";
import { RadiosityTargets } from "./radiosity-targets";

export { LIGHT_MAP_MIP_LEVELS } from "./light-map-types";
export { LightMapTexture } from "./light-map-texture";
export type {
  LightMapBakeInput, LightMapMesh, LightMapObb, RadiosityBakeInput,
} from "./light-map-types";

export class LightMapBaker {
  private readonly bakeQueue: BakeQueue;
  private readonly pipelines: BakePipelines;

  constructor(private readonly gpu: GpuDevice) {
    this.bakeQueue = new BakeQueue(gpu);
    this.pipelines = new BakePipelines(gpu.device);
  }

  /** Bake the direct directional light map (r32float, on demand). */
  bakeDirect(input: LightMapBakeInput): LightMapTexture {
    const width = Math.max(1, Math.floor(input.resolution ?? 480));
    const height = width;
    const prepared = BakeResources.prepare(
      this.gpu, input, width, height, 0.35, 0.7, 1.0);
    const tex = this.createMapTexture(width, height);
    const storageView = tex.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const group = this.directGroup(prepared, storageView);
    const smoothTex = this.runDirectBake(tex, group, width, height);
    tex.destroy();
    return this.wrapMap(width, height, smoothTex);
  }

  /** Bake the lower-res radiosity bounce map with Jacobi ping-pong
   *  passes (default resolution 48, passes 3). */
  bakeRadiosity(input: RadiosityBakeInput): LightMapTexture {
    const width = Math.max(1, Math.floor(input.resolution ?? 48));
    const height = width;
    const passes = Math.max(0, Math.floor(input.passes ?? 3));
    const prepared = BakeResources.prepare(this.gpu, input, width, height,
      input.reflectance ?? 0.35, input.sourceAlbedo ?? 0.7,
      input.scale ?? 1.0);
    const targets = new RadiosityTargets(this.gpu, width, height);
    const clearGroup = this.clearGroup(targets.read.view);
    const radioGroups = new Map<WgpuTextureView, WgpuBindGroup>();
    const smoothTex = this.runRadiosity(input, prepared, targets,
      clearGroup, radioGroups, width, height, passes);
    targets.destroy();
    return this.wrapMap(width, height, smoothTex);
  }

  private directGroup(prepared: BakeResources,
                      storageView: WgpuTextureView): WgpuBindGroup {
    return this.gpu.device.createBindGroup({
      layout: this.pipelines.directLayout,
      entries: [
        { binding: 0, resource: { buffer: prepared.uniform.raw } },
        { binding: 1, resource: { buffer: prepared.mesh.raw } },
        { binding: 2, resource: { buffer: prepared.obbs.raw } },
        { binding: 3, resource: storageView },
      ],
    });
  }

  private runDirectBake(tex: WgpuTexture, group: WgpuBindGroup,
                        width: number, height: number): WgpuTexture {
    let smoothTex: WgpuTexture | null = null;
    this.bakeQueue.run((encoder) => {
      this.encodePass(encoder, this.pipelines.directPipeline,
        group, width, height);
      smoothTex = this.encodeSmooth7(encoder, tex, width, height);
    });
    return smoothTex!;
  }

  private clearGroup(view: WgpuTextureView): WgpuBindGroup {
    return this.gpu.device.createBindGroup({
      layout: this.pipelines.clearLayout,
      entries: [{ binding: 0, resource: view }],
    });
  }

  private runRadiosity(
    input: RadiosityBakeInput, prepared: BakeResources,
    targets: RadiosityTargets, clearGroup: WgpuBindGroup,
    radioGroups: Map<WgpuTextureView, WgpuBindGroup>, width: number,
    height: number, passes: number,
  ): WgpuTexture {
    let smoothTex: WgpuTexture | null = null;
    this.bakeQueue.run((encoder) => {
      // zero the initial read map
      this.encodePass(encoder, this.pipelines.clearPipeline,
        clearGroup, width, height);
      this.encodeRadioPasses(encoder, input, prepared, targets,
        radioGroups, width, height, passes);
      smoothTex = this.encodeSmooth7(encoder, targets.read.tex,
        width, height);
    });
    return smoothTex!;
  }

  private encodeRadioPasses(
    encoder: WgpuCommandEncoder, input: RadiosityBakeInput,
    prepared: BakeResources, targets: RadiosityTargets,
    radioGroups: Map<WgpuTextureView, WgpuBindGroup>, width: number,
    height: number, passes: number,
  ): void {
    for (let p = 0; p < passes; p++) {
      const group = this.radioGroup(radioGroups, prepared,
        input.direct.view, targets.read.view, targets.write.view);
      this.encodePass(encoder, this.pipelines.radioPipeline,
        group, width, height);
      targets.swap();
    }
  }

  /** Encode a 7×7 log-normal ring-kernel smoothing pass into a fresh
   *  mip-chained map. */
  private encodeSmooth7(encoder: WgpuCommandEncoder, raw: WgpuTexture,
                        width: number, height: number): WgpuTexture {
    const out = this.createMapTexture(width, height);
    const srcView = raw.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const dstView = out.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const group = this.viewGroup(this.pipelines.mipLayout, srcView, dstView);
    this.encodePass(encoder, this.pipelines.smoothPipeline,
      group, width, height);
    this.encodeMips(encoder, out, width, height);
    return out;
  }

  /** Encode the 2×2 box-filter mip chain for a baked light map. */
  private encodeMips(encoder: WgpuCommandEncoder, raw: WgpuTexture,
                     width: number, height: number): void {
    for (let level = 1; level < LIGHT_MAP_MIP_LEVELS; level++) {
      const w = Math.max(1, width >> level);
      const h = Math.max(1, height >> level);
      const srcView = raw.createView({
        baseMipLevel: level - 1, mipLevelCount: 1,
      });
      const dstView = raw.createView({
        baseMipLevel: level, mipLevelCount: 1,
      });
      const group = this.viewGroup(this.pipelines.mipLayout, srcView, dstView);
      this.encodePass(encoder, this.pipelines.mipPipeline, group, w, h);
    }
  }

  private encodePass(encoder: WgpuCommandEncoder,
                     pipeline: WgpuComputePipeline,
                     group: WgpuBindGroup, width: number,
                     height: number): void {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    pass.end();
  }

  private radioGroup(cache: Map<WgpuTextureView, WgpuBindGroup>,
                     prepared: BakeResources, directView: WgpuTextureView,
                     prev: WgpuTextureView,
                     out: WgpuTextureView): WgpuBindGroup {
    const cached = cache.get(out);
    if (cached !== undefined) {
      return cached;
    }
    const group = this.gpu.device.createBindGroup({
      layout: this.pipelines.radioLayout,
      entries: this.radioEntries(prepared, directView, prev, out),
    });
    cache.set(out, group);
    return group;
  }

  private radioEntries(prepared: BakeResources, directView: WgpuTextureView,
                       prev: WgpuTextureView,
                       out: WgpuTextureView): WgpuBindGroupEntry[] {
    return [
      { binding: 0, resource: { buffer: prepared.uniform.raw } },
      { binding: 1, resource: { buffer: prepared.mesh.raw } },
      { binding: 2, resource: { buffer: prepared.obbs.raw } },
      { binding: 3, resource: directView },
      { binding: 4, resource: prev },
      { binding: 5, resource: out },
    ];
  }

  private createMapTexture(width: number, height: number): WgpuTexture {
    return this.gpu.device.createTexture({
      size: { width, height },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.STORAGE_BINDING | TEXU.COPY_SRC,
      mipLevelCount: LIGHT_MAP_MIP_LEVELS,
    });
  }

  private viewGroup(layout: WgpuBindGroupLayout, srcView: WgpuTextureView,
                    dstView: WgpuTextureView): WgpuBindGroup {
    return this.gpu.device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
      ],
    });
  }

  private wrapMap(width: number, height: number,
                  raw: WgpuTexture): LightMapTexture {
    return new LightMapTexture(width, height, "r32float", raw,
      raw.createView());
  }
}
