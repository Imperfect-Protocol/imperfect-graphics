/** A baked r32float light map: GPU texture + view + size. */
import type {
  WgpuSampler, WgpuTexture, WgpuTextureView,
} from "../types";

export class LightMapTexture {
  constructor(
    readonly width: number,
    readonly height: number,
    readonly format: string,
    readonly raw: WgpuTexture,
    readonly view: WgpuTextureView,
    readonly sampler: WgpuSampler | null = null,
  ) {}

  dispose(): void {
    this.raw.destroy();
  }
}
