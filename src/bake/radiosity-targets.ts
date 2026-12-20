/** The ping-pong storage targets for the radiosity Jacobi passes. */
import type { GpuDevice } from "../core/gpu-device";
import type {
  WgpuTexture, WgpuTextureView,
} from "../types";
import { TEXU } from "../types";
import { LIGHT_MAP_MIP_LEVELS } from "./light-map-types";

export interface RadioTarget {
  readonly tex: WgpuTexture;
  readonly view: WgpuTextureView;
  readonly full: WgpuTextureView;
}

export class RadiosityTargets {
  private readonly a: RadioTarget;
  private readonly b: RadioTarget;
  private readTarget: RadioTarget;
  private writeTarget: RadioTarget;

  constructor(gpu: GpuDevice, width: number, height: number) {
    this.a = RadiosityTargets.makeTarget(gpu, width, height);
    this.b = RadiosityTargets.makeTarget(gpu, width, height);
    this.readTarget = this.a;
    this.writeTarget = this.b;
  }

  get read(): RadioTarget {
    return this.readTarget;
  }

  get write(): RadioTarget {
    return this.writeTarget;
  }

  swap(): void {
    const tmp = this.readTarget;
    this.readTarget = this.writeTarget;
    this.writeTarget = tmp;
  }

  destroy(): void {
    this.a.tex.destroy();
    this.b.tex.destroy();
  }

  private static makeTarget(gpu: GpuDevice, width: number,
                            height: number): RadioTarget {
    const tex = gpu.device.createTexture({
      size: { width, height },
      format: "r32float",
      usage: TEXU.TEXTURE_BINDING | TEXU.STORAGE_BINDING | TEXU.COPY_SRC,
      mipLevelCount: LIGHT_MAP_MIP_LEVELS,
    });
    return {
      tex,
      view: tex.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
      full: tex.createView(),
    };
  }
}
