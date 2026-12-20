/** The renderer's depth attachment, recreated on framebuffer resize. */
import type { GpuDevice } from "../core/gpu-device";
import type { WgpuTexture, WgpuTextureView } from "../types";
import { TEXU } from "../types";

export class DepthTarget {
  private texture: WgpuTexture | null = null;
  private viewValue: WgpuTextureView | null = null;

  constructor(private readonly gpu: GpuDevice) {}

  resize(width: number, height: number): void {
    this.texture?.destroy();
    this.texture = this.gpu.device.createTexture({
      size: { width, height },
      format: "depth24plus",
      usage: TEXU.RENDER_ATTACHMENT,
    });
    this.viewValue = this.texture.createView();
  }

  get view(): WgpuTextureView {
    return this.viewValue as WgpuTextureView;
  }
}
