/** The canvas context, canvas element shape and navigator.gpu probe. */
import type { WgpuDevice } from "./device";
import type { WgpuTexture } from "./texture";

export interface WgpuCanvasContext {
  configure(descriptor: { device: WgpuDevice; format: string;
                          alphaMode?: string }): void;
  unconfigure(): void;
  getCurrentTexture(): WgpuTexture;
}

export interface WgpuCanvas {
  getContext(kind: "webgpu"): WgpuCanvasContext | null;
}

/** The extra surface a renderer needs from a canvas, structurally — no
 *  DOM lib required (the app passes a real HTMLCanvasElement). */
export interface WgpuCanvasElement extends WgpuCanvas {
  readonly clientWidth: number;
  readonly clientHeight: number;
  width: number;
  height: number;
}

/** The `navigator.gpu` entry point, as a structural type. */
export interface Wgpu {
  requestAdapter(): Promise<import("./device").WgpuAdapter | null>;
  getPreferredCanvasFormat(): string;
}

/** The single probe: find navigator.gpu without naming `navigator`
 *  (the identifier does not exist in the Node build's type space). */
export function webGpuOf(): Wgpu | null {
  const nav = (globalThis as unknown as
    { navigator?: { gpu?: Wgpu } }).navigator;
  return nav?.gpu ?? null;
}
