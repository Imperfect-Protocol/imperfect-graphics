/**
 * GpuWorldRenderer — the pipeline's conductor (plan §1–3). One frame:
 *   1. the camera adopts the cockpit's pinhole (one-off CPU math) and
 *      the Frame uniform is written — everything else is GPU;
 *   2. the scene's clumps queue their kernels (terrain quad
 *      generation, flora planting, the tile index map) and the kernel
 *      queue flushes them as ONE compute pass;
 *   3. one render pass: sky, then the terrain's quad stream, then the
 *      flora's instanced cones — every conditional decided in kernels.
 *
 * Built entirely programmatically — every pipeline, bind group,
 * buffer, texture and pass is constructed here in code (plan §6, the
 * LightAndGeometry philosophy). Node's harness has no navigator.gpu:
 * `create` returns null and the cockpit keeps its CPU path.
 */
import { GpuDevice } from "../core/gpu-device";
import { KernelQueue } from "../core/kernel-queue";
import { FloraClump } from "../kernels/flora-instances";
import { TerrainClump } from "../kernels/terrain-quads";
import { TileIndexMap } from "../kernels/tile-index";
import type { ViewCamera } from "../scene/camera";
import { Light } from "../scene/light";
import { Scene } from "../scene/scene";
import { SkyClump } from "../scene/sky-clump";
import type {
  WgpuCanvasContext, WgpuCanvasElement, WgpuCommandEncoder,
} from "../types";
import { DepthTarget } from "./depth-target";
import type { RenderFeatures } from "./features";
import { DEFAULT_FEATURES } from "./features";
import { FrameUniform, type FrameUniformInput } from "./frame-uniform";
import {
  DEFAULT_TIME_OF_DAY, SKY_MOODS, type SkyMood, type TimeOfDay,
} from "./time-of-day";
import { WorldResources } from "./world-resources";
import type { WorldTextures } from "./world-textures";
import { type WorldRenderer } from "./world-renderer";

export type { WorldTextures } from "./world-textures";

export class GpuWorldRenderer implements WorldRenderer {
  private readonly queue = new KernelQueue();
  private readonly scene = new Scene();
  private readonly tiles: TileIndexMap;
  private readonly frameUniform: FrameUniform;
  private readonly sun = Light.sun();
  private readonly depth: DepthTarget;
  private fbW = 0;
  private fbH = 0;
  private lost = false;
  private features: RenderFeatures = { ...DEFAULT_FEATURES };
  /** The sky's mood — noon by default (the classic look, exactly). */
  private mood: SkyMood = SKY_MOODS[DEFAULT_TIME_OF_DAY];
  /** The pilot's iris this frame — 1.0 wide open (the uniform's
   *  extras.y; the whole world scales by it). */
  private exposure = 1.0;

  private constructor(private readonly gpu: GpuDevice,
                      private readonly canvas: WgpuCanvasElement,
                      private readonly context: WgpuCanvasContext,
                      private readonly format: string,
                      world: WorldTextures) {
    this.frameUniform = new FrameUniform(gpu);
    const resources = new WorldResources(gpu, this.frameUniform.raw, world);
    this.tiles = new TileIndexMap(gpu, resources.layout);
    this.scene.setLights([this.sun]);
    this.addClumps(gpu, resources, this.tiles);
    this.depth = new DepthTarget(gpu);
  }

  /** Acquire the device and build the pipeline, or null when WebGPU
   *  is unavailable (headless Node, older browsers) — the caller then
   *  keeps the CPU path. Never throws. A `shared` device (another
   *  renderer's, e.g. the side viewports') is reused instead of
   *  acquiring a new one: one device, many canvases. */
  static async create(canvas: WgpuCanvasElement | null,
                      world: WorldTextures,
                      shared?: GpuDevice | null):
    Promise<GpuWorldRenderer | null> {
    if (canvas === null) {
      return null;
    }
    const gpu = await GpuWorldRenderer.acquireDevice(shared);
    if (gpu === null) {
      return null;
    }
    const context = canvas.getContext("webgpu");
    if (context === null) {
      return null;
    }
    const format = gpu.canvasFormat;
    context.configure({ device: gpu.device, format, alphaMode: "opaque" });
    const renderer = new GpuWorldRenderer(gpu, canvas, context, format,
                                          world);
    gpu.onLost(() => {
      renderer.lost = true;               // ready flips: CPU fallback
    });
    return renderer;
  }

  get ready(): boolean {
    return !this.lost && this.gpu.ready;
  }

  /** The device this renderer runs on — the side viewports' own
   *  renderers are created on it (one device, many canvases). */
  get gpuDevice(): GpuDevice {
    return this.gpu;
  }

  /** The toolbar's toggles (plan §5) — read into the frame uniform. */
  setFeatures(features: RenderFeatures): void {
    this.features = { ...features };
  }

  /** The time-of-day dropdown: the mood the uniform carries. */
  setTimeOfDay(tod: TimeOfDay): void {
    this.mood = SKY_MOODS[tod];
  }

  /** The pilot's iris: the exposure every clump's shader scales by. */
  setExposure(level: number): void {
    this.exposure = level;
  }

  get featuresOf(): RenderFeatures {
    return { ...this.features };
  }

  renderFrame(cam: ViewCamera, eyeHeight: number): void {
    if (!this.ready) {
      return;
    }
    this.resize();
    const focalFb = this.adoptCamera(cam);
    this.frameUniform.write(this.gpu,
      this.frameInput(cam, focalFb, eyeHeight));
    this.tiles.clear();
    this.submitFrame();
  }

  private adoptCamera(cam: ViewCamera): number {
    // the camera adopts this frame's pinhole in FRAMEBUFFER units: the
    // focal scales from CSS px, and the record's W/H follow it — the VP
    // and every screen-space law share one consistent space
    const focalFb = cam.f * (this.fbW / Math.max(1, cam.W));
    this.scene.camera.adopt(
      { ...cam, f: focalFb, W: this.fbW, H: this.fbH }, focalFb);
    return focalFb;
  }

  private frameInput(cam: ViewCamera, focalFb: number,
                     eyeHeight: number): FrameUniformInput {
    return {
      cam,
      focalFb,
      fbW: this.fbW,
      fbH: this.fbH,
      eyeHeight,
      cameraPosition: this.scene.camera.position,
      viewProj: this.scene.camera.viewProj,
      mood: this.mood,
      features: this.features,
      exposure: this.exposure,
    };
  }

  private addClumps(gpu: GpuDevice, resources: WorldResources,
                    tiles: TileIndexMap): void {
    // the scene: sky, terrain, flora — the clump order IS the draw order
    this.scene.addClump(
      new SkyClump(gpu, this.format, resources.group, resources.layout));
    this.scene.addClump(
      new TerrainClump(gpu, this.format, resources.group,
                       resources.layout, tiles));
    this.scene.addClump(
      new FloraClump(gpu, this.format, resources.group,
                     resources.layout, tiles));
  }

  private submitFrame(): void {
    // phase one: the kernel queue — generation + the index map, one
    // compute pass; phase two: the one render pass, clumps in order
    const encoder = this.gpu.device.createCommandEncoder();
    this.scene.generate(this.queue, encoder);
    this.beginFramePass(encoder);
    this.gpu.queue.submit([encoder.finish()]);
  }

  private beginFramePass(encoder: WgpuCommandEncoder): void {
    const pass = encoder.beginRenderPass({
      colorAttachments: [this.colorAttachment()],
      depthStencilAttachment: this.depthAttachment(),
    });
    this.scene.draw(pass);
    pass.end();
  }

  private colorAttachment() {
    return {
      view: this.context.getCurrentTexture().createView(),
      clearValue: { r: 0.72, g: 0.78, b: 0.84, a: 1.0 },
      loadOp: "clear",
      storeOp: "store",
    };
  }

  private depthAttachment() {
    return {
      view: this.depth.view,
      depthClearValue: 1.0,
      depthLoadOp: "clear",
      depthStoreOp: "store",
    };
  }

  /** Match the canvas's framebuffer to its client size (dpr-aware),
   *  recreating the depth attachment when it changes. */
  private resize(): void {
    const [w, h] = this.targetSize();
    if (w === this.fbW && h === this.fbH) {
      return;
    }
    this.fbW = w;
    this.fbH = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.depth.resize(w, h);
  }

  private targetSize(): [number, number] {
    const dpr = (globalThis as { devicePixelRatio?: number })
      .devicePixelRatio ?? 1;
    const w = Math.max(2, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.round(this.canvas.clientHeight * dpr));
    return [w, h];
  }

  private static async acquireDevice(shared?: GpuDevice | null):
      Promise<GpuDevice | null> {
    return shared !== null && shared !== undefined
      ? shared
      : await GpuDevice.create();
  }
}
