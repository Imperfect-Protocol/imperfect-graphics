/** Encodes the per-frame Frame uniform and uploads it to the GPU. */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/gpu-buffer";
import { FrameRecord } from "../core/frame-record";
import { TILE_PX } from "../kernels/tile-index-shape";
import type { ViewCamera } from "../scene/view-camera";
import type { WgpuBuffer } from "../types";
import { BUF } from "../types";
import type { RenderFeatures } from "./features";
import type { SkyMood } from "./sky-mood";
import { GROUND_GRADE } from "./time-of-day";
import { CRASH_FLOOR_EYE_M } from "./world-renderer";

/** The checker law's altitude rung (ground.ts's private twin). */
const ALT_PER_LEVEL = 125.0 * 0.3048;
const MIP_LEVELS = 6;
/** The CPU path's draw distance — kept as the uniform's K. */
const K = 24000.0;

export interface FrameUniformInput {
  readonly cam: ViewCamera;
  readonly focalFb: number;
  readonly fbW: number;
  readonly fbH: number;
  readonly eyeHeight: number;
  readonly cameraPosition: readonly [number, number, number];
  readonly viewProj: ArrayLike<number>;
  readonly mood: SkyMood;
  readonly features: RenderFeatures;
  readonly exposure: number;
}

export class FrameUniform {
  private readonly record = new FrameRecord();
  private readonly buffer: GpuBuffer;

  constructor(gpu: GpuDevice) {
    this.buffer = GpuBuffer.create(gpu, FrameRecord.BYTES,
                                   BUF.UNIFORM | BUF.COPY_DST);
  }

  get raw(): WgpuBuffer {
    return this.buffer.raw;
  }

  write(gpu: GpuDevice, input: FrameUniformInput): void {
    const eyeLevel = FrameUniform.eyeLevel(input.eyeHeight);
    this.encodeCamera(input, eyeLevel);
    this.encodeMood(input.mood);
    this.encodeFeatures(input);
    gpu.queue.writeBuffer(this.buffer.raw, 0, this.record.data);
  }

  private static eyeLevel(eyeHeight: number): number {
    return Math.max(0.0, Math.min(MIP_LEVELS - 1.0,
      Math.log2(Math.max(eyeHeight, 1e-6) / ALT_PER_LEVEL)));
  }

  private encodeCamera(input: FrameUniformInput, eyeLevel: number): void {
    const pos = input.cameraPosition;
    this.record.viewProj = input.viewProj;
    this.record.setCamPos([pos[0], pos[1], pos[2]], eyeLevel);
    this.record.setRight([input.cam.rx, input.cam.ry, input.cam.rz],
                         input.focalFb);
    this.record.setUp([input.cam.ux, input.cam.uy, input.cam.uz], input.fbW);
    this.record.setFwd([input.cam.fx, input.cam.fy, input.cam.fz], input.fbH);
    this.record.setParams(K, Math.ceil(input.fbW / TILE_PX),
                          Math.ceil(input.fbH / TILE_PX), TILE_PX);
  }

  private encodeMood(mood: SkyMood): void {
    this.record.setSunDir(mood.sunDir);
    this.record.setZenith(mood.zenith, mood.discSize);
    this.record.setFog(mood.fog, mood.brightness);
    this.record.setSunTint(mood.disc, mood.ambient);
  }

  private encodeFeatures(input: FrameUniformInput): void {
    const f = input.features;
    this.record.setFeatures([
      f.haze ? 1 : 0, f.relief ? 1 : 0,
      f.sunShadows ? 1 : 0, f.waterReflections ? 1 : 0,
    ]);
    this.record.setExtras(f.checker ? 1 : 0, input.exposure,
      input.eyeHeight < CRASH_FLOOR_EYE_M ? 1 : 0);
    this.record.setGrade(input.mood.grade, GROUND_GRADE);
  }
}
