/**
 * BakeQueue — the one-shot off-screen bake encoder (separate from the
 * per-frame KernelQueue). Bakes are requested by app code (building
 * placement, flat change) and submitted once; results are GPU textures
 * the render shaders bind like any other texture. Never per frame.
 */
import type { GpuDevice } from "./gpu-device";
import type { WgpuCommandEncoder } from "../types";

export type BakeJob = (encoder: WgpuCommandEncoder) => void;

export class BakeQueue {
  private readonly jobs: BakeJob[] = [];

  constructor(private readonly gpu: GpuDevice) {}

  /** Queue one bake job; it runs when flush() submits the batch. */
  enqueue(job: BakeJob): void {
    this.jobs.push(job);
  }

  /** Encode all queued jobs into one command encoder and submit once. */
  flush(): void {
    if (this.jobs.length === 0) {
      return;
    }
    const jobs = this.jobs.splice(0, this.jobs.length);
    const encoder = this.gpu.device.createCommandEncoder();
    for (const job of jobs) {
      job(encoder);
    }
    this.gpu.queue.submit([encoder.finish()]);
  }

  /** Run one job immediately as a single on-demand submit. */
  run(job: BakeJob): void {
    this.enqueue(job);
    this.flush();
  }
}
