/** A clump that knows how to render: it queues its compute kernels
 *  (the on-the-go generation) and records its draw into the frame's
 *  one render pass. The renderer calls these in the scene's clump
 *  order — the order IS the draw order. */
import type { KernelQueue } from "../core/kernel-queue";
import type { WgpuRenderPassEncoder } from "../types";
import { Clump } from "./clump";

export abstract class RenderClump extends Clump {
  /** When false, the scene neither queues this clump's kernels nor draws
   *  it (debug views show one layer at a time). Default true. */
  visible = true;

  /** Queue this clump's compute kernels for the frame (step 0 of the
   *  pass table): generate instances, build index-map entries. Each
   *  clump owns its device — the queue is the only handoff. */
  abstract enqueueKernels(queue: KernelQueue): void;

  /** Record this clump's draw commands into the render pass. */
  abstract drawPass(pass: WgpuRenderPassEncoder): void;
}
