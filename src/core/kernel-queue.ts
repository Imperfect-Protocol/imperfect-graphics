/**
 * The kernel queue — the pipeline's compute side (plan §3 pass table,
 * step 0). Kernels are QUEUED in order and flushed as ONE compute
 * pass per phase; every conditional happens inside a kernel, branching
 * on the data in the buffers it is handed. The CPU never reads results
 * back.
 *
 * GpuBuffer and FrameRecord live in their own files; re-exported here
 * so the historical `core/kernel-queue` import path keeps working.
 */
import type {
  WgpuBindGroup, WgpuCommandEncoder, WgpuComputePassEncoder,
  WgpuComputePipeline,
} from "../types";
import type { QueuedKernel } from "./queued-kernel";

export { GpuBuffer } from "./gpu-buffer";
export { FrameRecord } from "./frame-record";

/** The compute pipeline's frame queue. */
export class KernelQueue {
  private readonly queue: QueuedKernel[] = [];

  /** Queue one kernel dispatch for this frame's flush. Kernels in the
   *  same phase share one compute pass; a higher phase waits for the
   *  whole previous pass (its writes) to complete. */
  enqueue(pipeline: WgpuComputePipeline,
          bindGroups: readonly WgpuBindGroup[],
          workgroups: readonly [number, number, number],
          phase = 0): void {
    this.queue.push({ pipeline, bindGroups, workgroups, phase });
  }

  /** The queued kernels grouped into one compute pass per PHASE —
   *  pass boundaries are the write→read barriers. Kernels sharing a
   *  phase never read each other's writes, so the group order inside
   *  a pass does not matter; a later phase always waits for the
   *  whole earlier pass. */
  flush(encoder: WgpuCommandEncoder): void {
    if (this.queue.length === 0) {
      return;
    }
    const phases = this.takePhases();
    for (const kernels of phases) {
      this.encodePhase(encoder, kernels);
    }
  }

  private takePhases(): QueuedKernel[][] {
    const phases = new Map<number, QueuedKernel[]>();
    for (const kernel of this.queue) {
      this.addToPhase(phases, kernel);
    }
    this.queue.length = 0;
    const order = [...phases.keys()].sort((a, b) => a - b);
    return order.map((phase) => phases.get(phase)!);
  }

  private addToPhase(phases: Map<number, QueuedKernel[]>,
                     kernel: QueuedKernel): void {
    const bucket = phases.get(kernel.phase);
    if (bucket === undefined) {
      phases.set(kernel.phase, [kernel]);
    } else {
      bucket.push(kernel);
    }
  }

  private encodePhase(encoder: WgpuCommandEncoder,
                      kernels: readonly QueuedKernel[]): void {
    const pass = encoder.beginComputePass();
    for (const kernel of kernels) {
      this.encodeKernel(pass, kernel);
    }
    pass.end();
  }

  private encodeKernel(pass: WgpuComputePassEncoder,
                       kernel: QueuedKernel): void {
    pass.setPipeline(kernel.pipeline);
    for (let i = 0; i < kernel.bindGroups.length; i++) {
      pass.setBindGroup(i, kernel.bindGroups[i]);
    }
    pass.dispatchWorkgroups(kernel.workgroups[0], kernel.workgroups[1],
                            kernel.workgroups[2]);
  }
}
