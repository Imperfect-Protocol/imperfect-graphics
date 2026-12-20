/** One queued kernel: a pipeline + its bind groups + the workgroup
 *  grid + its PHASE. WebGPU orders dispatches BETWEEN compute passes
 *  (each pass boundary is a barrier), but NOT within one pass — so
 *  kernels that read what an earlier kernel writes must sit in a later
 *  phase. flush() opens one compute pass per phase. */
import type {
  WgpuBindGroup, WgpuComputePipeline,
} from "../types";

export interface QueuedKernel {
  pipeline: WgpuComputePipeline;
  bindGroups: readonly WgpuBindGroup[];
  workgroups: readonly [number, number, number];
  phase: number;
}
