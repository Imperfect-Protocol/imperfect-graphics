/**
 * Intersection utils — the CPU twins of the kernel-side tests
 * (LightAndGeometry's Intersect.h, plan §6). The GPU kernels do their
 * own tests inline in WGSL (projection into screen tiles); these TS
 * forms serve the headless harness, the probes and any future CPU
 * culling — same math, one place, testable without a GPU.
 *
 * Barrel: frustum tests live in frustum.ts, box tests in ray-box.ts.
 */
export { frustumPlanes, sphereCulled } from "./frustum";
export { pointInBox, rayAabb } from "./ray-box";
