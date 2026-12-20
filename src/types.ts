/**
 * The WebGPU API surface this pipeline uses — declared as OUR OWN
 * structural interfaces, not ambient declarations.
 *
 * Why: the repo has zero npm dependencies and compiles under BOTH
 * tsconfigs — the Node build (no DOM lib, no navigator) and the web
 * build (DOM lib, which may itself ship WebGPU types). Ambient
 * `declare interface GPUDevice` would collide with the DOM lib in
 * the web build and dangle in Node; our own names collide with
 * nothing. The runtime objects satisfy these shapes structurally —
 * the one cast happens at device acquisition (gpu-device.ts) and
 * everything downstream is strictly typed against these domain files.
 *
 * The usage constants are the WebGPU spec's flag values (they are
 * stable, spec-fixed numbers — the browser globals GPUBufferUsage
 * and GPUTextureUsage hold exactly these).
 */
export * from "./types/usage-flags";
export * from "./types/buffer";
export * from "./types/texture";
export * from "./types/pipeline";
export * from "./types/command";
export * from "./types/device";
export * from "./types/canvas";
