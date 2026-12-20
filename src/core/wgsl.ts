/**
 * The shared WGSL barrel — re-exports the assembled common and checker
 * chunks plus the host hash twin. Individual chunks live in
 * core/wgsl/ so kernels and renderers can compose exactly what they
 * need.
 */
export { WGSL_COMMON } from "./wgsl/common";
export { WGSL_CHECKER } from "./wgsl/checker";
export { hash01v } from "./hash01";
