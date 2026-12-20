/**
 * The shared WGSL common — the world's LAWS in shader form, shared by
 * every kernel and draw shader in the pipeline. Each function is a
 * deliberate mirror of its CPU twin (land.ts / ground.ts): hash01,
 * heightAt (hermite), the checker law (the manual mip pyramid as TWO
 * analytic evaluations + bracket blend), the biome palettes, the
 * roads and runway paint, the relief factor, the haze law. Where the
 * CPU reads a texture and the GPU reads a texture, the math in
 * between is IDENTICAL — the parity probes (plan §7) can diff against
 * the CPU reference exactly.
 */
import { WGSL_CHECKER_FILTER } from "./checker-filter";
import { WGSL_FRAME_LAYOUT } from "./frame-layout";
import { WGSL_GROUND_CONSTANTS } from "./ground-constants";
import { WGSL_HASH } from "./hash";
import { WGSL_HEIGHT } from "./height";
import { WGSL_WORLD_CONSTANTS } from "./world-constants";

export const WGSL_COMMON = WGSL_FRAME_LAYOUT
  + WGSL_WORLD_CONSTANTS
  + WGSL_GROUND_CONSTANTS
  + WGSL_HASH
  + WGSL_HEIGHT
  + WGSL_CHECKER_FILTER;
