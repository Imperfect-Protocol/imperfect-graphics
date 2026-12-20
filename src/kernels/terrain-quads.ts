/**
 * TerrainQuadField — the terrain clump barrel: TerrainClump plus the
 * field's shape constants. The implementation lives in terrain-clump.ts
 * and terrain-field.ts; the WGSL in terrain-wgsl.ts.
 */
export { TerrainClump } from "./terrain-clump";
export {
  FAR_CELL, FAR_HALF, FAR_N, NEAR_CELL, NEAR_HALF, NEAR_N,
} from "./terrain-shape";
