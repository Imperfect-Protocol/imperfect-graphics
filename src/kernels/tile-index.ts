/**
 * TileIndexMap barrel — re-exports the map class and its public shape
 * constants. The implementation lives in tile-index-map.ts and the
 * WGSL chunks in tile-index-*.ts.
 */
export { TileIndexMap } from "./tile-index-map";
export { TILE_CAP, TILE_PX } from "./tile-index-shape";
