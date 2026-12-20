/** Tile index WGSL group-1 bindings. */
import { TILE_CAP } from "./tile-index-shape";

export const WGSL_TILE_BINDINGS = /* wgsl */ `
@group(1) @binding(0) var<storage, read> instances : Instances;
@group(1) @binding(1) var<storage, read_write> flags : array<atomic<u32>>;
@group(1) @binding(2) var<storage, read> countBuf : u32;
@group(1) @binding(3) var<storage, read_write> tileCounters : array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> tileItems : array<u32>;
const TILE_CAP : u32 = ${TILE_CAP};
`;
