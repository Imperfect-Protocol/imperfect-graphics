/** Composes the tile index shader for one instance-record kind. */
import { WGSL_COMMON } from "../core/wgsl";
import { WGSL_TILE_BINDINGS } from "./tile-index-bindings";
import {
  WGSL_TILE_QUAD_ENTRY, WGSL_TILE_TREE_ENTRY,
} from "./tile-index-entries";
import { WGSL_TILE_INDEX_ONE } from "./tile-index-index-one";
import { WGSL_TILE_INDEX_QUAD } from "./tile-index-quad";
import { WGSL_QUAD_RECORD, WGSL_TREE_RECORD } from "./tile-index-records";

export type TileIndexKind = "quads" | "trees";

export function tileIndexShader(kind: TileIndexKind): string {
  const record = kind === "quads" ? WGSL_QUAD_RECORD : WGSL_TREE_RECORD;
  const entries = kind === "quads"
    ? WGSL_TILE_INDEX_QUAD + WGSL_TILE_QUAD_ENTRY
    : WGSL_TILE_TREE_ENTRY;
  return WGSL_COMMON + record + WGSL_TILE_BINDINGS
    + WGSL_TILE_INDEX_ONE + entries;
}
