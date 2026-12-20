/** The world data the renderer uploads: the land-use plan's height
 *  and biome channels (land.ts owns their generation — the pipeline
 *  stays app-agnostic). */
export interface WorldTextures {
  heights: Float32Array;   // 512², metres above level 0
  biomes: Uint8Array;      // 512², Biome values
}
