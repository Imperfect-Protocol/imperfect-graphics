/** The tile index map's fixed shape constants. */

/** The tile edge, framebuffer pixels. */
export const TILE_PX = 32;
/** Entries per tile before overflow (extras dropped — the flags, not
 *  the lists, drive the draw). */
export const TILE_CAP = 64;
/** The tile grid's fixed capacity: counters + items buffers are sized
 *  once for any sane canvas (128×64 tiles at 4096×2048 px). */
export const TILES_MAX = 8192;
