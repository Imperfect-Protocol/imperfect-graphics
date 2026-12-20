/** The CPU twin of the WGSL hash01v — for one-off host-side rolls
 *  (the variation texture's dither). Bit-identical to land.ts's
 *  hash01 for the lattice ranges this pipeline feeds it. */
export function hash01v(ix: number, iy: number, salt: number): number {
  let h = (ix * 374761393 + iy * 668265263 + salt * 2246822519) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
