/** Column-major 4×4 matrix helpers shared by the camera classes. */

/** Multiply row-major `left` by row-major `right`, storing the result
 *  column-major into `out` (the WGSL mat4x4f layout). */
export function multiplyIntoColumnMajor(
  left: readonly number[],
  right: readonly number[],
  out: Float32Array,
): void {
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0.0;
      for (let k = 0; k < 4; k++) {
        sum += left[row * 4 + k] * right[k * 4 + col];
      }
      out[col * 4 + row] = sum;
    }
  }
}
