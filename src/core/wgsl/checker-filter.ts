/** WGSL checker antialiasing filter primitives. */
export const WGSL_CHECKER_FILTER = /* wgsl */ `
// --- the checker law (ground.ts), the manual mip pyramid ------------
// The unit square wave's triangle-wave antiderivative and the EXACT
// box filter over a footprint w — the CPU's proven filter, in WGSL.
fn checkerRamp(x: f32, cell: f32) -> f32 {
  let period = 2.0 * cell;
  let r = x - period * floor(x / period);
  return select(period - r, r, r <= cell);
}

fn squareMean(a: f32, b: f32, cell: f32) -> f32 {
  let w = b - a;
  if (w < 1e-9) {
    return 0.0;
  }
  return (checkerRamp(b, cell) - checkerRamp(a, cell)) / w;
}

fn checkerMip(u: f32, v: f32, w: f32, cell: f32) -> f32 {
  let half = max(w, 1e-6) * 0.5;
  return squareMean(u - half, u + half, cell)
       * squareMean(v - half, v + half, cell);
}
`;
