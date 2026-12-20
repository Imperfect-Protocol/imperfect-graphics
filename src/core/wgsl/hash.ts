/** WGSL hash01v — the deterministic lattice hash shared by all kernels. */
export const WGSL_HASH = /* wgsl */ `
// The CPU version multiplies in f64 and truncates once with |0; for
// the lattice ranges we feed it (|ix|,|iy| < 2^15) every product is
// f64-exact, so the u32 per-op wrap here matches it bit for bit.
fn hash01v(ix: i32, iy: i32, salt: i32) -> f32 {
  var h = u32(ix) * 374761393u + u32(iy) * 668265263u
        + u32(salt) * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h) / 4294967296.0;
}
`;
