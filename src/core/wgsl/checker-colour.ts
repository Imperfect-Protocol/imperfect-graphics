/** WGSL checker palette and altitude-law colour evaluation. */
export const WGSL_CHECKER_COLOUR = /* wgsl */ `
struct LevelPair { dark: vec3f, bright: vec3f, mean: vec3f, cell: f32 };

// one level's palette: the biome's pair brightened by the level's gain
fn levelPair(level: i32, biome: i32) -> LevelPair {
  let gain = pow(MIP_BRIGHTEN, f32(level));
  let d = min(PALETTES[biome * 2] * gain, vec3f(255.0)) / 255.0;
  let b = min(PALETTES[biome * 2 + 1] * gain, vec3f(255.0)) / 255.0;
  return LevelPair(d, b, (d + b) * 0.5, CELL * pow(2.0, f32(level)));
}

// the altitude law's eye level for a given eye height (ground.ts)
fn levelOfHeight(eyeHeight: f32) -> f32 {
  return clamp(log2(max(eyeHeight, 1e-6) / ALT_PER_LEVEL), 0.0,
               f32(MIP_LEVELS - 1));
}

// the full checker colour: the two bracketing levels, each a LITERAL
// evaluation (crisp squares, edge antialiasing only — never a flat
// mean), blended by the fractional level. w = the pixel's footprint.
fn checkerColour(u: f32, v: f32, w: f32, biome: i32, level: f32) -> vec3f {
  let lo = min(i32(floor(level)), MIP_LEVELS - 2);
  let frac = max(0.0, level - f32(lo));
  let a = levelPair(lo, biome);
  // the checker's OFF state (the toolbar toggle): each level's flat
  // mean — the same pyramid, no phase; a conditional on the uniform
  var ca = a.mean + (a.bright - a.mean) * 0.5;
  if (frame.extras.x > 0.5) {
    ca = a.mean + checkerMip(u, v, min(w, a.cell), a.cell)
         * (a.bright - a.mean);
  }
  if (frac <= 0.0) {
    return ca;
  }
  let b = levelPair(lo + 1, biome);
  var cb = b.mean + (b.bright - b.mean) * 0.5;
  if (frame.extras.x > 0.5) {
    cb = b.mean + checkerMip(u, v, min(w, b.cell), b.cell)
         * (b.bright - b.mean);
  }
  return mix(ca, cb, frac);
}
`;
