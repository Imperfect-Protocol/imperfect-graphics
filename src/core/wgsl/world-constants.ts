/** WGSL world constants and the hour's grade filter. */
export const WGSL_WORLD_CONSTANTS = /* wgsl */ `
// --- the world's constants (land.ts / ground.ts / cockpit.ts) ------
const TEX   : i32 = 512;      // the map's side, texels
const TEXEL : f32 = 16.0;     // one map texel, metres
const PERIOD: f32 = 8192.0;   // the map's period, metres

const SUN_GLOW: f32 = 9.0;    // the glow's radius, in discs

const SKY_GRAD_SIN: f32 = 0.35;
// THE CRASH FLOOR: the background ends 15° UNDER the horizon — below
// it the world is black (the crashed view), never sky
const SKY_FLOOR_SIN: f32 = 0.25881904510252074;   // sin(15°)

/** THE HOUR'S GRADE: a mean-1 colour filter of the carried strength —
 *  the ground TINTS with the hour (pink sunrise, orange sunset, navy
 *  night) without darkening; noon's white grade is the identity. */
fn gradeFilter(strength: f32) -> vec3f {
  let g = frame.grade.xyz / 255.0;
  let gm = (g.x + g.y + g.z) / 3.0;
  return mix(vec3f(1.0), g / gm, strength);
}
`;
