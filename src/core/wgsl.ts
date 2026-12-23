/**
 * The shared WGSL common — the world's LAWS in shader form, shared by
 * every kernel and draw shader in the pipeline. Each function is a
 * deliberate mirror of its CPU twin (land.ts / ground.ts): hash01,
 * heightAt (hermite), the checker law (the manual mip pyramid as TWO
 * analytic evaluations + bracket blend), the biome palettes, the
 * roads and runway paint, the relief factor, the haze law. Where the
 * CPU reads a texture and the GPU reads a texture, the math in
 * between is IDENTICAL — the parity probes (plan §7) can diff against
 * the CPU reference exactly.
 */

export const WGSL_COMMON = /* wgsl */ `
// --- the per-frame uniform: every kernel and shader reads this ------
struct Frame {
  viewProj : mat4x4f,   // camera position + orientation -> clip
  camPos   : vec4f,     // xyz, w = the checker's eye LEVEL (the altitude law)
  right    : vec4f,     // xyz, w = focal length, framebuffer px
  up       : vec4f,     // xyz, w = framebuffer width, px
  fwd      : vec4f,     // xyz, w = framebuffer height, px
  params   : vec4f,     // K draw distance, tilesX, tilesY, tile px
  sunDir   : vec4f,     // the one sun's world direction
  features : vec4f,     // haze, relief, sunShadows, tonemap
  zenith   : vec4f,     // the sky zenith rgb, w = the disc's angular size
  fog      : vec4f,     // the horizon fog rgb, w = the sun's brightness
  sunTint  : vec4f,     // the sun's tint rgb, w = the ambient light scale
  extras   : vec4f,     // x = checker, y = iris exposure, z = crash-floor gate
  grade    : vec4f,     // the hour's ground grade rgb (0..255), w = strength
  glare    : vec4f,     // x = HDR glare amount, z = saturation, w = time s
};
@group(0) @binding(0) var<uniform> frame : Frame;
// the world's textures (group 0, shared by every kernel and shader):
// the height field (r32float, textureLoad only — unfilterable), the
// biome map (r8uint), and the tileable variation noise + its sampler
@group(0) @binding(1) var heightTex : texture_2d<f32>;
@group(0) @binding(2) var biomeTex : texture_2d<u32>;
@group(0) @binding(3) var noiseTex : texture_2d<f32>;
@group(0) @binding(4) var noiseSamp : sampler;
@group(0) @binding(5) var smoothTex : texture_2d<f32>;
@group(0) @binding(6) var depthTex : texture_2d<f32>;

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

// Water: a procedural wavy normal map from prime-frequency waves.
// Each frequency animates its own phase (prime speed + offset).
fn waterWave(p: vec2f, k: vec2f, speed: f32, t: f32,
             phase0: f32) -> vec2f {
  let phase = dot(p, k) + t * speed + phase0;
  return vec2f(sin(phase), cos(phase));
}

fn waterNormal(p: vec2f, t: f32, depthM: f32, dist: f32,
                footprint: f32) -> vec3f {
  // Many prime frequencies spanning 10 m (LF) to 5 cm (HF).
  // Every coefficient is a prime number. Frequencies fade with viewing
  // distance (proportional to frequency) and with pixel footprint
  // (Nyquist band-limit, like the terrain mip filter), so waves never
  // alias into square moire.
  let d = clamp(depthM / 10.0, 0.0, 1.0);
  let gate = clamp((1000.0 - dist) / 19.0, 0.0, 1.0);
  let u1 = normalize(vec2f(2.0, 3.0));
  let k1 = u1 * (2.0 / 3.0);
  let u2 = normalize(vec2f(-5.0, 7.0));
  let k2 = u2 * (3.0 / 3.0);
  let u3 = normalize(vec2f(11.0, -13.0));
  let k3 = u3 * (5.0 / 3.0);
  let u4 = normalize(vec2f(17.0, 19.0));
  let k4 = u4 * (7.0 / 3.0);
  let u5 = normalize(vec2f(-23.0, 29.0));
  let k5 = u5 * (11.0 / 3.0);
  let u6 = normalize(vec2f(31.0, -37.0));
  let k6 = u6 * (17.0 / 3.0);
  let u7 = normalize(vec2f(41.0, 43.0));
  let k7 = u7 * (29.0 / 3.0);
  let u8 = normalize(vec2f(-53.0, 59.0));
  let k8 = u8 * (47.0 / 3.0);
  let u9 = normalize(vec2f(61.0, -67.0));
  let k9 = u9 * (79.0 / 3.0);
  let u10 = normalize(vec2f(71.0, 73.0));
  let k10 = u10 * (127.0 / 3.0);
  let u11 = normalize(vec2f(-83.0, 89.0));
  let k11 = u11 * (197.0 / 3.0);
  let u12 = normalize(vec2f(97.0, -101.0));
  let k12 = u12 * (263.0 / 3.0);
  let u13 = normalize(vec2f(103.0, 107.0));
  let k13 = u13 * (349.0 / 3.0);
  let u14 = normalize(vec2f(-109.0, 113.0));
  let k14 = u14 * (379.0 / 3.0);
  let w1 = waterWave(p, k1, 2.0, t, 3.0);
  let w2 = waterWave(p, k2, 3.0, t, 5.0);
  let w3 = waterWave(p, k3, 5.0, t, 7.0);
  let w4 = waterWave(p, k4, 7.0, t, 11.0);
  let w5 = waterWave(p, k5, 11.0, t, 13.0);
  let w6 = waterWave(p, k6, 13.0, t, 17.0);
  let w7 = waterWave(p, k7, 17.0, t, 19.0);
  let w8 = waterWave(p, k8, 19.0, t, 23.0);
  let w9 = waterWave(p, k9, 23.0, t, 29.0);
  let w10 = waterWave(p, k10, 29.0, t, 31.0);
  let w11 = waterWave(p, k11, 31.0, t, 37.0);
  let w12 = waterWave(p, k12, 37.0, t, 41.0);
  let w13 = waterWave(p, k13, 41.0, t, 43.0);
  let w14 = waterWave(p, k14, 43.0, t, 47.0);
  let h1 = gate
    * clamp(1.0 - footprint * 2.0 * 2.0 / 19.0, 0.0, 1.0);
  let h2 = gate
    * clamp(1.0 - footprint * 3.0 * 2.0 / 19.0, 0.0, 1.0);
  let h3 = gate
    * clamp(1.0 - footprint * 5.0 * 2.0 / 19.0, 0.0, 1.0);
  let h4 = gate
    * clamp(1.0 - footprint * 7.0 * 2.0 / 19.0, 0.0, 1.0);
  let h5 = gate
    * clamp(1.0 - footprint * 11.0 * 2.0 / 19.0, 0.0, 1.0);
  let h6 = gate
    * clamp(1.0 - footprint * 17.0 * 2.0 / 19.0, 0.0, 1.0);
  let h7 = clamp(1.0 - d * 29.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 29.0 * 2.0 / 19.0, 0.0, 1.0);
  let h8 = clamp(1.0 - d * 47.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 47.0 * 2.0 / 19.0, 0.0, 1.0);
  let h9 = clamp(1.0 - d * 79.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 79.0 * 2.0 / 19.0, 0.0, 1.0);
  let h10 = clamp(1.0 - d * 127.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 127.0 * 2.0 / 19.0, 0.0, 1.0);
  let h11 = clamp(1.0 - d * 197.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 197.0 * 2.0 / 19.0, 0.0, 1.0);
  let h12 = clamp(1.0 - d * 263.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 263.0 * 2.0 / 19.0, 0.0, 1.0);
  let h13 = clamp(1.0 - d * 349.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 349.0 * 2.0 / 19.0, 0.0, 1.0);
  let h14 = clamp(1.0 - d * 379.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 379.0 * 2.0 / 19.0, 0.0, 1.0);
  let dx = u1.x * w1.y * 53.0 * h1
         + u2.x * w2.y * 47.0 * h2
         + u3.x * w3.y * 43.0 * h3
         + u4.x * w4.y * 41.0 * h4
         + u5.x * w5.y * 37.0 * h5
         + u6.x * w6.y * 31.0 * h6
         + u7.x * w7.y * 29.0 * h7
         + u8.x * w8.y * 23.0 * h8
         + u9.x * w9.y * 19.0 * h9
         + u10.x * w10.y * 17.0 * h10
         + u11.x * w11.y * 13.0 * h11
         + u12.x * w12.y * 11.0 * h12
         + u13.x * w13.y * 7.0 * h13
         + u14.x * w14.y * 2.0 * h14;
  let dy = u1.y * w1.y * 53.0 * h1
         + u2.y * w2.y * 47.0 * h2
         + u3.y * w3.y * 43.0 * h3
         + u4.y * w4.y * 41.0 * h4
         + u5.y * w5.y * 37.0 * h5
         + u6.y * w6.y * 31.0 * h6
         + u7.y * w7.y * 29.0 * h7
         + u8.y * w8.y * 23.0 * h8
         + u9.y * w9.y * 19.0 * h9
         + u10.y * w10.y * 17.0 * h10
         + u11.y * w11.y * 13.0 * h11
         + u12.y * w12.y * 11.0 * h12
         + u13.y * w13.y * 7.0 * h13
         + u14.y * w14.y * 2.0 * h14;
  return normalize(vec3f(-dx / 373.0, -dy / 373.0, 1.0));
}

// Infinite hash-lattice noise: no tiling, no checker. Prime-frequency
// octaves below are evaluated at their own animated phase.
fn waterHash(ix: i32, iy: i32, salt: u32) -> f32 {
  var h = bitcast<u32>(ix) * 374761393u
        + bitcast<u32>(iy) * 668265263u
        + salt * 2246822519u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h) / 4294967296.0;
}

fn waterValue(p: vec2f, salt: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = p - vec2f(i);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = waterHash(i.x, i.y, salt);
  let b = waterHash(i.x + 1, i.y, salt);
  let c = waterHash(i.x, i.y + 1, salt);
  let d = waterHash(i.x + 1, i.y + 1, salt);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn waterPrimeRot(p: vec2f, prime: f32) -> vec2f {
  let angle = prime * 2.0;                 // each prime at its own angle
  let c = cos(angle);
  let s = sin(angle);
  return vec2f(p.x * c - p.y * s, p.x * s + p.y * c);
}
// Irregular blotchy texture for grass and mud: same prime value-noise
// lattice as water. Rendered up to 1 km from the aircraft, then flat.
fn landMottle(p: vec2f, dist: f32) -> f32 {
  let q = p / 19.0;
  let w1 = waterValue(waterPrimeRot(q, 7.0) * 7.0, 821u);
  let w2 = waterValue(waterPrimeRot(q, 17.0) * 17.0, 823u);
  let w3 = waterValue(waterPrimeRot(q, 47.0) * 47.0, 827u);
  let m = (7.0 * w1 + 17.0 * w2 + 47.0 * w3) / 71.0;
  let gate = clamp((1000.0 - dist) / 19.0, 0.0, 1.0);
  return mix(1.0, (7.0 / 10.0) + m * (3.0 / 5.0), gate);
}

// Water colour: same smoothstep value-noise approach as the terrain
// heightmap, just much tinier — infinite hash lattice, each prime
// frequency at its own angle, every coefficient a prime number.
fn waterColour(p: vec2f, t: f32, depthM: f32, dist: f32,
                footprint: f32) -> vec3f {
  let d = clamp(depthM / 10.0, 0.0, 1.0);
  let gate = clamp((1000.0 - dist) / 19.0, 0.0, 1.0);
  let base = p / 19.0;
  let warpX = waterValue(base * 3.0
    + vec2f(2.0 + t / 11.0, 3.0 + t / 13.0), 701u) - 0.5;
  let warpY = waterValue(base * 5.0
    + vec2f(5.0 - t / 17.0, 7.0 + t / 19.0), 709u) - 0.5;
  let q = base + vec2f(warpX, warpY) / 7.0;
  let w1 = waterValue(waterPrimeRot(q, 2.0) * 2.0
    + vec2f(2.0 + t / 3.0, 3.0 + t / 5.0), 719u);
  let w2 = waterValue(waterPrimeRot(q, 3.0) * 3.0
    + vec2f(3.0 + t / 5.0, 5.0 + t / 7.0), 727u);
  let w3 = waterValue(waterPrimeRot(q, 5.0) * 5.0
    + vec2f(5.0 + t / 7.0, 7.0 + t / 11.0), 733u);
  let w4 = waterValue(waterPrimeRot(q, 7.0) * 7.0
    + vec2f(7.0 + t / 11.0, 11.0 + t / 13.0), 739u);
  let w5 = waterValue(waterPrimeRot(q, 11.0) * 11.0
    + vec2f(11.0 + t / 13.0, 13.0 + t / 17.0), 743u);
  let w6 = waterValue(waterPrimeRot(q, 17.0) * 17.0
    + vec2f(13.0 + t / 17.0, 17.0 + t / 19.0), 751u);
  let w7 = waterValue(waterPrimeRot(q, 29.0) * 29.0
    + vec2f(17.0 + t / 19.0, 19.0 + t / 23.0), 757u);
  let w8 = waterValue(waterPrimeRot(q, 47.0) * 47.0
    + vec2f(19.0 + t / 23.0, 23.0 + t / 29.0), 761u);
  let w9 = waterValue(waterPrimeRot(q, 79.0) * 79.0
    + vec2f(23.0 + t / 29.0, 29.0 + t / 31.0), 769u);
  let w10 = waterValue(waterPrimeRot(q, 127.0) * 127.0
    + vec2f(29.0 + t / 31.0, 31.0 + t / 37.0), 773u);
  let w11 = waterValue(waterPrimeRot(q, 197.0) * 197.0
    + vec2f(31.0 + t / 37.0, 37.0 + t / 41.0), 787u);
  let w12 = waterValue(waterPrimeRot(q, 263.0) * 263.0
    + vec2f(37.0 + t / 41.0, 41.0 + t / 43.0), 797u);
  let w13 = waterValue(waterPrimeRot(q, 349.0) * 349.0
    + vec2f(41.0 + t / 43.0, 43.0 + t / 47.0), 809u);
  let w14 = waterValue(waterPrimeRot(q, 379.0) * 379.0
    + vec2f(43.0 + t / 47.0, 47.0 + t / 53.0), 811u);
  let h1 = gate
    * clamp(1.0 - footprint * 2.0 * 2.0 / 19.0, 0.0, 1.0);
  let h2 = gate
    * clamp(1.0 - footprint * 3.0 * 2.0 / 19.0, 0.0, 1.0);
  let h3 = gate
    * clamp(1.0 - footprint * 5.0 * 2.0 / 19.0, 0.0, 1.0);
  let h4 = gate
    * clamp(1.0 - footprint * 7.0 * 2.0 / 19.0, 0.0, 1.0);
  let h5 = gate
    * clamp(1.0 - footprint * 11.0 * 2.0 / 19.0, 0.0, 1.0);
  let h6 = gate
    * clamp(1.0 - footprint * 17.0 * 2.0 / 19.0, 0.0, 1.0);
  let h7 = clamp(1.0 - d * 29.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 29.0 * 2.0 / 19.0, 0.0, 1.0);
  let h8 = clamp(1.0 - d * 47.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 47.0 * 2.0 / 19.0, 0.0, 1.0);
  let h9 = clamp(1.0 - d * 79.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 79.0 * 2.0 / 19.0, 0.0, 1.0);
  let h10 = clamp(1.0 - d * 127.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 127.0 * 2.0 / 19.0, 0.0, 1.0);
  let h11 = clamp(1.0 - d * 197.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 197.0 * 2.0 / 19.0, 0.0, 1.0);
  let h12 = clamp(1.0 - d * 263.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 263.0 * 2.0 / 19.0, 0.0, 1.0);
  let h13 = clamp(1.0 - d * 349.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 349.0 * 2.0 / 19.0, 0.0, 1.0);
  let h14 = clamp(1.0 - d * 379.0 / 31.0, 0.0, 1.0)
    * gate
    * clamp(1.0 - footprint * 379.0 * 2.0 / 19.0, 0.0, 1.0);
  let total = 53.0 * h1 + 47.0 * h2 + 43.0 * h3 + 41.0 * h4 + 37.0 * h5 + 31.0 * h6 + 29.0 * h7 + 23.0 * h8 + 19.0 * h9 + 17.0 * h10 + 13.0 * h11 + 11.0 * h12 + 7.0 * h13 + 2.0 * h14;
  let blend = (53.0 * h1 * w1
    + 47.0 * h2 * w2
    + 43.0 * h3 * w3
    + 41.0 * h4 * w4
    + 37.0 * h5 * w5
    + 31.0 * h6 * w6
    + 29.0 * h7 * w7
    + 23.0 * h8 * w8
    + 19.0 * h9 * w9
    + 17.0 * h10 * w10
    + 13.0 * h11 * w11
    + 11.0 * h12 * w12
    + 7.0 * h13 * w13
    + 2.0 * h14 * w14) / max(total, 2.0);
  let shallowTint = vec3f(23.0, 53.0, 89.0) / 255.0;
  let deepTint = vec3f(13.0, 31.0, 59.0) / 255.0;
  let tint = mix(shallowTint, deepTint, d);
  return tint * (2.0 / 3.0 + clamp(blend, 0.0, 1.0) / 5.0);
}

// HDR glare grade: when looking into the sun with glare on, lift the
// darkness and desaturate the render (veiling glare) before exposure.
fn hdrGlare(col : vec3f) -> vec3f {
  let g = frame.glare.x;
  if (g <= 0.001) {
    return col;
  }
  let luma = dot(col, vec3f(0.2126, 0.7152, 0.0722));
  var c = mix(col, vec3f(luma), 0.35 * g);
  c = c + vec3f(0.12 * g) * (vec3f(1.0) - c);
  return c;
}

// the checker law (ground.ts): cell 12 m at level 0, one level per
// doubling of eye height above 125 ft, x1.12 brighter per level,
// 6 levels, TWO literal evaluations blended — never a flat mean
const MIP_LEVELS   : i32 = 6;
const MIP_BRIGHTEN : f32 = 1.12;
const ALT_PER_LEVEL: f32 = 125.0 * 0.3048;
const CELL         : f32 = 12.0;

// the relief factor (ground.ts SHADE_*): flat ground keeps its
// palette exactly (factor 1.0)
const SHADE_AMBIENT: f32 = 0.78;
const SHADE_SUN    : f32 = 0.22;

// the biome palettes (ground.ts PAIRS): [dark, bright] per biome
const PALETTES = array<vec3f, 10>(
  vec3f(38.0, 58.0, 30.0), vec3f(54.0, 82.0, 42.0),   // Grass
  vec3f(52.0, 40.0, 28.0), vec3f(72.0, 56.0, 38.0),   // Dry / mud
  vec3f(96.0, 96.0, 90.0), vec3f(112.0, 112.0, 104.0),// Rocky
  vec3f(40.0, 66.0, 34.0), vec3f(52.0, 82.0, 42.0),   // Forest
  vec3f(30.0, 62.0, 92.0), vec3f(42.0, 84.0, 122.0),  // Water
);

// the roads and the runway (ground.ts)
const ROAD_COLOUR = vec3f(74.0, 78.0, 84.0) / 255.0;
const ROAD_PATCH  = vec3f(78.0, 82.0, 88.0) / 255.0;
const ROAD_DASH   = vec3f(200.0, 205.0, 214.0) / 255.0;
const ROAD_SPACING: f32 = 4096.0;
const ROAD_LINE   : f32 = 2560.0;
const RUN_NEAR: f32 = -250.0;  const RUN_FAR: f32 = 1450.0;
const RUN_HALF: f32 = 15.0;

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

// Sharpened biome weights at a world point (water, dry, rocky, forest;
// grass is the remainder). Cube each weight and renormalize so borders
// between terrain textures and water stay crisp instead of blurry.
fn smoothWeightsAt(p : vec2f) -> vec4f {
  let raw = textureSampleLevel(smoothTex, noiseSamp, p / PERIOD, 0.0);
  let w = vec4f(clamp(raw.x, 0.0, 1.0), clamp(raw.y, 0.0, 1.0),
                clamp(raw.z, 0.0, 1.0), clamp(raw.w, 0.0, 1.0));
  let grass = max(0.0, 1.0 - w.x - w.y - w.z - w.w);
  let p3 = w * w * w;
  let g3 = grass * grass * grass;
  let total = max(p3.x + p3.y + p3.z + p3.w + g3, 1e-6);
  return p3 / total;
}

// Water weight at a world point (channel 0 of smoothTex, sharpened).
fn waterWeightAt(p : vec2f) -> f32 {
  return smoothWeightsAt(p).x;
}

// Normalized water depth at a world point (0 shallow, 1 deep).
fn waterDepthAt(p : vec2f) -> f32 {
  return clamp(textureSampleLevel(depthTex, noiseSamp, p / PERIOD, 0.0).r,
               0.0, 1.0);
}

// --- the terrain's height, hermite-interpolated (land.ts) -----------
// Reads the height texture exactly as the CPU heightAt reads HEIGHT:
// texel-space - 0.5, floor, smoothstep weights, 2x2 bilinear, wrapped
// by the mask (512 is a power of two). Water is flat at level 0.
fn heightAt(p: vec2f) -> f32 {
  if (waterWeightAt(p) > 0.02) {
    return 0.0;
  }
  let g = p / TEXEL - vec2f(0.5);
  let i = floor(g);
  let s = g - i;
  let fx = s.x * s.x * (3.0 - 2.0 * s.x);
  let fy = s.y * s.y * (3.0 - 2.0 * s.y);
  let x0 = i32(i.x) & (TEX - 1);
  let y0 = i32(i.y) & (TEX - 1);
  let x1 = (x0 + 1) & (TEX - 1);
  let y1 = (y0 + 1) & (TEX - 1);
  let h00 = textureLoad(heightTex, vec2<i32>(x0, y0), 0).r;
  let h10 = textureLoad(heightTex, vec2<i32>(x1, y0), 0).r;
  let h01 = textureLoad(heightTex, vec2<i32>(x0, y1), 0).r;
  let h11 = textureLoad(heightTex, vec2<i32>(x1, y1), 0).r;
  let a = h00 + (h10 - h00) * fx;
  let b = h01 + (h11 - h01) * fx;
  return a + (b - a) * fy;
}

// the surface normal, central differences at one texel (land.ts)
fn normalAt(p: vec2f) -> vec3f {
  let hx = heightAt(p + vec2f(TEXEL, 0.0)) - heightAt(p - vec2f(TEXEL, 0.0));
  let hy = heightAt(p + vec2f(0.0, TEXEL)) - heightAt(p - vec2f(0.0, TEXEL));
  let n = vec3f(-hx / (2.0 * TEXEL), -hy / (2.0 * TEXEL), 1.0);
  return normalize(n);
}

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

export const WGSL_CHECKER = /* wgsl */ `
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

// --- the roads and the runway (ground.ts), footprint-filtered ------
fn foldDist(v: f32, spacing: f32) -> f32 {
  let d = v - spacing * floor(v / spacing);
  return select(d, d - spacing, d > spacing * 0.5);
}

// the x/y family distances to the nearest road centreline
fn roadDistances(p: vec2f) -> vec2f {
  return vec2f(foldDist(p.x - ROAD_LINE, ROAD_SPACING),
               foldDist(p.y - ROAD_LINE, ROAD_SPACING));
}

// interval coverage in [0, 1] (ground.ts coverage)
fn intervalCoverage(a: f32, b: f32, lo: f32, hi: f32) -> f32 {
  let inside = min(b, hi) - max(a, lo);
  if (inside <= 0.0) {
    return 0.0;
  }
  return min(1.0, inside / (b - a));
}

// the runway slab's paint (ground.ts runwayShade, distance-faded)
fn runwayShade(x: f32, y: f32, distance: f32) -> vec3f {
  let along = x - RUN_NEAR;
  var paint = (2000.0 - distance) / 1000.0;
  paint = select(paint, 0.0, distance >= 2000.0);
  paint = select(paint, 1.0, distance <= 1000.0);
  let base = select(vec3f(96.0, 104.0, 114.0), vec3f(77.0, 85.0, 95.0),
                    (i32(floor(along / 110.0)) & 1) == 0);
  var colour = base;
  if (along <= 24.0) {
    // threshold stripes: 3.5 m bars with 2 m gaps, centre kept clear
    let bar = floor(y / 3.5);
    if (y - bar * 3.5 < 2.0 && bar != 0.0 && bar != -1.0) {
      colour = vec3f(232.0, 236.0, 244.0);
    }
  }
  let centre = along - 40.0;
  if (all(colour == base) && centre >= 0.0 && x <= RUN_FAR - 30.0
      && (centre % 50.0) < 30.0 && abs(y) <= 0.9) {
    colour = vec3f(232.0, 236.0, 244.0);
  }
  if (all(colour == base) && abs(abs(y) - RUN_HALF) <= 0.4) {
    colour = vec3f(232.0, 236.0, 244.0);
  }
  if (!all(colour == base) && paint < 1.0) {
    colour = mix(base, vec3f(232.0, 236.0, 244.0), paint);
  }
  return colour / 255.0;
}

// the full ground colour for one fragment: checker + roads + runway,
// all footprint-filtered — mirrors ground.ts sample() order
fn groundColour(p: vec2f, wU: f32, wV: f32, distance: f32,
                biome: i32, level: f32) -> vec3f {
  var colour = checkerColour(p.x, p.y, max(wU, wV), biome, level);
  // the roads: asphalt strips, box-filtered by coverage
  let d = roadDistances(p);
  let wUf = min(wU, 200.0);
  let wVf = min(wV, 200.0);
  let covX = intervalCoverage(p.x - wUf * 0.5, p.x + wUf * 0.5,
                              p.x - d.x - 4.0, p.x - d.x + 4.0);
  let covY = intervalCoverage(p.y - wVf * 0.5, p.y + wVf * 0.5,
                              p.y - d.y - 4.0, p.y - d.y + 4.0);
  let cov = max(covX, covY);
  if (cov > 0.0 && biome != 4) {
    let alongX = covX >= covY;
    let along = select(p.x, p.y, alongX);
    let lateral = select(abs(d.y), abs(d.x), alongX);
    let paving = along - 40.0 * floor(along / 40.0);
    var road = select(ROAD_PATCH, ROAD_COLOUR, paving < 20.0);
    let phase = along - 7.0 * floor(along / 7.0);
    if (lateral < 0.35 && phase < 3.0) {
      var paint = (800.0 - distance) / 500.0;
      paint = select(paint, 0.0, distance >= 800.0);
      paint = select(paint, 1.0, distance <= 300.0);
      road = mix(road, ROAD_DASH, paint);
    }
    colour = mix(colour, road, cov);
  }
  // the runway slab: painted over everything, soft edges by coverage
  let covR = intervalCoverage(p.x - min(wU, 300.0) * 0.5,
                              p.x + min(wU, 300.0) * 0.5, RUN_NEAR, RUN_FAR)
           * intervalCoverage(p.y - min(wV, 300.0) * 0.5,
                              p.y + min(wV, 300.0) * 0.5,
                              -RUN_HALF, RUN_HALF);
  if (covR > 0.0) {
    colour = mix(colour, runwayShade(p.x, p.y, distance), covR);
  }
  return colour;
}

// The smooth terrain colour: sample the continuous biome weights
// (water, dry, rocky, forest; grass = remainder), blend the palettes,
// then paint roads/runway on top. This is the smooth colour law shared
// by the GPU terrain shader (SyndiNERD's smoothstep transitions).
fn smoothGroundColour(p : vec2f, wU : f32, wV : f32, distance : f32,
                      level : f32, time : f32) -> vec3f {
  let sw = smoothWeightsAt(p);
  let wWater = sw.x;
  let wDry = sw.y;
  let wRocky = sw.z;
  let wForest = sw.w;
  let wGrass = max(0.0, 1.0 - wWater - wDry - wRocky - wForest);
  let w = max(wU, wV);
  let waterDepth = waterDepthAt(p) * 10.0;
  let fp = max(wU, wV);
  let mottleGrass = landMottle(p, distance);
  let mottleDry = landMottle(p + vec2f(13.0, 17.0), distance);
  var colour = checkerColour(p.x, p.y, w, 0, level) * wGrass * mottleGrass
             + checkerColour(p.x, p.y, w, 1, level) * wDry * mottleDry
             + checkerColour(p.x, p.y, w, 2, level) * wRocky
             + checkerColour(p.x, p.y, w, 3, level) * wForest
             + waterColour(p, time, waterDepth, distance, fp) * wWater;
  // roads: asphalt strips, box-filtered, fading out into the water
  let d = roadDistances(p);
  let wUf = min(wU, 200.0);
  let wVf = min(wV, 200.0);
  let covX = intervalCoverage(p.x - wUf * 0.5, p.x + wUf * 0.5,
                              p.x - d.x - 4.0, p.x - d.x + 4.0);
  let covY = intervalCoverage(p.y - wVf * 0.5, p.y + wVf * 0.5,
                              p.y - d.y - 4.0, p.y - d.y + 4.0);
  let cov = max(covX, covY) * clamp(1.0 - wWater * 2.0, 0.0, 1.0);
  if (cov > 0.0) {
    let alongX = covX >= covY;
    let along = select(p.x, p.y, alongX);
    let lateral = select(abs(d.y), abs(d.x), alongX);
    let paving = along - 40.0 * floor(along / 40.0);
    var road = select(ROAD_PATCH, ROAD_COLOUR, paving < 20.0);
    let phase = along - 7.0 * floor(along / 7.0);
    if (lateral < 0.35 && phase < 3.0) {
      var paint = (800.0 - distance) / 500.0;
      paint = select(paint, 0.0, distance >= 800.0);
      paint = select(paint, 1.0, distance <= 300.0);
      road = mix(road, ROAD_DASH, paint);
    }
    colour = mix(colour, road, cov);
  }
  // the runway slab: painted over everything, soft edges by coverage
  let covR = intervalCoverage(p.x - min(wU, 300.0) * 0.5,
                              p.x + min(wU, 300.0) * 0.5, RUN_NEAR, RUN_FAR)
           * intervalCoverage(p.y - min(wV, 300.0) * 0.5,
                              p.y + min(wV, 300.0) * 0.5,
                              -RUN_HALF, RUN_HALF);
  if (covR > 0.0) {
    colour = mix(colour, runwayShade(p.x, p.y, distance), covR);
  }
  return colour;
}
`;

/** The CPU twin of the WGSL hash01v — for one-off host-side rolls
 *  (the variation texture's dither). Bit-identical to land.ts's
 *  hash01 for the lattice ranges this pipeline feeds it. */
export function hash01v(ix: number, iy: number, salt: number): number {
  let h = (ix * 374761393 + iy * 668265263 + salt * 2246822519) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
