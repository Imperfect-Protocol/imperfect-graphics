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
  glare    : vec4f,     // x = HDR glare amount, y = boost, z = saturation, w = time s
  pane     : vec4f,     // x = curved side (-1 left, 0 flat, +1 right), y = edge tan, z = span rad, w = flare visibility scale
  eyeFwd   : vec4f,     // shared eye forward axis (xyz)
  eyeRight : vec4f,     // shared eye right axis (xyz)
  eyeUp    : vec4f,     // shared eye up axis (xyz)
  flareCenter : vec4f,  // EMA-smoothed flare anchor direction (world xyz)
  viewCenter  : vec4f,  // x = projection centre x, y = projection centre y (fb px)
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
@group(0) @binding(7) var bogTex : texture_2d<f32>;

// The windshield pane projection: front is the exact flat pinhole; side
// panes map the eye's horizontal angle to x (vertical stays flat
// perspective); the inner seam matches the front edge ray for every row.
fn paneRay(px : vec2f) -> vec3f {
  let W = frame.up.w;
  let f = frame.right.w;
  let C = frame.viewCenter.xy;
  if (abs(frame.pane.x) < 0.5) {
    let a = (px.x - C.x) / f;
    let b = (C.y - px.y) / f;
    return normalize(frame.fwd.xyz + a * frame.right.xyz
                                      + b * frame.up.xyz);
  }
  let paneSide = sign(frame.pane.x);
  let edgeTan = frame.pane.y;
  let azSpan = frame.pane.z;
  let t = px.x / W;
  let edgeAz = atan(edgeTan);
  let az = select(-(edgeAz + (1.0 - t) * azSpan),
                  edgeAz + t * azSpan, paneSide > 0.0);
  let b = (C.y - px.y) / f;
  return normalize(frame.fwd.xyz + tan(az) * frame.right.xyz
                                    + b * frame.up.xyz);
}

fn paneProject(world : vec3f) -> vec4f {
  let flatClip = frame.viewProj * vec4f(world, 1.0);
  if (abs(frame.pane.x) < 0.5) {
    return flatClip;
  }
  let rel = world - frame.camPos.xyz;
  let xf = dot(rel, frame.fwd.xyz);
  if (xf <= 0.2) {
    // Behind the eye: let the standard near-plane clip handle it instead
    // of letting atan2 wrap the curved screen x across the pane.
    return flatClip;
  }
  let yr = dot(rel, frame.right.xyz);
  let zu = dot(rel, frame.up.xyz);
  let paneSide = sign(frame.pane.x);
  let edgeTan = frame.pane.y;
  let azSpan = frame.pane.z;
  let edgeAz = atan(edgeTan);
  let az = atan2(yr, xf);
  let t = select((az + edgeAz + azSpan) / azSpan,
                 (az - edgeAz) / azSpan, paneSide > 0.0);
  let x = t * frame.up.w;
  let y = frame.viewCenter.y - frame.right.w * (zu / xf);
  let ndcX = (x / frame.up.w) * 2.0 - 1.0;
  let ndcY = 1.0 - (y / frame.fwd.w) * 2.0;
  return vec4f(ndcX * flatClip.w, ndcY * flatClip.w,
               flatClip.z, flatClip.w);
}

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

const DEG: f32 = 0.017453292519943295;
const TAU: f32 = 6.283185307179586;

// Rotate world coordinates into a wave's own frame.
fn waterRot(p: vec2f, angle: f32) -> vec2f {
  let c = cos(angle);
  let s = sin(angle);
  return vec2f(p.x * c + p.y * s, -p.x * s + p.y * c);
}

// Water: a procedural wavy normal map from the six exact wavelengths
// and angles. Each frequency animates its own phase.
fn waterWave(p: vec2f, k: vec2f, speed: f32, t: f32,
             phase0: f32) -> vec2f {
  let phase = dot(p, k) + t * speed + phase0;
  return vec2f(sin(phase), cos(phase));
}

fn waterNormal(p: vec2f, t: f32, depthM: f32, dist: f32,
                footprint: f32) -> vec3f {
  // Exact six water wavelengths, angles and eye-distance ranges:
  // 50cm @50m 0deg, 70cm @70m 11deg, 110cm @110m 23deg,
  // 3m @300m 35deg, 5m @500m 47deg, 7m @700m 61deg.
  let d = clamp(depthM / 10.0, 0.0, 1.0);
  let dir1 = vec2f(cos(0.0 * DEG), sin(0.0 * DEG));
  let k1 = dir1 * (TAU / 0.5);
  let dir2 = vec2f(cos(11.0 * DEG), sin(11.0 * DEG));
  let k2 = dir2 * (TAU / 0.7);
  let dir3 = vec2f(cos(23.0 * DEG), sin(23.0 * DEG));
  let k3 = dir3 * (TAU / 1.1);
  let dir4 = vec2f(cos(35.0 * DEG), sin(35.0 * DEG));
  let k4 = dir4 * (TAU / 3.0);
  let dir5 = vec2f(cos(47.0 * DEG), sin(47.0 * DEG));
  let k5 = dir5 * (TAU / 5.0);
  let dir6 = vec2f(cos(61.0 * DEG), sin(61.0 * DEG));
  let k6 = dir6 * (TAU / 7.0);
  let w1 = waterWave(p, k1, 2.0, t, 3.0);
  let w2 = waterWave(p, k2, 3.0, t, 5.0);
  let w3 = waterWave(p, k3, 5.0, t, 7.0);
  let w4 = waterWave(p, k4, 7.0, t, 11.0);
  let w5 = waterWave(p, k5, 11.0, t, 13.0);
  let w6 = waterWave(p, k6, 13.0, t, 17.0);
  let h1 = clamp((100.0 - dist) / 10.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 0.5, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 0.5, 0.0, 1.0);
  let h2 = clamp((140.0 - dist) / 14.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 0.7, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 0.7, 0.0, 1.0);
  let h3 = clamp((220.0 - dist) / 22.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 1.1, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 1.1, 0.0, 1.0);
  let h4 = clamp((600.0 - dist) / 60.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 3.0, 0.0, 1.0);
  let h5 = clamp((1000.0 - dist) / 100.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 5.0, 0.0, 1.0);
  let h6 = clamp((1400.0 - dist) / 140.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 7.0, 0.0, 1.0);
  let dx = dir1.x * w1.y * 19.0 * h1
         + dir2.x * w2.y * 17.0 * h2
         + dir3.x * w3.y * 13.0 * h3
         + dir4.x * w4.y * 11.0 * h4
         + dir5.x * w5.y * 7.0 * h5
         + dir6.x * w6.y * 5.0 * h6;
  let dy = dir1.y * w1.y * 19.0 * h1
         + dir2.y * w2.y * 17.0 * h2
         + dir3.y * w3.y * 13.0 * h3
         + dir4.y * w4.y * 11.0 * h4
         + dir5.y * w5.y * 7.0 * h5
         + dir6.y * w6.y * 5.0 * h6;
  return normalize(vec3f(-dx / 72.0, -dy / 72.0, 1.0));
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
// lattice as water. Rendered up to 600 m from the aircraft, then flat.
fn landMottle(p: vec2f, dist: f32) -> f32 {
  let q = p / 19.0;
  let w1 = waterValue(waterPrimeRot(q, 7.0) * 7.0, 821u);
  let w2 = waterValue(waterPrimeRot(q, 17.0) * 17.0, 823u);
  let w3 = waterValue(waterPrimeRot(q, 47.0) * 47.0, 827u);
  let m = (7.0 * w1 + 17.0 * w2 + 47.0 * w3) / 71.0;
  let gate = clamp((600.0 - dist) / 19.0, 0.0, 1.0);
  return mix(1.0, (7.0 / 10.0) + m * (3.0 / 5.0), gate);
}

// Water colour: same smoothstep value-noise approach as the terrain
// heightmap, just much tinier — infinite hash lattice, each prime
// frequency at its own angle, every coefficient a prime number.
fn waterColour(p: vec2f, t: f32, depthM: f32, dist: f32,
                footprint: f32) -> vec3f {
  let d = clamp(depthM / 10.0, 0.0, 1.0);
  let w1 = waterValue(waterRot(p, 0.0 * DEG) / 0.5
    + vec2f(2.0 + t / 3.0, 3.0 + t / 5.0), 719u);
  let w2 = waterValue(waterRot(p, 11.0 * DEG) / 0.7
    + vec2f(3.0 + t / 5.0, 5.0 + t / 7.0), 727u);
  let w3 = waterValue(waterRot(p, 23.0 * DEG) / 1.1
    + vec2f(5.0 + t / 7.0, 7.0 + t / 11.0), 733u);
  let w4 = waterValue(waterRot(p, 35.0 * DEG) / 3.0
    + vec2f(7.0 + t / 11.0, 11.0 + t / 13.0), 739u);
  let w5 = waterValue(waterRot(p, 47.0 * DEG) / 5.0
    + vec2f(11.0 + t / 13.0, 13.0 + t / 17.0), 743u);
  let w6 = waterValue(waterRot(p, 61.0 * DEG) / 7.0
    + vec2f(13.0 + t / 17.0, 17.0 + t / 19.0), 751u);
  let h1 = clamp((100.0 - dist) / 10.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 0.5, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 0.5, 0.0, 1.0);
  let h2 = clamp((140.0 - dist) / 14.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 0.7, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 0.7, 0.0, 1.0);
  let h3 = clamp((220.0 - dist) / 22.0, 0.0, 1.0)
    * clamp(1.0 - d * 1.1 / 1.1, 0.0, 1.0)
    * clamp(1.0 - footprint * 2.0 / 1.1, 0.0, 1.0);
  let h4 = clamp((600.0 - dist) / 60.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 3.0, 0.0, 1.0);
  let h5 = clamp((1000.0 - dist) / 100.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 5.0, 0.0, 1.0);
  let h6 = clamp((1400.0 - dist) / 140.0, 0.0, 1.0)
    * 1.0
    * clamp(1.0 - footprint * 2.0 / 7.0, 0.0, 1.0);
  let total = 19.0 * h1 + 17.0 * h2 + 13.0 * h3 + 11.0 * h4 + 7.0 * h5 + 5.0 * h6;
  let blend = (19.0 * h1 * w1
    + 17.0 * h2 * w2
    + 13.0 * h3 * w3
    + 11.0 * h4 * w4
    + 7.0 * h5 * w5
    + 5.0 * h6 * w6) / max(total, 2.0);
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

// Sampled reference-texture palettes (ground.ts TEXTURE_PALETTES +
// TREE_PALETTE): 5 weighted stops per palette, vec4(rgb, frequency).
// Order: Grass, Dry, Rocky/gravel, Forest, Water, Bog, Tree.
const PALETTE_STOPS = array<vec4f, 35>(
  // grass.jpg 9.9/21.3/46.2/17.8/4.8%, +3 dB saturation
  vec4f(50.0, 51.0, 0.0, 0.099),
  vec4f(79.0, 65.0, 0.0, 0.213),
  vec4f(106.0, 87.0, 0.0, 0.462),
  vec4f(147.0, 110.0, 33.0, 0.178),
  vec4f(174.0, 149.0, 91.0, 0.048),
  // Dry/mud pair ramp
  vec4f(38.0, 35.0, 9.0, 0.2),
  vec4f(56.0, 46.0, 13.0, 0.2),
  vec4f(74.0, 57.0, 17.0, 0.2),
  vec4f(92.0, 67.0, 21.0, 0.2),
  vec4f(110.0, 78.0, 25.0, 0.2),
  // gravel.jpg 5.9/15.9/46.1/29.7/2.4%, +3 dB saturation
  vec4f(42.0, 34.0, 10.0, 0.059),
  vec4f(76.0, 58.0, 25.0, 0.159),
  vec4f(97.0, 79.0, 41.0, 0.461),
  vec4f(114.0, 99.0, 62.0, 0.297),
  vec4f(142.0, 127.0, 89.0, 0.024),
  // forest.jpg 21.7/35.8/32.1/2.7/7.7%, net -7 dB, +3 dB saturation
  vec4f(20.0, 13.0, 0.0, 0.217),
  vec4f(43.0, 22.0, 0.0, 0.358),
  vec4f(52.0, 34.0, 0.0, 0.321),
  vec4f(55.0, 41.0, 22.0, 0.027),
  vec4f(69.0, 41.0, 7.0, 0.077),
  // Water pair ramp
  vec4f(30.0, 62.0, 92.0, 0.2),
  vec4f(33.0, 67.5, 99.5, 0.2),
  vec4f(36.0, 73.0, 107.0, 0.2),
  vec4f(39.0, 78.5, 114.5, 0.2),
  vec4f(42.0, 84.0, 122.0, 0.2),
  // bog.jpg 55.0/31.5/9.2/3.5/0.8%, -6 dB, +3 dB saturation
  vec4f(20.0, 12.0, 3.0, 0.550),
  vec4f(41.0, 26.0, 11.0, 0.315),
  vec4f(47.0, 38.0, 11.0, 0.092),
  vec4f(54.0, 43.0, 24.0, 0.035),
  vec4f(76.0, 55.0, 35.0, 0.008),
  // tree.jpg 43.6/17.1/17.1/18.5/3.7%
  vec4f(41.0, 37.0, 15.0, 0.436),
  vec4f(58.0, 72.0, 16.0, 0.171),
  vec4f(71.0, 57.0, 23.0, 0.171),
  vec4f(82.0, 87.0, 20.0, 0.185),
  vec4f(121.0, 135.0, 29.0, 0.037),
);

// Weighted palette sample: stops sit at cumulative frequency midpoints,
// with smooth interpolation between neighbours (ground.ts samplePalette).
fn weightedPalette(palette: i32, t: f32) -> vec3f {
  let base = palette * 5;
  let u = clamp(t, 0.0, 1.0);
  var acc = 0.0;
  var prevPos = 0.0;
  var prevColour = PALETTE_STOPS[base].xyz;
  for (var i = 0; i < 5; i++) {
    let stop = PALETTE_STOPS[base + i];
    let pos = acc + stop.w * 0.5;
    if (i > 0 && u <= pos) {
      let f = clamp((u - prevPos) / max(pos - prevPos, 1e-6), 0.0, 1.0);
      return mix(prevColour, stop.xyz, f) / 255.0;
    }
    prevPos = pos;
    prevColour = stop.xyz;
    acc += stop.w;
  }
  return prevColour / 255.0;
}

// Noise pick in [0, 1] for the biome colour range.
fn colourPick(p: vec2f, biome: i32) -> f32 {
  let q = p / 19.0 + vec2f(f32(biome) * 3.0, f32(biome) * 5.0);
  // Mud (1), Grass (0) and Rock (2) use 10x higher frequencies.
  let mul = select(10.0, 1.0, biome == 3);
  let w1 = waterValue(waterPrimeRot(q, 3.0) * (3.0 * mul), 901u);
  let w2 = waterValue(waterPrimeRot(q, 7.0) * (7.0 * mul), 907u);
  let m = (3.0 * w1 + 7.0 * w2) / 10.0;
  return clamp((m - 0.2) / 0.6, 0.0, 1.0);
}

// Distant forest canopy: replay the exact GPU flora planting lattice
// (20 m cells, 3 tries/cell at 0.85 density, same salts/offsets/radii)
// and return the nearest tree's palette colour inside its canopy.
fn forestCanopyColour(p: vec2f) -> vec4f {
  let cell = 20.0;
  let maxR = 6.1;
  let ix0 = i32(floor((p.x - maxR) / cell));
  let ix1 = i32(floor((p.x + maxR) / cell));
  let iy0 = i32(floor((p.y - maxR) / cell));
  let iy1 = i32(floor((p.y + maxR) / cell));
  var bestD2 = 1e9;
  var hit = false;
  var best = vec3f(0.0);
  for (var ix = ix0; ix <= ix1; ix++) {
    for (var iy = iy0; iy <= iy1; iy++) {
      for (var k = 0; k < 3; k++) {
        let ks = u32(k) * 16u;
        if (waterHash(ix, iy, 1u + ks) >= 0.85) {
          continue;
        }
        let fx = 0.15 + 0.7 * waterHash(ix, iy, 2u + ks);
        let fy = 0.15 + 0.7 * waterHash(ix, iy, 3u + ks);
        let tx = (f32(ix) + (f32(k) + fx) / 3.0) * cell;
        let ty = (f32(iy) + fy) * cell;
        let r = 3.0 + 1.5 * waterHash(ix, iy, 5u + ks);
        let conifer = waterHash(ix, iy, 6u + ks) < 0.45;
        let sr = select(r * 0.85, r * 1.35, conifer);
        let d = p - vec2f(tx, ty);
        let d2 = dot(d, d);
        if (d2 <= sr * sr && d2 < bestD2) {
          bestD2 = d2;
          hit = true;
          best = weightedPalette(6, waterHash(ix, iy, 7u + ks));
        }
      }
    }
  }
  return vec4f(best, select(0.0, 1.0, hit));
}

fn biomeColour(p: vec2f, biome: i32, dist: f32) -> vec3f {
  // Noise strength: 100% under 200 m, 0% beyond 2 km (bright colour).
  let strength = clamp((2000.0 - dist) / 1800.0, 0.0, 1.0);
  let t = mix(1.0, colourPick(p, biome), strength);
  var col = weightedPalette(biome, t);
  // Forest floor always mixes with tree canopy colours at the same
  // planting frequency/positions (the distant texture matches the trees).
  if (biome == 3) {
    let canopy = forestCanopyColour(p);
    col = mix(col, canopy.xyz, canopy.w);
  }
  return col;
}

// the roads and the runway (ground.ts, sampled from tarmac.jpg)
const ROAD_COLOUR = vec3f(71.0, 56.0, 47.0) / 255.0;
const ROAD_PATCH  = vec3f(83.0, 69.0, 58.0) / 255.0;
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

// Smooth biome weights at a world point (water, dry, rocky, forest,
// bog; grass is the remainder). Each weight wears an S-curve and is
// renormalized so borders curve gently across texels instead of
// snapping or banding.
struct SmoothWeights {
  water : f32,
  dry : f32,
  rocky : f32,
  forest : f32,
  bog : f32,
};

fn smoothWeightsAt(p : vec2f) -> SmoothWeights {
  let raw = textureSampleLevel(smoothTex, noiseSamp, p / PERIOD, 0.0);
  let bogRaw = textureSampleLevel(bogTex, noiseSamp, p / PERIOD, 0.0).r;
  let w = vec4f(clamp(raw.x, 0.0, 1.0), clamp(raw.y, 0.0, 1.0),
                clamp(raw.z, 0.0, 1.0), clamp(raw.w, 0.0, 1.0));
  // Water texels store the procedural underwater mud/bog mix in bogTex;
  // mask it out of the land weights so it only feeds the submerged bottom.
  let bog = clamp(bogRaw, 0.0, 1.0) * (1.0 - w.x);
  let grass = max(0.0, 1.0 - w.x - w.y - w.z - w.w - bog);
  let pS = w * w * (vec4f(3.0) - 2.0 * w);
  let bS = bog * bog * (3.0 - 2.0 * bog);
  let gS = grass * grass * (3.0 - 2.0 * grass);
  let total = max(pS.x + pS.y + pS.z + pS.w + bS + gS, 1e-6);
  return SmoothWeights(pS.x / total, pS.y / total, pS.z / total,
                       pS.w / total, bS / total);
}

// Water weight at a world point (water channel, sharpened).
fn waterWeightAt(p : vec2f) -> f32 {
  return smoothWeightsAt(p).water;
}

// Normalized water depth at a world point (0 shallow, 1 deep).
fn waterDepthAt(p : vec2f) -> f32 {
  return clamp(textureSampleLevel(depthTex, noiseSamp, p / PERIOD, 0.0).r,
               0.0, 1.0);
}

// --- the terrain's height, hermite-interpolated (land.ts) -----------
// Reads the height texture exactly as the CPU heightAt reads HEIGHT:
// texel-space - 0.5, floor, smoothstep weights, 2x2 bilinear, wrapped
// by the mask (512 is a power of two). Terrain stays continuous through
// the waterline; water is drawn on top where the terrain is at sea level.
fn heightAt(p: vec2f) -> f32 {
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
  let base = biome * 5;
  let d = min(PALETTE_STOPS[base].xyz * gain, vec3f(255.0)) / 255.0;
  let b = min(PALETTE_STOPS[base + 4].xyz * gain, vec3f(255.0)) / 255.0;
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
  let base = select(vec3f(96.0, 83.0, 73.0), vec3f(71.0, 56.0, 47.0),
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
  let wWater = sw.water;
  let wDry = sw.dry;
  let wRocky = sw.rocky;
  let wForest = sw.forest;
  let wBog = sw.bog;
  let wGrass = max(0.0,
    1.0 - wWater - wDry - wRocky - wForest - wBog);
  let w = max(wU, wV);
  let depthNorm = waterDepthAt(p);
  let waterDepth = depthNorm * 10.0;
  let fp = max(wU, wV);
  let waterCol = waterColour(p, time, waterDepth, distance, fp);
  let mudBase = biomeColour(p, 1, distance);
  let bogBase = biomeColour(p, 5, distance);
  let bottomMix = clamp(
    textureSampleLevel(bogTex, noiseSamp, p / PERIOD, 0.0).r,
    0.0, 1.0);
  let bottomCol = mix(mudBase, bogBase, bottomMix);
  let waterOpacity = clamp(waterDepth / 5.0, 0.0, 1.0);
  // The land under water is a procedural mud/bog terrain texture: water is
  // transparent where the bed is near the surface and opaque where it is
  // > 5 m below it.
  let waterFinal = mix(bottomCol * waterCol, waterCol, waterOpacity);
  var land = biomeColour(p, 0, distance) * wGrass
           + biomeColour(p, 1, distance) * wDry
           + biomeColour(p, 2, distance) * wRocky
           + biomeColour(p, 5, distance) * wBog;
  if (wForest > 0.0001) {
    land += biomeColour(p, 3, distance) * wForest;
  }
  // Terrain colour bands up to 1 km; beyond 4 km a single colour which
  // is the blend of all biome colours; interpolate between.
  let landWeight = wGrass + wDry + wRocky + wForest + wBog;
  let terrainAverage = vec3f(70.125, 63.25, 21.5) / 255.0;
  let farBlend = clamp((distance - 1000.0) / 3000.0, 0.0, 1.0);
  land = mix(land, terrainAverage * landWeight, farBlend);
  var colour = land + waterFinal * wWater;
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
