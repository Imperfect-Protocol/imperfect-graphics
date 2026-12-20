/** WGSL group-0 frame uniform and world texture bindings. */
export const WGSL_FRAME_LAYOUT = /* wgsl */ `
// --- the per-frame uniform: every kernel and shader reads this ------
struct Frame {
  viewProj : mat4x4f,   // camera position + orientation -> clip
  camPos   : vec4f,     // xyz, w = the checker's eye LEVEL (the altitude law)
  right    : vec4f,     // xyz, w = focal length, framebuffer px
  up       : vec4f,     // xyz, w = framebuffer width, px
  fwd      : vec4f,     // xyz, w = framebuffer height, px
  params   : vec4f,     // K draw distance, tilesX, tilesY, tile px
  sunDir   : vec4f,     // the one sun's world direction
  features : vec4f,     // haze, relief, sunShadows, waterReflections
  zenith   : vec4f,     // the sky zenith rgb, w = the disc's angular size
  fog      : vec4f,     // the horizon fog rgb, w = the sun's brightness
  sunTint  : vec4f,     // the sun's tint rgb, w = the ambient light scale
  extras   : vec4f,     // x = checker, y = iris exposure, z = crash-floor gate
  grade    : vec4f,     // the hour's ground grade rgb (0..255), w = strength
};
@group(0) @binding(0) var<uniform> frame : Frame;
// the world's textures (group 0, shared by every kernel and shader):
// the height field (r32float, textureLoad only — unfilterable), the
// biome map (r8uint), and the tileable variation noise + its sampler
@group(0) @binding(1) var heightTex : texture_2d<f32>;
@group(0) @binding(2) var biomeTex : texture_2d<u32>;
@group(0) @binding(3) var noiseTex : texture_2d<f32>;
@group(0) @binding(4) var noiseSamp : sampler;
`;
