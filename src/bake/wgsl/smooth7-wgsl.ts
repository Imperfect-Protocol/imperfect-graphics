/** WGSL 7×7 log-normal ring smoothing kernel for baked light maps. */
export const SMOOTH7_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<r32float, write>;

// 7×7 log-normal ring kernel: radial weights follow a log-normal
// distribution peaking around a ring of radius 3.
fn ringWeight(dx : i32, dy : i32) -> f32 {
  let r = sqrt(f32(dx * dx + dy * dy));
  if (r < 1.5 || r > 3.5) { return 0.0; }
  let lr = log(max(r, 0.001));
  let d = lr - log(3.0);
  return exp(-(d * d) / (2.0 * 0.30 * 0.30));
}

@compute @workgroup_size(8, 8)
fn smooth7(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let srcDims = vec2i(textureDimensions(srcTex));
  let maxI = srcDims - vec2i(1);
  let center = vec2i(gid.xy);
  var sum = 0.0;
  var total = 0.0;
  for (var dy = -3; dy <= 3; dy++) {
    for (var dx = -3; dx <= 3; dx++) {
      let w = ringWeight(dx, dy);
      if (w > 0.0) {
        let c = clamp(center + vec2i(dx, dy), vec2i(0), maxI);
        sum += textureLoad(srcTex, c, 0).r * w;
        total += w;
      }
    }
  }
  textureStore(dstTex, center, vec4f(sum / max(total, 1.0), 0.0, 0.0, 1.0));
}
`;
