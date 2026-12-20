/** WGSL 2×2 box-filter mip generator for baked light maps. */
export const LIGHT_MIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), 0).r;
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), 0).r;
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), 0).r;
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), 0).r;
  let avg = (c00 + c10 + c01 + c11) * 0.25;
  textureStore(dstTex, vec2i(gid.xy), vec4f(avg, 0.0, 0.0, 1.0));
}
`;
