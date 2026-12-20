/** WGSL mip-generation shaders for 2D textures and texture arrays. */

export function mipgenShader(format: string): string {
  return /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d<${format}, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), 0);
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), 0);
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), 0);
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), 0);
  textureStore(dstTex, vec2i(gid.xy), (c00 + c10 + c01 + c11) * 0.25);
}
`;
}

export function mipgenArrayShader(format: string, layers: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d_array<f32>;
@group(0) @binding(1) var dstTex : texture_storage_2d_array<${format}, write>;

@compute @workgroup_size(8, 8)
fn mipgen(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= ${layers}u) {
    return;
  }
  let srcDims = vec2i(textureDimensions(srcTex));
  let base = vec2i(gid.xy) * 2;
  let layer = i32(gid.z);
  let c00 = textureLoad(srcTex, min(base + vec2i(0, 0), srcDims - 1), layer, 0);
  let c10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDims - 1), layer, 0);
  let c01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDims - 1), layer, 0);
  let c11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDims - 1), layer, 0);
  textureStore(dstTex, vec2i(gid.xy), layer, (c00 + c10 + c01 + c11) * 0.25);
}
`;
}
