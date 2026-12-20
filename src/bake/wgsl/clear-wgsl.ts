/** WGSL compute shader that zeroes a light-map texture. */
export const CLEAR_WGSL = /* wgsl */ `
@group(0) @binding(0) var clearOut : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn clearMap(@builtin(global_invocation_id) gid : vec3u) {
  let dims = textureDimensions(clearOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  textureStore(clearOut, vec2i(gid.xy), vec4f(0.0));
}
`;
