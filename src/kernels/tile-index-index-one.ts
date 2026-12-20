/** Tile index WGSL: the shared small-instance tile append law. */
export const WGSL_TILE_INDEX_ONE = /* wgsl */ `
// One SMALL instance's world centre + radius -> screen box -> tile
// range -> flags + list appends (the trees' law: their footprint is
// honestly inside the radius). Every branch reads the buffers/uniform:
// the conditional-ops law of this pipeline.
fn indexOne(gi : u32, centre : vec3f, radius : f32) {
  atomicStore(&flags[gi], 0u);
  let clip = frame.viewProj * vec4f(centre, 1.0);
  if (clip.w <= 0.25) {
    return;                               // behind the camera
  }
  let ndc = clip.xyz / clip.w;
  // small things far off-screen end here; everything else falls to
  // the tile clamp, which handles the frustum edges exactly
  if (radius < 1.0 && (abs(ndc.x) > 1.2 || abs(ndc.y) > 1.2)) {
    return;
  }
  let W = frame.up.w;
  let H = frame.fwd.w;
  let sx = (ndc.x * 0.5 + 0.5) * W;
  let sy = (1.0 - (ndc.y * 0.5 + 0.5)) * H;
  let rpx = frame.right.w * radius / clip.w;   // projected radius, px
  let tilePx = frame.params.w;
  let cols = i32(frame.params.y);
  let rows = i32(frame.params.z);
  let tx0 = clamp(i32(floor((sx - rpx) / tilePx)), 0, cols - 1);
  let tx1 = clamp(i32(floor((sx + rpx) / tilePx)), 0, cols - 1);
  let ty0 = clamp(i32(floor((sy - rpx) / tilePx)), 0, rows - 1);
  let ty1 = clamp(i32(floor((sy + rpx) / tilePx)), 0, rows - 1);
  if (tx0 > tx1 || ty0 > ty1 || sx + rpx < 0.0 || sx - rpx > W
      || sy + rpx < 0.0 || sy - rpx > H) {
    return;                               // outside the frustum
  }
  atomicStore(&flags[gi], 1u);            // visible: render it
  for (var ty = ty0; ty <= ty1; ty++) {
    for (var tx = tx0; tx <= tx1; tx++) {
      let tile = u32(ty) * u32(cols) + u32(tx);
      let slot = atomicAdd(&tileCounters[tile], 1u);
      if (slot < TILE_CAP) {
        tileItems[tile * TILE_CAP + slot] = gi;
      }
    }
  }
}
`;
