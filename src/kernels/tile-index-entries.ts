/** Tile index WGSL compute entry points for quads and trees. */

export const WGSL_TILE_QUAD_ENTRY = /* wgsl */ `
@compute @workgroup_size(64)
fn indexQuads(@builtin(global_invocation_id) gid : vec3u) {
  let gi = gid.x;
  if (gi >= countBuf) {
    return;
  }
  indexQuad(gi, instances.quads[gi]);
}
`;

export const WGSL_TILE_TREE_ENTRY = /* wgsl */ `
@compute @workgroup_size(64)
fn indexTrees(@builtin(global_invocation_id) gid : vec3u) {
  let gi = gid.x;
  let n = min(countBuf, TREE_MAX);
  if (gi >= n) {
    if (gi < TREE_MAX) {
      atomicStore(&flags[gi], 0u);        // stale slot: never renders
    }
    return;
  }
  let tr = instances.trees[gi];
  let centre = vec3f(tr.x, tr.y, tr.z + tr.h * 0.5);
  indexOne(gi, centre, max(tr.r * 1.5, tr.h) * 0.6);
}
`;
