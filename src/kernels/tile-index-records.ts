/** Tile index WGSL instance record structs. */

export const WGSL_QUAD_RECORD = /* wgsl */ `
struct Quad { x: f32, y: f32, size: f32, pad: f32 };
struct Instances { quads: array<Quad> };
`;

export const WGSL_TREE_RECORD = /* wgsl */ `
struct Tree { x: f32, y: f32, z: f32, h: f32,
              r: f32, shade: f32, kind: f32, pad: f32 };
struct Instances { trees: array<Tree> };
const TREE_MAX : u32 = 8192u;
`;
