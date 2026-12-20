/** WGSL checker, relief, biome palette and road constants. */
export const WGSL_GROUND_CONSTANTS = /* wgsl */ `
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
  vec3f(58.0, 86.0, 42.0), vec3f(74.0, 106.0, 56.0),   // Grass
  vec3f(68.0, 50.0, 32.0), vec3f(84.0, 62.0, 40.0),   // Dry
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
`;
