/**
 * T44 — deterministic near-field L-system flora detail.
 *
 * Seeds combine sampled terrain weight, quantised world (x, y) and the
 * instance height/size, so geometry is world-anchored and stable across
 * frames/camera motion. Distance LOD is exponential (tree depth and
 * grass leaf bands; boulder children only very close). Placement uses the
 * same lattice/hash/exclusion rules as the existing GPU flora generator.
 */

export interface FloraField {
  biomeAt(x: number, y: number): number;
  /** Final terrain height after all transformations (including erosion
   *  and hex near-field), given optional distance from the camera. */
  heightAt(x: number, y: number, distance?: number): number;
  smoothWeightsAt(x: number, y: number):
    [number, number, number, number, number];
}

export interface BranchInstance {
  readonly ax: number; readonly ay: number; readonly az: number;
  readonly length: number;
  readonly dx: number; readonly dy: number; readonly dz: number;
  readonly r0: number;
}

export interface LeafInstance {
  readonly x: number; readonly y: number; readonly z: number;
  readonly h: number; readonly r: number;
  readonly shade: number; readonly kind: number; readonly pad: number;
}

export interface GrassInstance {
  readonly x: number; readonly y: number; readonly z: number;
  readonly height: number;
  readonly leanX: number; readonly leanY: number;
  readonly width: number; readonly bend: number;
}

export interface RockDetailInstance {
  readonly x: number; readonly y: number; readonly z: number;
  readonly h: number; readonly r: number;
  readonly shade: number; readonly kind: number; readonly pad: number;
  readonly child: boolean;
}

export interface FloraDetailFrame {
  readonly branches: readonly BranchInstance[];
  readonly leaves: readonly LeafInstance[];
  readonly grass: readonly GrassInstance[];
  readonly rocks: readonly RockDetailInstance[];
}

/** Packed instance buffers (8 f32 per instance) ready for GPU upload. */
export interface FloraDetailBuffers {
  readonly branches: Float32Array;
  readonly leaves: Float32Array;
  readonly grass: Float32Array;
  readonly rocks: Float32Array;
}

/** One cached LOD level of a tree template. */
export interface TreeLevelTemplate {
  readonly branches: readonly BranchInstance[];
  readonly leaves: readonly LeafInstance[];
}

/** Cache: quantised tree seed bucket (0..10) -> k LOD levels. */
export type TreeTemplateCache = Map<number, TreeLevelTemplate[]>;

/** Per-tree cache for deterministic branch/leaf geometry across frames. */
export interface FloraDetailCache {
  readonly branches: Map<string, BranchInstance[]>;
  readonly leaves: Map<string, LeafInstance[]>;
}

export function createFloraDetailCache(): FloraDetailCache {
  return { branches: new Map(), leaves: new Map() };
}

export const TREE_LSYSTEM_RADIUS_M = 640.0;
export const TREE_MAX_DEPTH = 10;
/** Inside this radius the LOD depth is >= 2 (branches plus foliage balls);
 *  from here to TREE_LSYSTEM_RADIUS_M is the final cone-with-trunk level. */
export const TREE_BRANCH_RADIUS_M = TREE_LSYSTEM_RADIUS_M
  * (Math.log(4) / 2);
/** Exponential LOD falloff chosen so depth >= 2 exactly fills the branch
 *  radius for any TREE_MAX_DEPTH (10 levels compress smoothly inside it). */
export const TREE_LOD_FALLOFF_M = TREE_BRANCH_RADIUS_M
  / Math.log(Math.max(2, TREE_MAX_DEPTH));
/** Per-level foliage-ball growth: shallower LOD levels have exponentially
 *  fewer branches, so each remaining ball grows to keep canopy coverage.
 *  Total growth from full detail to the last ball level stays ~2.4x. */
export const LEAF_BALL_LEVEL_GROWTH = Math.pow(2.4,
  1 / Math.max(1, TREE_MAX_DEPTH - 2));
export const GRASS_RADIUS_M = 112.0;
export const GRASS_MAX_LEAVES = 3;
export const BOULDER_DETAIL_RADIUS_M = 240.0;
export const BOULDER_CHILD_RADIUS_M = 80.0;
// Multiples of the 64-thread index workgroup keep flag clearing in bounds.
export const BRANCH_MAX = 49152;
export const LEAF_MAX = 20480;
export const GRASS_MAX = 3648;
export const ROCK_DETAIL_MAX = 2048;
/** Seed buckets keep the L-system template cache tiny (11 trees x 10 levels). */
export const TREE_SEED_VALUES = 11;
const TEMPLATE_TREE_H = 10.0;
const TEMPLATE_TREE_R = 4.0;

const TEX = 512;
const TEXEL = 16.0;
const TEX_MASK = TEX - 1;
const LATTICE = 20.0;
const GRASS_LATTICE = 4.0;

/** Same WGSL hash01v / land.ts hash01 deterministic hash. */
export function hash01v(ix: number, iy: number, salt: number): number {
  let h = (Math.imul(ix | 0, 374761393)
    + Math.imul(iy | 0, 668265263)
    + Math.imul(salt | 0, 2246822519)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296.0;
}

/** Deterministic seed from terrain weight, quantised world (x, y) and size. */
export function floraSeed(terrainWeight: number, x: number, y: number,
                          height: number, size: number): number {
  const qx = Math.round(x * 16);
  const qy = Math.round(y * 16);
  const qh = Math.round(height * 32);
  const qs = Math.round(size * 32);
  const qw = Math.round(Math.max(0, Math.min(1, terrainWeight)) * 255);
  const a = hash01v(qx, qy, 2001);
  const b = hash01v(qh, qs, 2002);
  const c = hash01v(qw, qx ^ qy, 2003);
  return (a * 0.45 + b * 0.35 + c * 0.20) % 1;
}

function seededRandom(seed: number): () => number {
  let state = Math.floor((seed % 1) * 4294967296) >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Exponential tree LOD: full depth at 0 m, decaying exponentially to
 *  the cone fallback at the half-patch boundary (640 m). */
export function treeLodDepth(distanceM: number): number {
  if (distanceM >= TREE_LSYSTEM_RADIUS_M) {
    return 0;
  }
  const depth = Math.ceil(TREE_MAX_DEPTH
    * Math.exp(-distanceM / TREE_LOD_FALLOFF_M));
  return Math.max(1, Math.min(TREE_MAX_DEPTH, depth));
}

/** Grass LOD bands: 3 leaves very close, 2 at mid, 1 near the edge, 0 far. */
export function grassLodLeaves(distanceM: number): number {
  if (distanceM < GRASS_RADIUS_M / 4) return 3;
  if (distanceM < GRASS_RADIUS_M / 2) return 2;
  if (distanceM < GRASS_RADIUS_M) return 1;
  return 0;
}

/** Boulder LOD: 0 low-poly fallback, 1 root rock detail, 2 child rocks,
 *  3 grandchild rocks (the smallest only at very close range). */
export function boulderLodLevel(distanceM: number): number {
  if (distanceM >= BOULDER_DETAIL_RADIUS_M) return 0;
  if (distanceM >= BOULDER_CHILD_RADIUS_M) return 1;
  if (distanceM >= BOULDER_CHILD_RADIUS_M * 0.5) return 2;
  return 3;
}

/** Build the deterministic L-system branch segments for one tree. */
export function generateTreeBranches(tree: {
  x: number; y: number; z: number; h: number; r: number;
  conifer: boolean; shade: number; seed: number;
}, depth: number): BranchInstance[] {
  if (depth <= 0) return [];
  const rng = seededRandom(tree.seed);
  const out: BranchInstance[] = [];
  const trunkLen = tree.h * 0.52;
  const trunkR = Math.max(0.28, tree.r * 0.22);
  const visit = (ax: number, ay: number, az: number,
                 dx: number, dy: number, dz: number,
                 length: number, radius: number, level: number): void => {
    out.push({ ax, ay, az, length, dx, dy, dz, r0: radius });
    if (level <= 0) return;
    // Bounded branching (1-2 children) keeps 10 LOD levels within budget.
    const children = tree.conifer ? (rng() < 0.65 ? 2 : 1)
      : (rng() < 0.45 ? 2 : 1);
    const bx = ax + dx * length;
    const by = ay + dy * length;
    const bz = az + dz * length;
    const baseAngle = rng() * Math.PI * 2;
    for (let i = 0; i < children; i++) {
      const angle = baseAngle + (i / children) * Math.PI * 2
        + (rng() - 0.5) * 0.9;
      const spread = (tree.conifer ? 0.55 : 0.75) + (rng() - 0.5) * 0.35;
      const cl = length * (0.68 + rng() * 0.14);
      const cr = radius * (0.82 + rng() * 0.06);
      const sx = Math.cos(angle) * Math.sin(spread);
      const sy = Math.sin(angle) * Math.sin(spread);
      const sz = Math.cos(spread);
      // Tilt away from the parent axis while keeping it upward-biased.
      let nx = dx * 0.35 + sx;
      let ny = dy * 0.35 + sy;
      let nz = Math.max(0.18, dz * 0.5 + sz * 0.7);
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      visit(bx, by, bz, nx, ny, nz, cl, cr, level - 1);
    }
  };
  visit(tree.x, tree.y, tree.z, 0, 0, 1, trunkLen, trunkR, depth - 1);
  return out;
}

/** Depth of the branch hierarchy (root = 1) so leaf size can compensate
 *  for the exponential branch reduction at shallower LOD levels. */
function branchHierarchyDepth(branches: readonly BranchInstance[]): number {
  if (branches.length === 0) return 0;
  const keyOf = (x: number, y: number, z: number): string =>
    `${Math.round(x * 100)}:${Math.round(y * 100)}:${Math.round(z * 100)}`;
  const children = new Map<string, BranchInstance[]>();
  for (const b of branches) {
    const key = keyOf(b.ax, b.ay, b.az);
    const list = children.get(key) ?? [];
    list.push(b);
    children.set(key, list);
  }
  const memo = new Map<BranchInstance, number>();
  const visit = (b: BranchInstance): number => {
    const cached = memo.get(b);
    if (cached !== undefined) return cached;
    const tipKey = keyOf(b.ax + b.dx * b.length,
      b.ay + b.dy * b.length, b.az + b.dz * b.length);
    let depth = 1;
    for (const child of children.get(tipKey) ?? []) {
      depth = Math.max(depth, 1 + visit(child));
    }
    memo.set(b, depth);
    return depth;
  };
  let depth = 1;
  for (const b of branches) {
    depth = Math.max(depth, visit(b));
  }
  return depth;
}

/** Forest-coloured foliage balls on every terminal (last) branch,
 *  regardless of LOD level. Balls grow exponentially at shallower levels
 *  to compensate for the reduced branch count. Deterministic from seed. */
export function generateTreeLeaves(tree: {
  x: number; y: number; z: number; h: number; r: number;
  conifer: boolean; shade: number; seed: number;
}, branches: readonly BranchInstance[], depth?: number,
   liftToGround: boolean = true): LeafInstance[] {
  const out: LeafInstance[] = [];
  const rng = seededRandom((tree.seed + 0.6180339887) % 1);
  const keyOf = (x: number, y: number, z: number): string =>
    `${Math.round(x * 100)}:${Math.round(y * 100)}:${Math.round(z * 100)}`;
  const bases = new Set(branches.map((b) =>
    keyOf(b.ax, b.ay, b.az)));
  const level = Math.max(1, Math.min(TREE_MAX_DEPTH,
    depth ?? branchHierarchyDepth(branches)));
  if (level <= 1) {
    return out;                        // final level: trunk + cone fallback
  }
  const levelScale = Math.pow(LEAF_BALL_LEVEL_GROWTH,
    TREE_MAX_DEPTH - level);
  const baseR = tree.r * (tree.conifer ? 0.26 : 0.29) * levelScale;
  for (const b of branches) {
    const tx = b.ax + b.dx * b.length;
    const ty = b.ay + b.dy * b.length;
    const tz = b.az + b.dz * b.length;
    if (bases.has(keyOf(tx, ty, tz))) continue;
    const r = baseR * (0.8 + rng() * 0.35);
    const cz = liftToGround ? Math.max(tz, tree.z + r) : tz;
    out.push({
      x: tx, y: ty, z: cz - r,
      h: r * 2.0, r,
      shade: (tree.shade * 0.5 + rng() * 0.5) % 1,
      kind: tree.conifer ? 1 : 0, pad: rng(),
    });
  }
  return out;
}

/** Quantise a continuous tree seed into one of the 11 cached values. */
export function treeSeedBucket(seed: number): number {
  return Math.max(0, Math.min(TREE_SEED_VALUES - 1,
    Math.floor(seed * TREE_SEED_VALUES)));
}

/** Build the 10 nested LOD levels (depth 1..10) for one canonical seed
 *  template from a single full-depth tree. */
export function buildTreeTemplates(bucket: number): TreeLevelTemplate[] {
  const b = Math.max(0, Math.min(TREE_SEED_VALUES - 1,
    Math.floor(bucket)));
  const tree = {
    x: 0, y: 0, z: 0, h: TEMPLATE_TREE_H, r: TEMPLATE_TREE_R,
    conifer: b % 2 === 1, shade: b / (TREE_SEED_VALUES - 1),
    seed: (b + 0.5) / TREE_SEED_VALUES,
  };
  const full = generateTreeBranches(tree, TREE_MAX_DEPTH);
  const keyOf = (x: number, y: number, z: number): string =>
    `${Math.round(x * 1000)}:${Math.round(y * 1000)}:${Math.round(z * 1000)}`;
  const rootKey = full.length > 0
    ? keyOf(full[0]!.ax, full[0]!.ay, full[0]!.az) : "";
  const tipLevels = new Map<string, number>();
  const levelsOfBranches: number[] = [];
  for (const branch of full) {
    const baseKey = keyOf(branch.ax, branch.ay, branch.az);
    const level = baseKey === rootKey ? 0
      : (tipLevels.get(baseKey) ?? 0) + 1;
    levelsOfBranches.push(level);
    const tipKey = keyOf(branch.ax + branch.dx * branch.length,
      branch.ay + branch.dy * branch.length,
      branch.az + branch.dz * branch.length);
    tipLevels.set(tipKey, level);
  }
  const levels: TreeLevelTemplate[] = [];
  for (let depth = 1; depth <= TREE_MAX_DEPTH; depth++) {
    const branches = full.filter((_, i) => levelsOfBranches[i]! < depth);
    const leaves = generateTreeLeaves(tree, branches, depth, false);
    levels.push({ branches, leaves });
  }
  return levels;
}

/** The L-Systems Worker cache: seed bucket -> 10 LOD levels. */
export function buildTreeTemplateCache(): TreeTemplateCache {
  const cache: TreeTemplateCache = new Map();
  for (let bucket = 0; bucket < TREE_SEED_VALUES; bucket++) {
    cache.set(bucket, buildTreeTemplates(bucket));
  }
  return cache;
}

function excluded(x: number, y: number): boolean {
  const fx = (x - 600.0) / 1050.0;
  const fy = y / 420.0;
  if (fx * fx + fy * fy < 4.0) return true;
  if (x >= -250.0 && x <= 1450.0 && Math.abs(y) <= 15.0) return true;
  const rects: readonly (readonly [number, number, number, number])[] = [
    [-40, -16, 15, 95], [768, 792, -100, -15],
    [-120, 80, 95, 185], [700, 860, -185, -100],
  ];
  for (const [x0, x1, y0, y1] of rects) {
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1) return true;
  }
  const fold = (v: number): number => {
    const d = v - 4096.0 * Math.floor(v / 4096.0);
    return d > 2048.0 ? d - 4096.0 : d;
  };
  return Math.abs(fold(x - 2560.0)) < 13.0
    || Math.abs(fold(y - 2560.0)) < 13.0;
}

const TREE_DENSITY = [0.02, 0.008, 0.0, 0.85, 0.0, 0.015];

function generateTreeDetails(field: FloraField, camX: number,
                             camY: number,
                             cache?: FloraDetailCache,
                             templates?: TreeTemplateCache): {
  branches: BranchInstance[]; leaves: LeafInstance[];
} {
  const r = TREE_LSYSTEM_RADIUS_M;
  const lx0 = Math.floor((camX - r) / LATTICE) - 1;
  const lx1 = Math.floor((camX + r) / LATTICE) + 1;
  const ly0 = Math.floor((camY - r) / LATTICE) - 1;
  const ly1 = Math.floor((camY + r) / LATTICE) + 1;
  const trees: { x: number; y: number; z: number; h: number; r: number;
    conifer: boolean; shade: number; seed: number; dist: number }[] = [];
  for (let ly = ly0; ly <= ly1; ly++) {
    for (let lx = lx0; lx <= lx1; lx++) {
      const centreX = (lx + 0.5) * LATTICE;
      const centreY = (ly + 0.5) * LATTICE;
      const biome = field.biomeAt(centreX, centreY);
      if (biome === 2 || biome > 5) continue;
      const forest = biome === 3;
      const tries = forest ? 3 : 1;
      for (let k = 0; k < tries; k++) {
        const salt = 1 + k * 16;
        if (hash01v(lx, ly, salt) >= TREE_DENSITY[biome]!) continue;
        const fx = 0.15 + 0.7 * hash01v(lx, ly, 2 + k * 16);
        const fy = 0.15 + 0.7 * hash01v(lx, ly, 3 + k * 16);
        const x = (lx + (forest ? (k + fx) / 3.0 : fx)) * LATTICE;
        const y = (ly + fy) * LATTICE;
        const dist = Math.hypot(x - camX, y - camY);
        if (dist >= r || excluded(x, y)) continue;
        if (field.biomeAt(x, y) === 4) continue;
        const h = 7.0 + 4.0 * hash01v(lx, ly, 4 + k * 16);
        const rad = 3.0 + 1.5 * hash01v(lx, ly, 5 + k * 16);
        const conifer = hash01v(lx, ly, 6 + k * 16) < 0.45;
        const shade = hash01v(lx, ly, 7 + k * 16);
        const weights = field.smoothWeightsAt(x, y);
        const grassW = Math.max(0, 1 - weights[0] - weights[1]
          - weights[2] - weights[3] - weights[4]);
        const terrainWeight = forest ? weights[3]
          : Math.max(weights[1], weights[4], grassW);
        trees.push({ x, y, z: field.heightAt(x, y, dist), h, r: rad,
          conifer, shade,
          seed: floraSeed(terrainWeight, x, y, h, rad), dist });
      }
    }
  }
  trees.sort((a, b) => a.dist - b.dist || a.x - b.x || a.y - b.y);
  const branchesOut: BranchInstance[] = [];
  const leavesOut: LeafInstance[] = [];
  for (const tree of trees) {
    if (branchesOut.length >= BRANCH_MAX && leavesOut.length >= LEAF_MAX) {
      break;
    }
    const depth = treeLodDepth(tree.dist);
    if (depth <= 0) continue;
    if (templates !== undefined) {
      const tpl = templates.get(treeSeedBucket(tree.seed))?.[depth - 1];
      if (tpl === undefined) continue;
      const scaleH = tree.h / TEMPLATE_TREE_H;
      const scaleR = tree.r / TEMPLATE_TREE_R;
      for (const b of tpl.branches) {
        if (branchesOut.length >= BRANCH_MAX) break;
        branchesOut.push({
          ax: tree.x + b.ax * scaleH,
          ay: tree.y + b.ay * scaleH,
          az: tree.z + b.az * scaleH,
          length: b.length * scaleH,
          dx: b.dx, dy: b.dy, dz: b.dz,
          r0: b.r0 * scaleR,
        });
      }
      for (const l of tpl.leaves) {
        if (leavesOut.length >= LEAF_MAX) break;
        const r = l.r * scaleR;
        const cx = tree.x + l.x * scaleH;
        const cy = tree.y + l.y * scaleH;
        const centerZ = tree.z + (l.z + l.h * 0.5) * scaleH;
        const cz = Math.max(centerZ, tree.z + r);
        leavesOut.push({
          x: cx, y: cy, z: cz - r, h: r * 2.0, r,
          shade: l.shade, kind: l.kind, pad: l.pad,
        });
      }
      continue;
    }
    const key = `${tree.x.toFixed(3)}:${tree.y.toFixed(3)}:`
      + `${tree.h.toFixed(3)}:${tree.r.toFixed(3)}:`
      + `${tree.conifer ? 1 : 0}:${tree.shade.toFixed(3)}:${depth}`;
    let branches = cache?.branches.get(key);
    if (branches === undefined) {
      branches = generateTreeBranches(tree, depth);
      cache?.branches.set(key, branches);
    }
    for (const branch of branches) {
      if (branchesOut.length >= BRANCH_MAX) break;
      branchesOut.push(branch);
    }
    let leaves = cache?.leaves.get(key);
    if (leaves === undefined) {
      leaves = generateTreeLeaves(tree, branches, depth);
      cache?.leaves.set(key, leaves);
    }
    for (const leaf of leaves) {
      if (leavesOut.length >= LEAF_MAX) break;
      leavesOut.push(leaf);
    }
  }
  if (cache !== undefined && cache.branches.size > 30000) {
    cache.branches.clear();
    cache.leaves.clear();
  }
  return { branches: branchesOut, leaves: leavesOut };
}

function generateGrassDetails(field: FloraField, camX: number,
                              camY: number): GrassInstance[] {
  const r = GRASS_RADIUS_M;
  const lx0 = Math.floor((camX - r) / GRASS_LATTICE) - 1;
  const lx1 = Math.floor((camX + r) / GRASS_LATTICE) + 1;
  const ly0 = Math.floor((camY - r) / GRASS_LATTICE) - 1;
  const ly1 = Math.floor((camY + r) / GRASS_LATTICE) + 1;
  const out: GrassInstance[] = [];
  for (let ly = ly0; ly <= ly1; ly++) {
    for (let lx = lx0; lx <= lx1; lx++) {
      if (out.length >= GRASS_MAX) return out;
      const x = (lx + 0.2 + 0.6 * hash01v(lx, ly, 102)) * GRASS_LATTICE;
      const y = (ly + 0.2 + 0.6 * hash01v(lx, ly, 103)) * GRASS_LATTICE;
      const dist = Math.hypot(x - camX, y - camY);
      const leaves = grassLodLeaves(dist);
      if (leaves <= 0 || excluded(x, y)) continue;
      const weights = field.smoothWeightsAt(x, y);
      const water = weights[0];
      const rocky = weights[2];
      if (water > 0.2 || rocky > 0.6) continue;
      const grassW = Math.max(0, 1 - water - weights[1] - rocky
        - weights[3] - weights[4]);
      const density = grassW + weights[1] * 0.45 + weights[4] * 0.4;
      if (hash01v(lx, ly, 101) >= density * 0.55) continue;
      const z = field.heightAt(x, y, dist);
      const seed = floraSeed(density, x, y, z, 0.5);
      const rng = seededRandom(seed);
      for (let i = 0; i < leaves; i++) {
        if (out.length >= GRASS_MAX) return out;
        const angle = rng() * Math.PI * 2;
        const lean = 0.12 + rng() * 0.42;
        out.push({
          x: x + (rng() - 0.5) * 0.35,
          y: y + (rng() - 0.5) * 0.35,
          z,
          height: 0.32 + rng() * 0.45,
          leanX: Math.cos(angle) * lean,
          leanY: Math.sin(angle) * lean,
          width: 0.045 + rng() * 0.05,
          bend: 0.18 + rng() * 0.35,
        });
      }
    }
  }
  return out;
}

/** L-system rock recursion: every branch is a smaller seeded child rock;
 *  children only appear inside the very-close radius (depth 0..1). */
function spawnChildRocks(
  field: FloraField, out: RockDetailInstance[],
  x: number, y: number, h: number, rad: number, shade: number,
  seed: number, rng: () => number, depth: number,
  camX: number, camY: number): void {
  if (depth > 1) return;
  const count = 2 + Math.floor(rng() * 3);
  for (let i = 0; i < count; i++) {
    const ang = rng() * Math.PI * 2;
    const off = rad * (0.35 + rng() * 0.55);
    const cx = x + Math.cos(ang) * off;
    const cy = y + Math.sin(ang) * off;
    const ch = h * (0.22 + rng() * 0.28);
    const cr = rad * (0.28 + rng() * 0.25);
    const childSeed = (seed + (depth + 1) * 0.137 + i * 0.071) % 1;
    const dist = Math.hypot(cx - camX, cy - camY);
    out.push({
      x: cx, y: cy, z: field.heightAt(cx, cy, dist),
      h: ch, r: cr, shade, kind: rng(), pad: rng(), child: true,
    });
    if (depth === 0 && boulderLodLevel(dist) >= 3) {
      spawnChildRocks(field, out, cx, cy, ch, cr, shade,
        childSeed, seededRandom(childSeed), depth + 1, camX, camY);
    }
  }
}

function generateRockDetails(field: FloraField, camX: number,
                             camY: number): RockDetailInstance[] {
  const r = BOULDER_DETAIL_RADIUS_M;
  const lx0 = Math.floor((camX - r) / LATTICE) - 1;
  const lx1 = Math.floor((camX + r) / LATTICE) + 1;
  const ly0 = Math.floor((camY - r) / LATTICE) - 1;
  const ly1 = Math.floor((camY + r) / LATTICE) + 1;
  const roots: RockDetailInstance[] = [];
  const children: RockDetailInstance[] = [];
  for (let ly = ly0; ly <= ly1; ly++) {
    for (let lx = lx0; lx <= lx1; lx++) {
      if (field.biomeAt((lx + 0.5) * LATTICE,
          (ly + 0.5) * LATTICE) !== 2) continue;
      if (hash01v(lx, ly, 41) >= 0.10) continue;
      const x = (lx + 0.15 + 0.7 * hash01v(lx, ly, 42)) * LATTICE;
      const y = (ly + 0.15 + 0.7 * hash01v(lx, ly, 43)) * LATTICE;
      const dist = Math.hypot(x - camX, y - camY);
      if (boulderLodLevel(dist) < 1 || excluded(x, y)
          || field.biomeAt(x, y) !== 2) continue;
      const h = 1.0 + 2.2 * hash01v(lx, ly, 45);
      const rad = 1.2 + 2.4 * hash01v(lx, ly, 44);
      const shade = hash01v(lx, ly, 48);
      const kind = hash01v(lx, ly, 46);
      const pad = hash01v(lx, ly, 47);
      const z = field.heightAt(x, y, dist);
      roots.push({ x, y, z, h, r: rad, shade, kind, pad, child: false });
      if (boulderLodLevel(dist) >= 2) {
        const weights = field.smoothWeightsAt(x, y);
        const seed = floraSeed(weights[2], x, y, h, rad);
        const rng = seededRandom(seed);
        spawnChildRocks(field, children, x, y, h, rad, shade, seed,
          rng, 0, camX, camY);
      }
    }
  }
  roots.sort((a, b) => b.h - a.h || a.x - b.x || a.y - b.y);
  children.sort((a, b) => b.h - a.h || a.x - b.x || a.y - b.y);
  const out: RockDetailInstance[] = [];
  for (const root of roots) {
    if (out.length >= ROCK_DETAIL_MAX) return out;
    out.push(root);
  }
  for (const child of children) {
    if (out.length >= ROCK_DETAIL_MAX) return out;
    out.push(child);
  }
  return out;
}

/** Generate the deterministic near-field detail frame around the camera. */
export function generateFloraDetail(field: FloraField, camX: number,
                                    camY: number,
                                    cache?: FloraDetailCache,
                                    templates?: TreeTemplateCache):
                                    FloraDetailFrame {
  const trees = generateTreeDetails(field, camX, camY, cache, templates);
  return {
    branches: trees.branches,
    leaves: trees.leaves,
    grass: generateGrassDetails(field, camX, camY),
    rocks: generateRockDetails(field, camX, camY),
  };
}

/** Pack a detail frame into the 8-float instance buffers the GPU uploads. */
export function packFloraDetail(frame: FloraDetailFrame):
    FloraDetailBuffers {
  const branches = new Float32Array(frame.branches.length * 8);
  frame.branches.forEach((b, i) => {
    branches.set([b.ax, b.ay, b.az, b.length,
      b.dx, b.dy, b.dz, b.r0], i * 8);
  });
  const leaves = new Float32Array(frame.leaves.length * 8);
  frame.leaves.forEach((l, i) => {
    leaves.set([l.x, l.y, l.z, l.h, l.r, l.shade, l.kind, l.pad], i * 8);
  });
  const grass = new Float32Array(frame.grass.length * 8);
  frame.grass.forEach((g, i) => {
    grass.set([g.x, g.y, g.z, g.height,
      g.leanX, g.leanY, g.width, g.bend], i * 8);
  });
  const rocks = new Float32Array(frame.rocks.length * 8);
  frame.rocks.forEach((r, i) => {
    rocks.set([r.x, r.y, r.z, r.h, r.r, r.shade, r.kind, r.pad], i * 8);
  });
  return { branches, leaves, grass, rocks };
}

export interface FloraFieldData {
  biomes: Uint8Array;
  heights: Float32Array;
  smooth: Uint8Array;
  bogs?: Uint8Array;
  heights60?: Float32Array;
  heights120?: Float32Array;
  erosionMap?: Float32Array;
  hexTerrain?: boolean;
  erosion?: boolean;
  heightAt?: (x: number, y: number, distance: number) => number;
}

const PERIOD_M = 8192.0;
const ROT_TEX = 768;
const SECONDARY_TEX = 256;
const SECONDARY_TEXEL = PERIOD_M / SECONDARY_TEX;
const EROSION_K = 24.0;
const EROSION_SLOPE_MIN = 0.15;
const EROSION_SLOPE_MAX = 0.55;
const EROSION_LIFT_M = 2.0;
const HEX_NEAR_RADIUS_M = 960.0;
const HEX_FAR_FADE_M = 1280.0;

function smoothstep01(a: number, b: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function sampleBaseHeightMap(map: Float32Array, x: number,
                             y: number): number {
  const gx = x / TEXEL - 0.5;
  const gy = y / TEXEL - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const sx = gx - ix;
  const sy = gy - iy;
  const fx = sx * sx * (3.0 - 2.0 * sx);
  const fy = sy * sy * (3.0 - 2.0 * sy);
  const x0 = ix & TEX_MASK;
  const y0 = iy & TEX_MASK;
  const x1 = (x0 + 1) & TEX_MASK;
  const y1 = (y0 + 1) & TEX_MASK;
  const h00 = map[y0 * TEX + x0] ?? 0;
  const h10 = map[y0 * TEX + x1] ?? 0;
  const h01 = map[y1 * TEX + x0] ?? 0;
  const h11 = map[y1 * TEX + x1] ?? 0;
  const a = h00 + (h10 - h00) * fx;
  const b = h01 + (h11 - h01) * fx;
  return a + (b - a) * fy;
}

function sampleRotatedHeightMap(map: Float32Array, lx: number,
                                ly: number): number {
  const gx = lx / TEXEL + ROT_TEX / 2 - 0.5;
  const gy = ly / TEXEL + ROT_TEX / 2 - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const sx = gx - ix;
  const sy = gy - iy;
  const fx = sx * sx * (3.0 - 2.0 * sx);
  const fy = sy * sy * (3.0 - 2.0 * sy);
  const x0 = Math.max(0, Math.min(ROT_TEX - 1, ix));
  const y0 = Math.max(0, Math.min(ROT_TEX - 1, iy));
  const x1 = Math.max(0, Math.min(ROT_TEX - 1, ix + 1));
  const y1 = Math.max(0, Math.min(ROT_TEX - 1, iy + 1));
  const h00 = map[y0 * ROT_TEX + x0] ?? 0;
  const h10 = map[y0 * ROT_TEX + x1] ?? 0;
  const h01 = map[y1 * ROT_TEX + x0] ?? 0;
  const h11 = map[y1 * ROT_TEX + x1] ?? 0;
  const a = h00 + (h10 - h00) * fx;
  const b = h01 + (h11 - h01) * fx;
  return a + (b - a) * fy;
}

function wrapWorldPeriod(value: number): number {
  return value - Math.floor((value + PERIOD_M / 2) / PERIOD_M) * PERIOD_M;
}

function rotateLocalPoint(x: number, y: number,
                          angle: number): [number, number] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * x + s * y, -s * x + c * y];
}

function sampleSecondaryField(field: Float32Array, size: number,
                              texel: number, x: number,
                              y: number): [number, number] {
  const gx = x / texel - 0.5;
  const gy = y / texel - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const sx = gx - ix;
  const sy = gy - iy;
  const wrap = (v: number): number => ((v % size) + size) % size;
  const x0 = wrap(ix);
  const y0 = wrap(iy);
  const x1 = wrap(ix + 1);
  const y1 = wrap(iy + 1);
  const at = (xx: number, yy: number, c: number): number =>
    field[(yy * size + xx) * 2 + c] ?? 0;
  const sample = (c: number): number => {
    const a = at(x0, y0, c) + (at(x1, y0, c) - at(x0, y0, c)) * sx;
    const b = at(x0, y1, c) + (at(x1, y1, c) - at(x0, y1, c)) * sx;
    return a + (b - a) * sy;
  };
  const vx = sample(0);
  const vy = sample(1);
  const len = Math.hypot(vx, vy);
  return len > 1e-9 ? [vx / len, vy / len] : [-1.0, 0.0];
}

/** Final terrain height mirroring LandUse.heightAt: erosion sample offset +
 *  lift and hexagonal near-field height blending. */
function finalTerrainHeightAt(data: FloraFieldData, x: number, y: number,
                              distance: number): number {
  const hx = sampleBaseHeightMap(data.heights, x + TEXEL, y)
    - sampleBaseHeightMap(data.heights, x - TEXEL, y);
  const hy = sampleBaseHeightMap(data.heights, x, y + TEXEL)
    - sampleBaseHeightMap(data.heights, x, y - TEXEL);
  const slope = Math.hypot(hx, hy) / (2.0 * TEXEL);
  const t = Math.max(0, Math.min(1,
    (slope - EROSION_SLOPE_MIN) / (EROSION_SLOPE_MAX - EROSION_SLOPE_MIN)));
  const weight = t * t * (3.0 - 2.0 * t);
  let sx = x;
  let sy = y;
  let lift = 0;
  if (data.erosionMap !== undefined && data.erosion !== false) {
    const v = sampleSecondaryField(data.erosionMap, SECONDARY_TEX,
      SECONDARY_TEXEL, x, y);
    const k = EROSION_K * weight;
    sx = x - k * v[0];
    sy = y - k * v[1];
    lift = EROSION_LIFT_M * weight * weight;
  }
  const base = sampleBaseHeightMap(data.heights, sx, sy);
  const hex = data.hexTerrain === true
    && data.heights60 !== undefined && data.heights120 !== undefined;
  const n = hex ? 1.0 - smoothstep01(HEX_NEAR_RADIUS_M,
    HEX_FAR_FADE_M, distance) : 0.0;
  if (n <= 0) {
    return base + lift;
  }
  const wx = wrapWorldPeriod(sx);
  const wy = wrapWorldPeriod(sy);
  const p60 = rotateLocalPoint(wx, wy, Math.PI / 3);
  const p120 = rotateLocalPoint(wx, wy, 2 * Math.PI / 3);
  const h60 = sampleRotatedHeightMap(data.heights60!, p60[0], p60[1]);
  const h120 = sampleRotatedHeightMap(data.heights120!, p120[0], p120[1]);
  return base * (1 - 2 * n / 3) + (h60 + h120) * (n / 3) + lift;
}

/** Build the CPU field sampler from the uploaded world textures. */
export function floraFieldFromTextures(data: FloraFieldData): FloraField {
  const biomeAt = (x: number, y: number): number => {
    const ix = Math.floor(x / TEXEL) & TEX_MASK;
    const iy = Math.floor(y / TEXEL) & TEX_MASK;
    return data.biomes[iy * TEX + ix] ?? 0;
  };
  const heightAt = (x: number, y: number, distance: number = 0): number => {
    if (data.heightAt !== undefined) {
      return data.heightAt(x, y, distance);
    }
    if (data.heights60 !== undefined || data.heights120 !== undefined
        || data.erosionMap !== undefined) {
      return finalTerrainHeightAt(data, x, y, distance);
    }
    return sampleBaseHeightMap(data.heights, x, y);
  };
  const smoothWeightsAt = (x: number, y: number):
      [number, number, number, number, number] => {
    const gx = x / TEXEL - 0.5;
    const gy = y / TEXEL - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const x0 = ix & TEX_MASK;
    const y0 = iy & TEX_MASK;
    const x1 = (x0 + 1) & TEX_MASK;
    const y1 = (y0 + 1) & TEX_MASK;
    const sample = (xx: number, yy: number, c: number): number =>
      (data.smooth[(yy * TEX + xx) * 4 + c] ?? 0) / 255;
    const raw: [number, number, number, number] = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const a = sample(x0, y0, c)
        + (sample(x1, y0, c) - sample(x0, y0, c)) * sx;
      const b = sample(x0, y1, c)
        + (sample(x1, y1, c) - sample(x0, y1, c)) * sx;
      raw[c] = Math.max(0, Math.min(1, a + (b - a) * sy));
    }
    let bog = 0;
    if (data.bogs !== undefined) {
      const sampleBog = (xx: number, yy: number): number =>
        (data.bogs![yy * TEX + xx] ?? 0) / 255;
      const a = sampleBog(x0, y0)
        + (sampleBog(x1, y0) - sampleBog(x0, y0)) * sx;
      const b = sampleBog(x0, y1)
        + (sampleBog(x1, y1) - sampleBog(x0, y1)) * sx;
      bog = Math.max(0, Math.min(1, a + (b - a) * sy)) * (1 - raw[0]);
    }
    const grass = Math.max(0, 1 - raw[0] - raw[1] - raw[2] - raw[3] - bog);
    const sharpen = (w: number): number => w * w * (3 - 2 * w);
    const ws = raw.map(sharpen);
    const bs = sharpen(bog);
    const gs = sharpen(grass);
    const total = Math.max(1e-6, ws[0]! + ws[1]! + ws[2]! + ws[3]!
      + bs + gs);
    return [ws[0]! / total, ws[1]! / total, ws[2]! / total,
      ws[3]! / total, bs / total];
  };
  return { biomeAt, heightAt, smoothWeightsAt };
}
