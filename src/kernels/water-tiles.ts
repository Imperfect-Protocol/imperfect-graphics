/**
 * T45 close-range water tile simulation.
 *
 * A deterministic, visual-only fake CFD for the camera's near-field water:
 *   - immutable static interaction field computed lazily per 192 m water tile
 *     (push-away vectors, shore/bottom contact normals + reflection strength,
 *     depth damping/shoaling, initial procedural wave seed and impulses);
 *   - lazy per-water-tile dynamic state (height, velocity, energy), seeded
 *     when the tile enters the near-field + 192 m neighbour ring, retained
 *     while active, discarded on leaving, re-seeded on re-entry;
 *   - fixed-step shallow-water-style wave update with superposition,
 *     push-away acceleration, contact reflection, damping/shoaling and seed
 *     relaxation;
 *   - a packed GPU storage-buffer grid the terrain shader samples for
 *     close-range mesh height/slope.
 *
 * Nothing here touches gameplay/physics water: it is renderer-only state.
 */

export const WATER_TILE_SIZE_M = 192.0;
export const WATER_TILE_GRID = 8;
export const WATER_CELL_SIZE_M = WATER_TILE_SIZE_M / WATER_TILE_GRID;
export const WATER_TILE_CELLS = WATER_TILE_GRID * WATER_TILE_GRID;
export const WATER_MAX_GRID = 48;
export const WATER_MAX_TILES = WATER_MAX_GRID * WATER_MAX_GRID;
/** Water CFD Thread default runs at 100 Hz; each fixed step covers 10 ms. */
export const WATER_STEP_SECONDS = 0.01;
export const WATER_SEED_AMP_M = 4.95;
/** GPU/ring-buffer payload: vec4 header (originX, originY, cols, rows)
 *  followed by [height, normalX, normalY] per cell for up to
 *  WATER_MAX_TILES tiles. */
export const WATER_MAP_HEADER_FLOATS = 4;
export const WATER_MAP_FLOATS_PER_CELL = 3;
export const WATER_MAP_MAX_CELLS = WATER_MAX_TILES * WATER_TILE_CELLS;
/** Height map starts at header+4; normal map (nx, ny) follows it. */
export const WATER_MAP_NORMAL_OFFSET_FLOATS =
  WATER_MAP_HEADER_FLOATS + WATER_MAP_MAX_CELLS;
export const WATER_MAP_PAYLOAD_FLOATS = WATER_MAP_HEADER_FLOATS
  + WATER_MAP_MAX_CELLS * WATER_MAP_FLOATS_PER_CELL;
export const WATER_MAP_PAYLOAD_BYTES = WATER_MAP_PAYLOAD_FLOATS * 4;
export const WATER_MAP_RING_CAPACITY = 8;
const WATER_STATIC_CACHE_MAX = 2048;

const WAVE_G = 24.0;
const WAVE_H = 24.0;
const PUSH_ACCEL = 0.02;
const POKE_RELAX = 0.04;
const MAX_WAVE_HEIGHT = 9.0;
const MAX_WAVE_VELOCITY = 18.0;
const WATER_CELL_MIN = 0.002;
/** Extra simulated water radius beyond the near-field edge (3 far cells). */
export const WATER_SIM_EXTRA_M = 576.0;

const DEG = Math.PI / 180;
const TAU = Math.PI * 2;
const WAVE_ANGLES = [11, 23, 35, 47].map((a) => a * DEG);
const WAVE_LENGTHS = [48, 72, 108, 156];
const WAVE_WEIGHTS = [0.55, 0.32, 0.20, 0.12];
const WAVE_OFFSETS = [5, 7, 11, 13];
const WAVE_SPEEDS = [2.0, 3.0, 5.0, 7.0];

export interface WaterTerrainData {
  readonly heights: Float32Array;
  readonly smooth: Uint8Array;
  readonly depths: Uint8Array;
  readonly size: number;
  readonly texel: number;
}

/** Immutable static field for one 192 m tile. */
export interface StaticWaterTile {
  readonly tx: number;
  readonly ty: number;
  readonly waterMask: Float32Array;
  readonly pushX: Float32Array;
  readonly pushY: Float32Array;
  readonly normalX: Float32Array;
  readonly normalY: Float32Array;
  readonly contact: Float32Array;
  readonly damping: Float32Array;
  readonly shoal: Float32Array;
  /** Initial state from the original procedural field (all four frequencies);
   *  the worker seeds from this once and then simulates forward without it. */
  readonly seedH: Float32Array;
  readonly seedVx: Float32Array;
  readonly seedVy: Float32Array;
  readonly impulse: Float32Array;
  /** Procedural field that continuously pokes the simulation. */
  readonly waveAmp: Float32Array;
  readonly wavePhase: Float32Array;
}

interface WaterTileState {
  readonly tx: number;
  readonly ty: number;
  readonly field: StaticWaterTile;
  /** Interleaved cells: [height, vx, vy, energy] per cell. */
  readonly state: Float32Array;
}

export interface WaterTilePack {
  /** vec4f: origin tile x, origin tile y, columns, rows. */
  readonly header: Float32Array;
  /** Interleaved vec4f cells for the active grid (cols * rows * 64). */
  readonly cells: Float32Array;
  readonly originX: number;
  readonly originY: number;
  readonly cols: number;
  readonly rows: number;
}

function clamp01(value: number): number {
  return Math.max(0.0, Math.min(1.0, value));
}

function hash01(ix: number, iy: number, salt: number): number {
  let h = Math.imul(ix | 0, 374761393)
    ^ Math.imul(iy | 0, 668265263)
    ^ Math.imul(salt | 0, 2246822519);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function wrapIndex(index: number, size: number): number {
  const n = index % size;
  return n < 0 ? n + size : n;
}

function tileKey(tx: number, ty: number): string {
  return `${tx},${ty}`;
}

export class WaterTileSimulation {
  private readonly staticCache = new Map<string, StaticWaterTile | null>();
  private readonly tiles = new Map<string, WaterTileState>();
  private gridOriginX = 0;
  private gridOriginY = 0;
  private gridCols = 0;
  private gridRows = 0;
  private curGrid = new Float32Array(0);
  private nextGrid = new Float32Array(0);
  private packGrid = new Float32Array(0);
  private accumulator = 0;
  private lastTime: number | null = null;
  private simTime = 0;

  constructor(private readonly data: WaterTerrainData) {}

  /** Number of currently retained water tiles. */
  get activeTileCount(): number {
    return this.tiles.size;
  }

  /** Active grid bounds used by the packed GPU buffer. */
  get activeGrid(): {
    originX: number; originY: number; cols: number; rows: number;
  } {
    return {
      originX: this.gridOriginX,
      originY: this.gridOriginY,
      cols: this.gridCols,
      rows: this.gridRows,
    };
  }

  hasActiveTile(tx: number, ty: number): boolean {
    return this.tiles.has(tileKey(tx, ty));
  }

  activeTileCoords(): readonly { tx: number; ty: number }[] {
    return [...this.tiles.values()].map((tile) => ({
      tx: tile.tx, ty: tile.ty,
    }));
  }

  /** Retained dynamic state for a tile, or null when not active. */
  activeStateAt(tx: number, ty: number): Float32Array | null {
    return this.tiles.get(tileKey(tx, ty))?.state ?? null;
  }

  /** Immutable static field for a tile (null for non-water tiles). */
  staticTileAt(tx: number, ty: number): StaticWaterTile | null {
    const key = tileKey(tx, ty);
    if (this.staticCache.has(key)) {
      return this.staticCache.get(key) ?? null;
    }
    const field = this.computeStaticTile(tx, ty);
    this.staticCache.set(key, field);
    if (this.staticCache.size > WATER_STATIC_CACHE_MAX) {
      const oldest = this.staticCache.keys().next().value;
      if (oldest !== undefined) {
        this.staticCache.delete(oldest);
      }
    }
    return field;
  }

  /** Seed or re-seed a tile's dynamic state from its immutable static field. */
  private seedTile(field: StaticWaterTile): WaterTileState {
    const state = new Float32Array(WATER_TILE_CELLS * 4);
    for (let i = 0; i < WATER_TILE_CELLS; i++) {
      if (field.waterMask[i]! <= WATER_CELL_MIN) {
        continue;
      }
      const si = i * 4;
      const impulse = field.impulse[i]!;
      state[si] = field.seedH[i]! + impulse * 0.35;
      state[si + 1] = field.seedVx[i]! + field.pushX[i]! * 0.4
        + field.normalX[i]! * impulse * 0.5;
      state[si + 2] = field.seedVy[i]! + field.pushY[i]! * 0.4
        + field.normalY[i]! * impulse * 0.5;
      state[si + 3] = impulse;
    }
    return { tx: field.tx, ty: field.ty, field, state };
  }

  /**
   * Update the active tile cache around the camera near-field tile and
   * advance the fake CFD by fixed steps for the elapsed time.
   * Returns true when the active set or state changed (needs GPU upload).
   */
  update(camX: number, camY: number, nearHalf: number,
         timeSeconds: number, stepSeconds: number = WATER_STEP_SECONDS): boolean {
    const step = Number.isFinite(stepSeconds) && stepSeconds > 0
      ? stepSeconds : WATER_STEP_SECONDS;
    const changed = this.updateActiveTiles(camX, camY, nearHalf);
    if (this.lastTime === null) {
      this.lastTime = timeSeconds;
      return changed;
    }
    let dt = timeSeconds - this.lastTime;
    if (!Number.isFinite(dt) || dt < 0) {
      dt = 0;
    }
    this.lastTime = timeSeconds;
    if (dt > 0.25) {
      dt = 0.25;
    }
    this.accumulator += dt;
    let stepped = false;
    let steps = 0;
    while (this.accumulator >= step && steps < 4) {
      this.stepActive(step);
      this.accumulator -= step;
      steps += 1;
      stepped = true;
    }
    if (steps === 4) {
      this.accumulator = 0;
    }
    return changed || stepped;
  }

  /** Advance all retained tiles by one explicit fixed step. */
  step(dt: number = WATER_STEP_SECONDS): void {
    if (dt > 0 && Number.isFinite(dt)) {
      this.stepActive(dt);
    }
  }

  /** Write the water map (header + [height, normalX, normalY] per cell)
   *  into a caller-owned ring/GPU payload view. Normals are derived from
   *  the simulated height field in the Water CFD Worker. */
  packWaterMap(out: Float32Array, offset: number = 0): void {
    const cols = this.gridCols;
    const rows = this.gridRows;
    out[offset] = this.gridOriginX;
    out[offset + 1] = this.gridOriginY;
    if (cols === 0 || rows === 0 || this.tiles.size === 0) {
      out[offset + 2] = 0;
      out[offset + 3] = 0;
      return;
    }
    out[offset + 2] = cols;
    out[offset + 3] = rows;
    const cellsBase = offset + WATER_MAP_HEADER_FLOATS;
    const normalBase = offset + WATER_MAP_NORMAL_OFFSET_FLOATS;
    const cellsPerTile = WATER_TILE_CELLS;
    const totalCells = cols * rows * cellsPerTile;
    out.fill(0, cellsBase, cellsBase + totalCells);
    out.fill(0, normalBase, normalBase + totalCells * 2);
    let heights = this.packGrid;
    if (heights.length !== totalCells) {
      heights = new Float32Array(totalCells);
      this.packGrid = heights;
    } else {
      heights.fill(0);
    }
    for (const tile of this.tiles.values()) {
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const gridBase = (row * cols + col) * cellsPerTile;
      for (let i = 0; i < WATER_TILE_CELLS; i++) {
        heights[gridBase + i] = tile.state[i * 4]!;
      }
    }
    const cell = WATER_CELL_SIZE_M;
    const inv2Cell = 1.0 / (2.0 * cell);
    for (const tile of this.tiles.values()) {
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const tileBase = (row * cols + col) * cellsPerTile;
      for (let cy = 0; cy < WATER_TILE_GRID; cy++) {
        for (let cx = 0; cx < WATER_TILE_GRID; cx++) {
          const i = cy * WATER_TILE_GRID + cx;
          if (tile.field.waterMask[i]! <= WATER_CELL_MIN) {
            continue;
          }
          const gx = tile.tx * WATER_TILE_GRID + cx;
          const gy = tile.ty * WATER_TILE_GRID + cy;
          const h = heights[tileBase + i]!;
          const hL = this.packGridValue(heights, gx - 1, gy);
          const hR = this.packGridValue(heights, gx + 1, gy);
          const hD = this.packGridValue(heights, gx, gy - 1);
          const hU = this.packGridValue(heights, gx, gy + 1);
          const dhdx = (hR - hL) * inv2Cell;
          const dhdy = (hU - hD) * inv2Cell;
          const invLen = 1.0 / Math.hypot(dhdx, dhdy, 1.0);
          const cellIndex = tileBase + i;
          out[cellsBase + cellIndex] = h;
          const normalIndex = normalBase + cellIndex * 2;
          out[normalIndex] = -dhdx * invLen;
          out[normalIndex + 1] = -dhdy * invLen;
        }
      }
    }
  }

  /** Pack the active grid for the GPU storage buffer. */
  pack(): WaterTilePack {
    const cols = this.gridCols;
    const rows = this.gridRows;
    const header = new Float32Array([
      this.gridOriginX, this.gridOriginY, cols, rows,
    ]);
    if (cols === 0 || rows === 0 || this.tiles.size === 0) {
      header[2] = 0;
      header[3] = 0;
      return {
        header, cells: new Float32Array(0),
        originX: this.gridOriginX, originY: this.gridOriginY,
        cols: 0, rows: 0,
      };
    }
    const cellsPerTile = WATER_TILE_CELLS * 4;
    const cells = new Float32Array(cols * rows * cellsPerTile);
    for (const tile of this.tiles.values()) {
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const base = (row * cols + col) * cellsPerTile;
      cells.set(tile.state, base);
    }
    return {
      header, cells,
      originX: this.gridOriginX, originY: this.gridOriginY,
      cols, rows,
    };
  }

  /** Seed tiles entering the active near-field + 192 m neighbour ring and
   *  discard tiles that left it. Only water tiles allocate state. */
  private updateActiveTiles(camX: number, camY: number,
                            nearHalf: number): boolean {
    const snappedX = Math.floor(camX / 12.0) * 12.0;
    const snappedY = Math.floor(camY / 12.0) * 12.0;
    const limit = nearHalf + WATER_SIM_EXTRA_M;
    const minTx = Math.floor((snappedX - limit) / WATER_TILE_SIZE_M);
    const maxTx = Math.floor((snappedX + limit) / WATER_TILE_SIZE_M);
    const minTy = Math.floor((snappedY - limit) / WATER_TILE_SIZE_M);
    const maxTy = Math.floor((snappedY + limit) / WATER_TILE_SIZE_M);
    let changed = false;
    const desired = new Set<string>();
    for (let ty = minTy; ty <= maxTy; ty++) {
      for (let tx = minTx; tx <= maxTx; tx++) {
        const key = tileKey(tx, ty);
        desired.add(key);
        if (this.tiles.has(key)) {
          continue;
        }
        const field = this.staticTileAt(tx, ty);
        if (field === null) {
          continue;
        }
        this.tiles.set(key, this.seedTile(field));
        changed = true;
      }
    }
    for (const key of [...this.tiles.keys()]) {
      if (!desired.has(key)) {
        this.tiles.delete(key);
        changed = true;
      }
    }
    const cols = maxTx - minTx + 1;
    const rows = maxTy - minTy + 1;
    if (minTx !== this.gridOriginX || minTy !== this.gridOriginY
        || cols !== this.gridCols || rows !== this.gridRows) {
      this.gridOriginX = minTx;
      this.gridOriginY = minTy;
      this.gridCols = cols;
      this.gridRows = rows;
      changed = true;
    }
    return changed;
  }

  private computeStaticTile(tx: number, ty: number): StaticWaterTile | null {
    const n = WATER_TILE_GRID;
    const count = n * n;
    const waterMask = new Float32Array(count);
    const pushX = new Float32Array(count);
    const pushY = new Float32Array(count);
    const normalX = new Float32Array(count);
    const normalY = new Float32Array(count);
    const contact = new Float32Array(count);
    const damping = new Float32Array(count);
    const shoal = new Float32Array(count);
    const seedH = new Float32Array(count);
    const seedVx = new Float32Array(count);
    const seedVy = new Float32Array(count);
    const impulse = new Float32Array(count);
    const waveAmp = new Float32Array(count);
    const wavePhase = new Float32Array(count * WAVE_ANGLES.length);
    const cell = WATER_CELL_SIZE_M;
    let hasWater = false;

    for (let cy = 0; cy < n; cy++) {
      for (let cx = 0; cx < n; cx++) {
        const i = cy * n + cx;
        const wx = tx * WATER_TILE_SIZE_M + (cx + 0.5) * cell;
        const wy = ty * WATER_TILE_SIZE_M + (cy + 0.5) * cell;
        const center = this.sampleTerrain(wx, wy);
        const left = this.sampleTerrain(wx - cell, wy);
        const right = this.sampleTerrain(wx + cell, wy);
        const down = this.sampleTerrain(wx, wy - cell);
        const up = this.sampleTerrain(wx, wy + cell);
        const water = clamp01(center.water);
        const depth = clamp01(center.depth);
        waterMask[i] = water;
        if (water > WATER_CELL_MIN) {
          hasWater = true;
        }
        const gx = right.depth - left.depth;
        const gy = up.depth - down.depth;
        const len = Math.hypot(gx, gy);
        const inv = len > 1e-6 ? 1.0 / len : 0.0;
        const nx = gx * inv;
        const ny = gy * inv;
        const pushStrength = Math.min(1.0, len * 2.5);
        pushX[i] = nx * pushStrength;
        pushY[i] = ny * pushStrength;
        normalX[i] = nx;
        normalY[i] = ny;
        const shallow = 1.0 - clamp01(depth / 0.35);
        const shore = 1.0 - water;
        const c = clamp01(Math.max(shore, shallow));
        contact[i] = c;
        const depthFactor = clamp01(depth / 0.5);
        damping[i] = 0.9999 + 0.0001 * depthFactor;
        // Shore/bottom shoaling: dramatically larger wave response near land.
        shoal[i] = 1.0 + 1.5 * c;
        const amp = WATER_SEED_AMP_M * water
          * (0.35 + 0.65 * depthFactor) + 1.1 * c;
        waveAmp[i] = amp;
        let h = 0.0;
        let vx = 0.0;
        let vy = 0.0;
        for (let w = 0; w < WAVE_ANGLES.length; w++) {
          const angle = WAVE_ANGLES[w]!;
          const k = TAU / WAVE_LENGTHS[w]!;
          const dx = Math.cos(angle) * k;
          const dy = Math.sin(angle) * k;
          const phase = wx * dx + wy * dy + WAVE_OFFSETS[w]!;
          wavePhase[i * WAVE_ANGLES.length + w] = phase;
          const weight = WAVE_WEIGHTS[w]!;
          h += weight * Math.sin(phase);
          vx += weight * Math.cos(phase) * dx;
          vy += weight * Math.cos(phase) * dy;
        }
        seedH[i] = amp * h;
        seedVx[i] = Math.max(-7.5, Math.min(7.5, amp * vx * 4.0));
        seedVy[i] = Math.max(-7.5, Math.min(7.5, amp * vy * 4.0));
        const gcx = tx * n + cx;
        const gcy = ty * n + cy;
        impulse[i] = c * (0.4 + 0.6 * hash01(gcx, gcy, 91));
      }
    }
    if (!hasWater) {
      return null;
    }
    return {
      tx, ty, waterMask, pushX, pushY, normalX, normalY, contact,
      damping, shoal, seedH, seedVx, seedVy, impulse, waveAmp, wavePhase,
    };
  }

  private sampleTerrain(x: number, y: number): {
    height: number; water: number; depth: number;
  } {
    const data = this.data;
    const size = data.size;
    const texel = data.texel;
    const period = size * texel;
    const wx = x - Math.floor(x / period) * period;
    const wy = y - Math.floor(y / period) * period;
    const gx = wx / texel - 0.5;
    const gy = wy / texel - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const fx = sx * sx * (3.0 - 2.0 * sx);
    const fy = sy * sy * (3.0 - 2.0 * sy);
    const x0 = wrapIndex(ix, size);
    const y0 = wrapIndex(iy, size);
    const x1 = wrapIndex(ix + 1, size);
    const y1 = wrapIndex(iy + 1, size);
    const idx00 = y0 * size + x0;
    const idx10 = y0 * size + x1;
    const idx01 = y1 * size + x0;
    const idx11 = y1 * size + x1;
    const bilinear = (a00: number, a10: number, a01: number,
                      a11: number): number => {
      const a = a00 + (a10 - a00) * fx;
      const b = a01 + (a11 - a01) * fx;
      return a + (b - a) * fy;
    };
    const height = bilinear(
      data.heights[idx00]!, data.heights[idx10]!,
      data.heights[idx01]!, data.heights[idx11]!);
    const water = bilinear(
      data.smooth[idx00 * 4]!, data.smooth[idx10 * 4]!,
      data.smooth[idx01 * 4]!, data.smooth[idx11 * 4]!) / 255.0;
    const depth = bilinear(
      data.depths[idx00]!, data.depths[idx10]!,
      data.depths[idx01]!, data.depths[idx11]!) / 255.0;
    return { height, water, depth };
  }

  private gridCellIndex(gx: number, gy: number): number {
    if (this.gridCols === 0 || this.gridRows === 0) {
      return -1;
    }
    const tx = Math.floor(gx / WATER_TILE_GRID);
    const ty = Math.floor(gy / WATER_TILE_GRID);
    const col = tx - this.gridOriginX;
    const row = ty - this.gridOriginY;
    if (col < 0 || row < 0 || col >= this.gridCols || row >= this.gridRows) {
      return -1;
    }
    const cx = gx - tx * WATER_TILE_GRID;
    const cy = gy - ty * WATER_TILE_GRID;
    return (row * this.gridCols + col) * WATER_TILE_CELLS
      + cy * WATER_TILE_GRID + cx;
  }

  private packGridValue(grid: Float32Array, gx: number, gy: number): number {
    const index = this.gridCellIndex(gx, gy);
    return index < 0 ? 0.0 : grid[index]!;
  }

  private gridIndex(gx: number, gy: number): number {
    const cellIndex = this.gridCellIndex(gx, gy);
    return cellIndex < 0 ? -1 : cellIndex * 4;
  }

  private gridValue(grid: Float32Array, gx: number, gy: number,
                    channel: number): number {
    const index = this.gridIndex(gx, gy);
    return index < 0 ? 0.0 : grid[index + channel]!;
  }

  private stepActive(dt: number): void {
    if (this.tiles.size === 0 || this.gridCols === 0
        || this.gridRows === 0) {
      return;
    }
    this.simTime += dt;
    const cols = this.gridCols;
    const rows = this.gridRows;
    const cellsPerTile = WATER_TILE_CELLS * 4;
    const total = cols * rows * cellsPerTile;
    let cur = this.curGrid;
    if (cur.length !== total) {
      cur = new Float32Array(total);
    } else {
      cur.fill(0);
    }
    let next = this.nextGrid;
    if (next.length !== total) {
      next = new Float32Array(total);
    } else {
      next.fill(0);
    }
    for (const tile of this.tiles.values()) {
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const base = (row * cols + col) * cellsPerTile;
      cur.set(tile.state, base);
    }
    const cell = WATER_CELL_SIZE_M;
    const inv2Cell = 1.0 / (2.0 * cell);
    // Symplectic (stable) split: update height from old velocities, then
    // velocity from the new height field.
    for (const tile of this.tiles.values()) {
      const field = tile.field;
      const state = tile.state;
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const base = (row * cols + col) * cellsPerTile;
      for (let cy = 0; cy < WATER_TILE_GRID; cy++) {
        for (let cx = 0; cx < WATER_TILE_GRID; cx++) {
          const i = cy * WATER_TILE_GRID + cx;
          if (field.waterMask[i]! <= WATER_CELL_MIN) {
            continue;
          }
          const si = i * 4;
          const gx = tile.tx * WATER_TILE_GRID + cx;
          const gy = tile.ty * WATER_TILE_GRID + cy;
          const h = state[si]!;
          const vxL = this.gridValue(cur, gx - 1, gy, 1);
          const vxR = this.gridValue(cur, gx + 1, gy, 1);
          const vyD = this.gridValue(cur, gx, gy - 1, 2);
          const vyU = this.gridValue(cur, gx, gy + 1, 2);
          const damp = field.damping[i]!;
          const div = (vxR - vxL + vyU - vyD) * inv2Cell;
          let nh = h - WAVE_H * div * dt;
          nh *= Math.min(1.0, damp + 0.02);
          const amp = field.waveAmp[i]!;
          let targetH = 0.0;
          for (let w = 0; w < WAVE_ANGLES.length; w++) {
            const phase = field.wavePhase[i * WAVE_ANGLES.length + w]!
              + this.simTime * WAVE_SPEEDS[w]!;
            targetH += WAVE_WEIGHTS[w]! * Math.sin(phase);
          }
          targetH *= amp;
          nh += (targetH - h) * POKE_RELAX;
          nh = Math.max(-MAX_WAVE_HEIGHT,
            Math.min(MAX_WAVE_HEIGHT, nh));
          next[base + si] = nh;
        }
      }
    }
    for (const tile of this.tiles.values()) {
      const field = tile.field;
      const state = tile.state;
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const base = (row * cols + col) * cellsPerTile;
      for (let cy = 0; cy < WATER_TILE_GRID; cy++) {
        for (let cx = 0; cx < WATER_TILE_GRID; cx++) {
          const i = cy * WATER_TILE_GRID + cx;
          if (field.waterMask[i]! <= WATER_CELL_MIN) {
            continue;
          }
          const si = i * 4;
          const gx = tile.tx * WATER_TILE_GRID + cx;
          const gy = tile.ty * WATER_TILE_GRID + cy;
          const vx = state[si + 1]!;
          const vy = state[si + 2]!;
          const hL = this.gridValue(next, gx - 1, gy, 0);
          const hR = this.gridValue(next, gx + 1, gy, 0);
          const hD = this.gridValue(next, gx, gy - 1, 0);
          const hU = this.gridValue(next, gx, gy + 1, 0);
          const damp = field.damping[i]!;
          const shoal = Math.min(1.5, field.shoal[i]!);
          const gradX = (hR - hL) * inv2Cell;
          const gradY = (hU - hD) * inv2Cell;
          let nvx = (vx - WAVE_G * gradX * shoal * dt) * damp;
          let nvy = (vy - WAVE_G * gradY * shoal * dt) * damp;
          nvx += field.pushX[i]! * PUSH_ACCEL * dt;
          nvy += field.pushY[i]! * PUSH_ACCEL * dt;
          const contact = field.contact[i]!;
          if (contact > 0.001) {
            const nx = field.normalX[i]!;
            const ny = field.normalY[i]!;
            const vn = nvx * nx + nvy * ny;
            if (vn < 0.0) {
              const strength = Math.min(1.0, 0.45 + 0.8 * contact);
              const refl = 2.0 * vn * strength;
              nvx -= refl * nx;
              nvy -= refl * ny;
            }
          }
          nvx = Math.max(-MAX_WAVE_VELOCITY,
            Math.min(MAX_WAVE_VELOCITY, nvx));
          nvy = Math.max(-MAX_WAVE_VELOCITY,
            Math.min(MAX_WAVE_VELOCITY, nvy));
          const ni = base + si;
          next[ni + 1] = nvx;
          next[ni + 2] = nvy;
          next[ni + 3] = Math.min(4.0,
            Math.abs(nvx) + Math.abs(nvy) + Math.abs(next[ni]!) * 0.5);
        }
      }
    }
    for (const tile of this.tiles.values()) {
      const col = tile.tx - this.gridOriginX;
      const row = tile.ty - this.gridOriginY;
      if (col < 0 || row < 0 || col >= cols || row >= rows) {
        continue;
      }
      const base = (row * cols + col) * cellsPerTile;
      tile.state.set(next.subarray(base, base + cellsPerTile));
    }
    this.curGrid = cur;
    this.nextGrid = next;
  }
}
