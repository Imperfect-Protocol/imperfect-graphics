/** Public data shapes for the light-map baker. */
import type { LightMapTexture } from "./light-map-texture";

/** A regular UV-grid mesh covering the light map's parameterization.
 *  `vertices` holds (cols+1)×(rows+1) records of 6 floats:
 *  position xyz + normal xyz. UV of vertex (i,j) is (i/cols, j/rows). */
export interface LightMapMesh {
  cols: number;
  rows: number;
  vertices: Float32Array;
  originX: number;
  originY: number;
  sizeX: number;
  sizeY: number;
  /** Total surface area of the mesh (used for source texel area A_s). */
  area: number;
}

/** An oriented box occluder. `axes` are the local x/y/z unit axes in
 *  world space; omit for an axis-aligned box. */
export interface LightMapObb {
  center: readonly [number, number, number];
  half: readonly [number, number, number];
  axes?: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ];
  /** Optional owner footprint [minX, minY, maxX, maxY] (kept for OBB
   *  metadata; all parts occlude receivers, including the owner). */
  footprint?: readonly [number, number, number, number];
}

export interface LightMapBakeInput {
  mesh: LightMapMesh;
  occluders?: readonly LightMapObb[];
  /** Unit vector pointing TOWARD the sun. */
  sunDir: readonly [number, number, number];
  /** Optional jittered sun directions for soft shadows (up to 5). Missing
   *  entries fall back to sunDir. */
  sunDirs?: readonly (readonly [number, number, number])[];
  /** Map width/height in texels (square); default 480 direct. */
  resolution?: number;
  /** Surface offset along the normal, default 0.03. */
  bias?: number;
  /** Maximum occlusion distance in world units, default 40. */
  maxDistance?: number;
}

export interface RadiosityBakeInput extends LightMapBakeInput {
  /** The direct map to gather directly-lit energy from. */
  direct: LightMapTexture;
  /** Jacobi passes; default 3. */
  passes?: number;
  /** Receiver reflectance ρ_r (< 1), default 0.35. */
  reflectance?: number;
  /** Analytic source albedo for OBB hits, default 0.7. */
  sourceAlbedo?: number;
  /** Overall transfer scale, default 1.0. */
  scale?: number;
}

/** Light maps keep a 3-level mip chain (full, half, quarter). */
export const LIGHT_MAP_MIP_LEVELS = 3;
