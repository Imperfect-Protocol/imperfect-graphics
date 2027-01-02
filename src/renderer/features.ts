/**
 * RenderFeatures — the toolbar's toggles (plan §5), one type read by
 * the checkboxes and passed to whichever renderer is active (a uniform
 * on GPU, branch points on CPU). Height, water, roads and objects are
 * always on — they are the world, not a shading property.
 */
export interface RenderFeatures {
  /** The normal·sun hill shading (off by default). */
  relief: boolean;
  /** The sun disc + the glare veil (off by default). */
  glare: boolean;
  /** The ground→sky fog blend — ON: it is the horizon dissolve. */
  haze: boolean;
  /** Hill shadows via the corner-ray field (off; plan phase 3). */
  sunShadows: boolean;
  /** T43 three-orientation near-field terrain supersampling (on by default). */
  hexTerrain: boolean;
  /** Secondary-heightmap sample-offset erosion (heightmap sampling). */
  erosion: boolean;
  /** Near-field L-system flora detail (trees, grass, boulders). */
  lsystems: boolean;
}

export const DEFAULT_FEATURES: RenderFeatures = {
  relief: false,
  glare: true,
  haze: true,
  sunShadows: false,
  hexTerrain: true,
  erosion: true,
  lsystems: true,
};
