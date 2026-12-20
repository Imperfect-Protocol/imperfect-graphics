/** One sky mood: where the sun stands, what the sky wears. */
export interface SkyMood {
  /** Unit vector TOWARD the sun (the relief law's light too). */
  readonly sunDir: readonly [number, number, number];
  /** The overhead sky colour, 0..255. */
  readonly zenith: readonly [number, number, number];
  /** The horizon fog colour, 0..255 (the haze target on the ground). */
  readonly fog: readonly [number, number, number];
  /** The sun's disc/glow tint, 0..255. */
  readonly disc: readonly [number, number, number];
  /** The disc's angular radius, rad (noon 0.035 ≈ 2°; sunsets swell). */
  readonly discSize: number;
  /** The sun's brightness (0 = no disc — dusk, night). */
  readonly brightness: number;
  /** The ambient light scale on terrain and trees (night is dark). */
  readonly ambient: number;
  /** The cloud tint, 0..255 (sunrise wears pink). */
  readonly cloud: readonly [number, number, number];
  /** THE HOUR'S GRADE — the ground's and the instruments' colour
   *  filter, 0..255 (normalised to mean 1 where it's applied, so it
   *  TINTS without darkening; noon is pure white — no grade at all). */
  readonly grade: readonly [number, number, number];
}
