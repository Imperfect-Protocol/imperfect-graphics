/**
 * The per-frame uniform record — one 256-byte buffer, every kernel
 * and shader reads it as `Frame`. Field layout is byte-identical to
 * the WGSL `struct Frame` in core/wgsl.ts (std140-ish, 16-byte rows):
 * the camera and its VP, the tile grid, the sun, the features, and
 * the four time-of-day rows (zenith+disc size, fog+brightness, sun
 * tint+ambient, extras — the checker toggle and the iris exposure).
 */
export class FrameRecord {
  static readonly BYTES = 256;
  private readonly words = new Float32Array(FrameRecord.BYTES / 4);

  /** The VP matrix (column-major, WGSL mat4x4f). */
  set viewProj(m: ArrayLike<number>) {
    for (let i = 0; i < 16; i++) {
      this.words[i] = m[i];
    }
  }

  /** Camera position + the checker's eye LEVEL (the altitude law). */
  setCamPos(p: readonly [number, number, number], eyeLevel: number): void {
    this.putRow(16, p, eyeLevel);
  }

  setRight(v: readonly [number, number, number], focal: number): void {
    this.putRow(20, v, focal);
  }

  setUp(v: readonly [number, number, number], width: number): void {
    this.putRow(24, v, width);
  }

  setFwd(v: readonly [number, number, number], height: number): void {
    this.putRow(28, v, height);
  }

  /** K draw distance, then the tile grid (x count, y count, px size). */
  setParams(k: number, tilesX: number, tilesY: number,
            tilePx: number): void {
    this.putQuad(32, k, tilesX, tilesY, tilePx);
  }

  setSunDir(v: readonly [number, number, number]): void {
    this.putVec3(36, v);
  }

  /** The feature toggles (haze, relief, sunShadows, waterRefl). */
  setFeatures(f: readonly [number, number, number, number]): void {
    this.putQuad(40, f[0], f[1], f[2], f[3]);
  }

  /** The sky mood: zenith colour + the sun disc's angular size. */
  setZenith(c: readonly [number, number, number],
            discSize: number): void {
    this.putRow(44, c, discSize);
  }

  /** The sky mood: fog colour + the sun's brightness. */
  setFog(c: readonly [number, number, number],
          brightness: number): void {
    this.putRow(48, c, brightness);
  }

  /** The sky mood: the sun's tint + the ambient light scale. */
  setSunTint(c: readonly [number, number, number],
              ambient: number): void {
    this.putRow(52, c, ambient);
  }

  /** The extras row: x = the checker toggle, y = the iris exposure
   *  (the HDR adaptation — the whole world scales by it), z = the
   *  crash-floor gate (1: the camera is low — black below −15°). */
  setExtras(checker: number, exposure: number,
            crashFloor: number): void {
    this.putQuad(56, checker, exposure, crashFloor, 0);
  }

  /** The debug-map index carried in extras.w: 0 = composite (normal), and
   *  1..n name the debug maps shown by the /show console command. */
  setDebugMap(index: number): void {
    this.words[59] = index;
  }

  /** The hour's grade row: rgb = the ground's colour filter (0..255,
   *  normalised to mean 1 at its use sites), w = its strength. */
  setGrade(c: readonly [number, number, number], strength: number): void {
    this.putRow(60, c, strength);
  }

  get data(): Float32Array {
    return this.words;
  }

  private putVec3(offset: number, v: readonly [number, number, number]): void {
    this.words[offset] = v[0];
    this.words[offset + 1] = v[1];
    this.words[offset + 2] = v[2];
  }

  private putRow(offset: number, v: readonly [number, number, number],
                 w: number): void {
    this.putVec3(offset, v);
    this.words[offset + 3] = w;
  }

  private putQuad(offset: number, x: number, y: number,
                  z: number, w: number): void {
    this.words[offset] = x;
    this.words[offset + 1] = y;
    this.words[offset + 2] = z;
    this.words[offset + 3] = w;
  }
}
