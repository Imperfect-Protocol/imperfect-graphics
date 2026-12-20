/** The variation texture (256², tileable): broad mottle in r, fine
 *  grain in g, per-texel dither in b — the noise layer the terrain
 *  and canopy shaders sample (plan §3's GPU biome variation). */
import { hash01v } from "../core/hash01";

export class VariationTexture {
  static readonly SIZE = 256;

  static data(): Uint8Array {
    const n = VariationTexture.SIZE;
    const data = new Uint8Array(n * n * 4);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        VariationTexture.writeTexel(data, n, x, y);
      }
    }
    return data;
  }

  private static writeTexel(data: Uint8Array, n: number,
                            x: number, y: number): void {
    const u = (x + 0.5) / n;
    const v = (y + 0.5) / n;
    const i = (y * n + x) * 4;
    data[i] = Math.round(255 * VariationTexture.vnoise(u, v, 8, 101));
    data[i + 1] = Math.round(255 * VariationTexture.vnoise(u, v, 16, 102));
    data[i + 2] = Math.round(255 * hash01v(x, y, 103));
    data[i + 3] = 255;
  }

  /** Periodic value noise — land.ts's vnoise scheme (integer frequency
   *  wraps, so the texture tiles with its repeat address mode). */
  private static vnoise(u: number, v: number, freq: number,
                        salt: number): number {
    const gx = u * freq;
    const gy = v * freq;
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const smooth = (t: number): number =>
      t * t * t * (t * (t * 6 - 15) + 10);
    const fx = smooth(gx - x0);
    const fy = smooth(gy - y0);
    const wrap = (i: number): number => i - Math.floor(i / freq) * freq;
    const n00 = hash01v(wrap(x0), wrap(y0), salt);
    const n10 = hash01v(wrap(x0 + 1), wrap(y0), salt);
    const n01 = hash01v(wrap(x0), wrap(y0 + 1), salt);
    const n11 = hash01v(wrap(x0 + 1), wrap(y0 + 1), salt);
    const a = n00 + (n10 - n00) * fx;
    const b = n01 + (n11 - n01) * fx;
    return a + (b - a) * fy;
  }
}
