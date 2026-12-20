/** id → Texture cache: SVG artwork rasterizes once and is reused across
 *  instances/buildings. Also carries the shared rasterizer seam. */
import type { GpuDevice } from "../core/gpu-device";
import { Texture } from "./texture";
import type {
  SVGTextureOptions, TextureRasterizer,
} from "./texture-options";

export class TextureCache {
  private readonly entries = new Map<string, Promise<Texture>>();
  private readonly resolved = new Map<string, Texture>();

  constructor(private readonly gpu: GpuDevice,
              private readonly rasterizer?: TextureRasterizer) {}

  /** Rasterize + upload an SVG once per id; subsequent calls reuse the
   *  same GPU texture. Failed creations are evicted so a later call can
   *  retry. */
  fromSVG(id: string, svg: string, width: number, height: number,
          opts: Partial<SVGTextureOptions> = {}): Promise<Texture> {
    const existing = this.entries.get(id);
    if (existing !== undefined) {
      return existing;
    }
    const rasterizer = opts.rasterizer ?? this.rasterizer;
    if (rasterizer === undefined) {
      return Promise.reject(new Error(
        `TextureCache.fromSVG(${id}) has no rasterizer`));
    }
    const created = Texture.fromSVG(this.gpu, svg, width, height, {
      ...opts, rasterizer,
    });
    return this.track(id, created);
  }

  /** Create-once general entry (e.g. a canvas atlas uploaded by the app). */
  get(id: string, make: () => Promise<Texture> | Texture): Promise<Texture> {
    const existing = this.entries.get(id);
    if (existing !== undefined) {
      return existing;
    }
    return this.track(id, Promise.resolve(make()));
  }

  peek(id: string): Texture | null {
    return this.resolved.get(id) ?? null;
  }

  async resolve(id: string): Promise<Texture | null> {
    const entry = this.entries.get(id);
    if (entry === undefined) return null;
    try {
      return await entry;
    } catch {
      return null;
    }
  }

  async dispose(): Promise<void> {
    const all = [...this.entries.values()];
    this.entries.clear();
    this.resolved.clear();
    for (const entry of all) {
      await TextureCache.disposeEntry(entry);
    }
  }

  private track(id: string, created: Promise<Texture>): Promise<Texture> {
    this.entries.set(id, created);
    void created.then((tex) => {
      this.resolved.set(id, tex);
    }).catch(() => {
      this.entries.delete(id);
    });
    return created;
  }

  private static async disposeEntry(entry: Promise<Texture>): Promise<void> {
    try {
      (await entry).dispose();
    } catch {
      // failed rasterization has nothing to dispose
    }
  }
}
