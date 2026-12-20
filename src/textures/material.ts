/**
 * Material — the surface description a renderer's shader reads: a base
 * colour, an optional albedo texture, and optional direct/radiosity
 * light-map textures. The library owns the description; the app owns
 * rasterization and the bind group that points at the GPU views.
 */
import type { Texture } from "./texture";

export interface MaterialOptions {
  baseColor?: readonly [number, number, number];
  texture?: Texture | null;
  lightMap?: Texture | null;
  radiosityMap?: Texture | null;
  uvScale?: readonly [number, number];
  /** Atlas cell index when the texture is an atlas. */
  atlasIndex?: number;
}

export class Material {
  readonly baseColor: readonly [number, number, number];
  readonly texture: Texture | null;
  readonly lightMap: Texture | null;
  readonly radiosityMap: Texture | null;
  readonly uvScale: readonly [number, number];
  readonly atlasIndex: number;

  constructor(options: MaterialOptions = {}) {
    this.baseColor = options.baseColor ?? [1, 1, 1];
    this.texture = options.texture ?? null;
    this.lightMap = options.lightMap ?? null;
    this.radiosityMap = options.radiosityMap ?? null;
    this.uvScale = options.uvScale ?? [1, 1];
    this.atlasIndex = options.atlasIndex ?? 0;
  }

  withTexture(texture: Texture | null): Material {
    return this.copyWith({ texture });
  }

  withLightMaps(lightMap: Texture | null,
                radiosityMap: Texture | null): Material {
    return this.copyWith({ lightMap, radiosityMap });
  }

  private copyWith(overrides: Partial<MaterialOptions>): Material {
    return new Material({
      baseColor: this.baseColor,
      texture: this.texture,
      lightMap: this.lightMap,
      radiosityMap: this.radiosityMap,
      uvScale: this.uvScale,
      atlasIndex: this.atlasIndex,
      ...overrides,
    });
  }
}
