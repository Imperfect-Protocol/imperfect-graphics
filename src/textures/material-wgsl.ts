/**
 * The shared material / light-map WGSL bindings and sampling laws.
 *
 * Compile-time variants: `wgslMaterial(config)` emits only the code for
 * the enabled pipeline stages (no runtime on/off flags in shaders).
 * `WGSL_MATERIAL` is the all-on 5×5 default for backwards compatibility.
 *
 * Group 1 bindings:
 *   0 albedo texture array (PBR albedo, one layer per material)
 *   1 normal texture array (tangent-space normals)
 *   2 roughness texture array (r = roughness)
 *   3 material sampler
 *   4 direct light map (r32float, unfilterable)
 *   5 radiosity map (r32float, unfilterable)
 *   6 MaterialParams uniform
 */
import { coreWgsl } from "./material-core-wgsl";
import {
  combineLightWgsl, lightmapSamplingWgsl, radioAtWgsl,
} from "./material-lightmap-wgsl";
import {
  DEFAULT_MATERIAL_SHADER_CONFIG, type MaterialShaderConfig,
} from "./material-shader-config";
import { specularWgsl } from "./material-specular-wgsl";
import { texturesWgsl } from "./material-textures-wgsl";

export type { MaterialShaderConfig } from "./material-shader-config";

interface ResolvedMaterialConfig {
  readonly materialCount: number;
  readonly featureOn: boolean;
  readonly specularMask: readonly string[];
}

export function wgslMaterial(
  config: MaterialShaderConfig = DEFAULT_MATERIAL_SHADER_CONFIG,
): string {
  const resolved = resolveConfig(config);
  const parts = [
    coreWgsl(resolved.materialCount, resolved.specularMask),
    ...(config.lightmap ? [lightmapSamplingWgsl(config.kernelSize)] : []),
    ...(config.lightmap && config.radiosity ? [radioAtWgsl()] : []),
    ...(config.lightmap ? [combineLightWgsl(config.radiosity)] : []),
    ...(config.textures
      ? [texturesWgsl(resolved.materialCount, resolved.featureOn)]
      : []),
    specularWgsl(),
  ];
  return parts.join("");
}

export const WGSL_MATERIAL = wgslMaterial(DEFAULT_MATERIAL_SHADER_CONFIG);

function resolveConfig(config: MaterialShaderConfig): ResolvedMaterialConfig {
  const materialCount = Math.max(1, config.materialCount ?? 10);
  const featureOn = config.featureMap !== false;
  const specularMask = Array.from({ length: materialCount }, (_, i) =>
    Math.max(0, Math.min(1, config.specularMask?.[i] ?? 1)).toFixed(3),
  );
  return { materialCount, featureOn, specularMask };
}
