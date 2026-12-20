/** Compile-time configuration for the material WGSL variant. */
export interface MaterialShaderConfig {
  lightmap: boolean;
  radiosity: boolean;
  textures: boolean;
  kernelSize: 1 | 3 | 5;
  featureMap?: boolean;
  materialCount?: number;
  /** Per-material specular strength 0..1 (0 = matte, no glare). */
  specularMask?: readonly number[];
}

export const DEFAULT_MATERIAL_SHADER_CONFIG: MaterialShaderConfig = {
  lightmap: true,
  radiosity: true,
  textures: true,
  kernelSize: 5,
  featureMap: true,
  materialCount: 10,
};
