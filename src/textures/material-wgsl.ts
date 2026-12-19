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
 *
 * MaterialParams (96 bytes, 16-byte rows):
 *   plot  : x,y = world tile origin of UV (0,0); z,w = world extent
 *   light : x = light gain, y = ambient floor, z = radiosity power
 *   maps  : x,y = direct map width/height; z,w = radiosity width/height
 *   range : x = visibility radius tiles, y = haze start tiles, z,w spare
 *   extra : spare
 *   spare : spare
 */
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

const DEFAULT_CONFIG: MaterialShaderConfig = {
  lightmap: true,
  radiosity: true,
  textures: true,
  kernelSize: 5,
  featureMap: true,
  materialCount: 10,
};

/** Unrolled convolution over bilinear taps — only non-zero taps emitted. */
function kernelCode(size: 1 | 3 | 5): string {
  if (size === 1) {
    return /* wgsl */ `
fn materialSampleMap(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, lod : f32) -> f32 {
  return materialSampleBilinear(tex, uv, dims, lod);
}
`;
  }
  const taps: Array<[number, number, number]> = size === 3
    ? [
        [-1, -1, 1], [0, -1, 2], [1, -1, 1],
        [-1, 0, 2], [0, 0, 4], [1, 0, 2],
        [-1, 1, 1], [0, 1, 2], [1, 1, 1],
      ]
    : [
        [0, -2, 2],
        [-1, -1, 1], [0, -1, 1], [1, -1, 1],
        [-2, 0, 2], [-1, 0, 1], [0, 0, 4], [1, 0, 1], [2, 0, 2],
        [-1, 1, 1], [0, 1, 1], [1, 1, 1],
        [0, 2, 2],
      ];
  const sum = taps.reduce((n, [, , w]) => n + w, 0);
  const lines = taps.map(([dx, dy, w]) =>
    `  sum = sum + ${w.toFixed(1)} * materialSampleBilinear(tex, uv + vec2f(${dx.toFixed(1)}, ${dy.toFixed(1)}) * stepUV, dims, lod);`,
  ).join("\n");
  return /* wgsl */ `
fn materialSampleMap(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, lod : f32) -> f32 {
  let stepUV = vec2f(1.0) / max(dims, vec2f(1.0));
  var sum = 0.0;
${lines}
  return sum / ${sum.toFixed(1)};
}
`;
}

export function wgslMaterial(config: MaterialShaderConfig = DEFAULT_CONFIG): string {
  const materialCount = Math.max(1, config.materialCount ?? 10);
  const featureOn = config.featureMap !== false;
  const specularMask = Array.from({ length: materialCount }, (_, i) =>
    Math.max(0, Math.min(1, config.specularMask?.[i] ?? 1)).toFixed(3),
  );
  const parts: string[] = [];
  parts.push(/* wgsl */ `
struct MaterialParams {
  plot  : vec4f,
  light : vec4f,
  maps  : vec4f,
  range : vec4f,
  extra : vec4f,
  spare : vec4f,
};
@group(1) @binding(0) var albedoArray : texture_2d_array<f32>;
@group(1) @binding(1) var normalArray : texture_2d_array<f32>;
@group(1) @binding(2) var roughnessArray : texture_2d_array<f32>;
@group(1) @binding(3) var materialSamp : sampler;
@group(1) @binding(4) var directMap : texture_2d<f32>;
@group(1) @binding(5) var radioMap : texture_2d<f32>;
@group(1) @binding(6) var<uniform> material : MaterialParams;
@group(1) @binding(7) var shadowMap : texture_2d<f32>;
@group(1) @binding(8) var<uniform> shadowVP : mat4x4f;
@group(1) @binding(9) var featureScreen : texture_2d<f32>;
@group(1) @binding(10) var featureArray : texture_2d_array<f32>;
@group(1) @binding(11) var featureSamp : sampler;

fn materialPlotUV(worldXY : vec2f) -> vec2f {
  return (worldXY - material.plot.xy) / max(material.plot.zw, vec2f(1e-4));
}

fn materialInPlot(worldXY : vec2f) -> bool {
  let uv = materialPlotUV(worldXY);
  return uv.x >= 0.0 && uv.y >= 0.0 && uv.x <= 1.0 && uv.y <= 1.0;
}

// 3-level mip LOD: 0 near the camera focus, 2 at the visibility edge.
fn materialTextureLod(worldXY : vec2f) -> f32 {
  let d = distance(worldXY, frame.camPos.yz);
  return clamp((d / max(material.range.x, 1.0)) * 2.0, 0.0, 2.0);
}

fn materialShadowTap(px : vec2i, dims : vec2i, dx : i32, dy : i32, z : f32) -> f32 {
  let c = clamp(px + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
  let d = textureLoad(shadowMap, c, 0).r;
  return select(0.0, 1.0, z - 0.0012 <= d);
}

// Single main-direction self-shadow sample with a 3×3 smoothing kernel
// [1 2 1; 2 4 2; 1 2 1] / 16 and surface bias.
fn materialSelfShadow(worldPos : vec3f, n : vec3f) -> f32 {
  let sun = normalize(frame.sunDir.xyz);
  let clip = shadowVP * vec4f(worldPos + n * 0.08 + sun * 0.04, 1.0);
  let ndc = clip.xyz / max(clip.w, 1e-5);
  if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0
      || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0;
  }
  let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let dims = vec2i(textureDimensions(shadowMap));
  let px = vec2i(floor(uv * vec2f(dims)));
  let z = ndc.z;
  let lit = materialShadowTap(px, dims, -1, -1, z)
    + 2.0 * materialShadowTap(px, dims, 0, -1, z)
    + materialShadowTap(px, dims, 1, -1, z)
    + 2.0 * materialShadowTap(px, dims, -1, 0, z)
    + 4.0 * materialShadowTap(px, dims, 0, 0, z)
    + 2.0 * materialShadowTap(px, dims, 1, 0, z)
    + materialShadowTap(px, dims, -1, 1, z)
    + 2.0 * materialShadowTap(px, dims, 0, 1, z)
    + materialShadowTap(px, dims, 1, 1, z);
  return lit / 16.0;
}

fn materialSpecularMask(layer : i32) -> f32 {
  var masks = array<f32, ${materialCount}>(${specularMask.join(", ")});
  return masks[clamp(layer, 0, ${materialCount - 1})];
}
`);

  if (config.lightmap) {
    parts.push(/* wgsl */ `
// r32float is unfilterable in core WebGPU: manual bilinear via textureLoad.
fn materialSampleLevel(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, level : i32) -> f32 {
  let shift : i32 = 1 << u32(level);
  let ldims = max(vec2i(i32(dims.x) / shift, i32(dims.y) / shift), vec2i(1));
  let p = uv * vec2f(ldims) - vec2f(0.5);
  let i = floor(p);
  let f = p - i;
  let maxI = ldims - vec2i(1);
  let i0 = clamp(vec2i(i), vec2i(0), maxI);
  let i1 = clamp(vec2i(i) + vec2i(1), vec2i(0), maxI);
  let a = textureLoad(tex, i0, level).r;
  let b = textureLoad(tex, vec2i(i1.x, i0.y), level).r;
  let c = textureLoad(tex, vec2i(i0.x, i1.y), level).r;
  let d = textureLoad(tex, i1, level).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Trilinear sample across the light map's 3 mip levels.
fn materialSampleBilinear(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, lod : f32) -> f32 {
  let l = clamp(lod, 0.0, 2.0);
  let l0 = i32(floor(l));
  let l1 = min(l0 + 1, 2);
  let a = materialSampleLevel(tex, uv, dims, l0);
  let b = materialSampleLevel(tex, uv, dims, l1);
  return mix(a, b, l - f32(l0));
}
${kernelCode(config.kernelSize)}
fn materialDirectAt(worldXY : vec2f) -> f32 {
  let lod = materialTextureLod(worldXY);
  return materialSampleMap(directMap, materialPlotUV(worldXY), material.maps.xy, lod);
}
`);
  }
  if (config.lightmap && config.radiosity) {
    parts.push(/* wgsl */ `
fn materialRadioAt(worldXY : vec2f) -> f32 {
  let lod = materialTextureLod(worldXY);
  return materialSampleMap(radioMap, materialPlotUV(worldXY), material.maps.zw, lod);
}
`);
  }
  if (config.lightmap) {
    const radioTerm = config.radiosity
      ? `lbRaw * material.light.x * material.light.z + `
      : "";
    const lbLine = config.radiosity
      ? `  let lbRaw = materialRadioAt(worldXY);\n`
      : "";
    parts.push(/* wgsl */ `
fn materialCombineLight(ldNorm : f32, lbRaw : f32) -> f32 {
  return clamp(ldNorm + ${radioTerm}material.light.y, 0.0, 1.0);
}

fn materialGroundLight(worldXY : vec2f) -> f32 {
  let ldNorm = materialDirectAt(worldXY) * material.light.x;
${lbLine}  return materialCombineLight(ldNorm, ${config.radiosity ? "lbRaw" : "0.0"});
}
`);
  }

  if (config.textures) {
    parts.push(/* wgsl */ `
struct PbrSurface {
  albedo : vec3f,
  normal : vec3f,
  roughness : f32,
  layer : i32,
};

fn materialSamplePbr(uv : vec2f, screenUV : vec2f, layer : i32, worldXY : vec2f) -> PbrSurface {
  let base = clamp(layer, 0, ${materialCount - 1});
  ${featureOn ? `let dimsF = vec2f(frame.up.w, frame.fwd.w);
  let dims = vec2i(i32(dimsF.x), i32(dimsF.y));
  let px = clamp(vec2i(floor(screenUV * dimsF)), vec2i(0), dims - vec2i(1));
  let f = i32(round(textureLoad(featureScreen, px, 0).r * 255.0));
  let idx = clamp(f, 0, ${materialCount - 1});` : `let idx = base;`}
  let lod = materialTextureLod(worldXY);
  let albedo = textureSampleLevel(albedoArray, materialSamp, uv, idx, lod).rgb;
  let normal = textureSampleLevel(normalArray, materialSamp, uv, idx, lod).rgb;
  let rough = textureSampleLevel(roughnessArray, materialSamp, uv, idx, lod).r;
  return PbrSurface(albedo, normal, rough, idx);
}

// Cotangent frame from world position + UV derivatives, then apply the
// tangent-space normal map.
fn materialTangentNormal(worldPos : vec3f, uv : vec2f,
                         n : vec3f, mapN : vec3f) -> vec3f {
  let dp1 = dpdx(worldPos);
  let dp2 = dpdy(worldPos);
  let duv1 = dpdx(uv);
  let duv2 = dpdy(uv);
  let dp2perp = cross(dp2, n);
  let dp1perp = cross(n, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let t = normalize(T * invmax + vec3f(1e-6, 0.0, 0.0));
  let b = normalize(B * invmax + vec3f(0.0, 1e-6, 0.0));
  let ts = normalize(mapN * 2.0 - vec3f(1.0));
  return normalize(t * ts.x + b * ts.y + n * ts.z);
}
`);
  }

  parts.push(/* wgsl */ `
// Specular sun reflection into the orthographic camera — strongest on
// roofs/slopes, gated by direct sun visibility. Roughness controls the
// highlight width/strength; roof reflections are broken up by a fine
// noise grain and carry a thin sunlit dust sheen.
fn materialRoofGrain(worldXY : vec2f, uv : vec2f) -> f32 {
  let g1 = textureSampleLevel(noiseTex, noiseSamp, worldXY * 0.31 + uv * 3.7, 0.0).g;
  let g2 = textureSampleLevel(noiseTex, noiseSamp, worldXY * 1.73 - uv * 5.3, 0.0).b;
  return clamp(0.55 * g1 + 0.45 * g2, 0.0, 1.0);
}

fn materialSpecularGlare(n : vec3f, visibility : f32,
                         worldXY : vec2f, uv : vec2f, roughness : f32) -> vec3f {
  let sun = normalize(frame.sunDir.xyz);
  let viewDir = -normalize(frame.fwd.xyz);
  let ndl = dot(n, sun);
  if (ndl <= 0.0 || visibility <= 0.0) {
    return vec3f(0.0);
  }
  let refl = reflect(-sun, n);
  let roof = smoothstep(0.35, 0.65, n.z);
  if (roof <= 0.0) {
    return vec3f(0.0);
  }
  let grain = materialRoofGrain(worldXY, uv);
  let r = clamp(roughness, 0.0, 1.0);
  let shininess = mix(56.0, 6.0, r);
  let strength = mix(1.4, 0.55, r);
  let spec = pow(max(dot(refl, viewDir), 0.0), shininess)
    * 2.0 * roof * visibility * strength * (0.25 + 1.4 * grain);
  let tint = frame.sunTint.xyz / 255.0;
  let glow = vec3f(1.0, 0.42, 0.12);
  return mix(glow, tint, 0.25) * spec;
}

fn materialSpecular(n : vec3f, visibility : f32,
                    worldXY : vec2f, uv : vec2f, roughness : f32) -> vec3f {
  let sun = normalize(frame.sunDir.xyz);
  let ndl = dot(n, sun);
  let roof = smoothstep(0.35, 0.65, n.z);
  if (ndl <= 0.0 || visibility <= 0.0 || roof <= 0.0) {
    return vec3f(0.0);
  }
  let grain = materialRoofGrain(worldXY, uv);
  let dust = roof * (0.06 + 0.16 * grain) * visibility * max(ndl, 0.0);
  let tint = frame.sunTint.xyz / 255.0;
  let spec = materialSpecularGlare(n, visibility, worldXY, uv, roughness);
  return spec + mix(vec3f(1.0, 0.55, 0.25), tint, 0.35) * dust;
}
`);
  return parts.join("");
}

export const WGSL_MATERIAL = wgslMaterial(DEFAULT_CONFIG);
