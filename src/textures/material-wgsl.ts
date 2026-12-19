/**
 * The shared material / light-map WGSL bindings and sampling laws.
 *
 * Group 1 is the material bind group used by textured clumps and light
 * map consumers:
 *   0 albedo texture array (PBR albedo, one layer per material)
 *   1 normal texture array (tangent-space normals)
 *   2 roughness texture array (r = roughness)
 *   3 material sampler
 *   4 direct light map (r32float, unfilterable — manual 5×5 convolution)
 *   5 radiosity map (r32float, unfilterable — manual 5×5 convolution)
 *   6 MaterialParams uniform
 *
 * `MaterialParams` (96 bytes, 16-byte rows):
 *   plot    : x, y = world tile origin of UV (0,0); z, w = world extent
 *   flags   : x = direct lightmap on, y = radiosity on, z = textures on,
 *             w = light gain (normalises N·L so flat ground reads 1.0)
 *   maps    : x, y = direct map width/height; z, w = radiosity width/height
 *   ambient : x = ambient floor, y = debug index, z/w spare
 *   atlas   : spare (kept for uniform layout stability)
 *   extra   : x = color grid, y = visibility radius tiles,
 *             z = haze start tiles, w = smooth grid
 */
export const WGSL_MATERIAL = /* wgsl */ `
struct MaterialParams {
  plot    : vec4f,
  flags   : vec4f,
  maps    : vec4f,
  ambient : vec4f,
  atlas   : vec4f,
  extra   : vec4f,
};
@group(1) @binding(0) var albedoArray : texture_2d_array<f32>;
@group(1) @binding(1) var normalArray : texture_2d_array<f32>;
@group(1) @binding(2) var roughnessArray : texture_2d_array<f32>;
@group(1) @binding(3) var materialSamp : sampler;
@group(1) @binding(4) var directMap : texture_2d<f32>;
@group(1) @binding(5) var radioMap : texture_2d<f32>;
@group(1) @binding(6) var<uniform> material : MaterialParams;

fn materialPlotUV(worldXY : vec2f) -> vec2f {
  return (worldXY - material.plot.xy) / max(material.plot.zw, vec2f(1e-4));
}

fn materialInPlot(worldXY : vec2f) -> bool {
  let uv = materialPlotUV(worldXY);
  return uv.x >= 0.0 && uv.y >= 0.0 && uv.x <= 1.0 && uv.y <= 1.0;
}

// r32float is unfilterable in core WebGPU: manual bilinear via textureLoad.
fn materialSampleBilinear(tex : texture_2d<f32>, uv : vec2f, dims : vec2f) -> f32 {
  let p = uv * dims - vec2f(0.5);
  let i = floor(p);
  let f = p - i;
  let maxI = vec2i(dims) - vec2i(1);
  let i0 = clamp(vec2i(i), vec2i(0), maxI);
  let i1 = clamp(vec2i(i) + vec2i(1), vec2i(0), maxI);
  let a = textureLoad(tex, i0, 0).r;
  let b = textureLoad(tex, vec2i(i1.x, i0.y), 0).r;
  let c = textureLoad(tex, vec2i(i0.x, i1.y), 0).r;
  let d = textureLoad(tex, i1, 0).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// 5×5 convolution kernel (sum = 20):
//   0 0 1 0 0
//   0 1 2 1 0
//   1 2 4 2 1
//   0 1 2 1 0
//   0 0 1 0 0
fn materialKernelWeight(x : i32, y : i32) -> f32 {
  let ax = abs(x);
  let ay = abs(y);
  if (ay == 2) {
    return select(0.0, 1.0, ax == 0);
  }
  if (ay == 1) {
    if (ax > 1) { return 0.0; }
    return select(1.0, 2.0, ax == 0);
  }
  if (ax > 2) { return 0.0; }
  if (ax == 0) { return 4.0; }
  if (ax == 1) { return 2.0; }
  return 1.0;
}

// 5×5 convolution over bilinear taps — softens shadow/radiosity texel
// transitions when applied in the fragment shader without needing a
// filterable texture format.
fn materialSampleMap(tex : texture_2d<f32>, uv : vec2f, dims : vec2f) -> f32 {
  let stepUV = vec2f(1.0) / max(dims, vec2f(1.0));
  var sum = 0.0;
  for (var y = -2; y <= 2; y = y + 1) {
    for (var x = -2; x <= 2; x = x + 1) {
      let w = materialKernelWeight(x, y);
      if (w > 0.0) {
        let offset = vec2f(f32(x), f32(y)) * stepUV;
        sum = sum + w * materialSampleBilinear(tex, uv + offset, dims);
      }
    }
  }
  return sum / 20.0;
}

fn materialDirectAt(worldXY : vec2f) -> f32 {
  if (material.flags.x < 0.5) {
    return 0.0;
  }
  return materialSampleMap(directMap, materialPlotUV(worldXY), material.maps.xy);
}

fn materialRadioAt(worldXY : vec2f) -> f32 {
  if (material.flags.y < 0.5) {
    return 0.0;
  }
  return materialSampleMap(radioMap, materialPlotUV(worldXY), material.maps.zw);
}

// Light mix: keep direct light at full strength and give radiosity extra
// power (normalised to the same light units via the gain, then boosted).
// When radiosity is disabled, direct still carries the scene alone.
const RADIOSITY_POWER : f32 = 1.0;

fn materialCombineLight(ldNorm : f32, lbRaw : f32) -> f32 {
  let radioOn = material.flags.y > 0.5;
  let ld = select(0.0, ldNorm, material.flags.x > 0.5);
  let lb = select(0.0, lbRaw * material.flags.w * RADIOSITY_POWER, radioOn);
  return clamp(ld + lb + material.ambient.x, 0.0, 1.0);
}

// Combined ground light factor: full direct + boosted radiosity + ambient.
fn materialGroundLight(worldXY : vec2f) -> f32 {
  let ld = materialDirectAt(worldXY) * material.flags.w;
  let lb = materialRadioAt(worldXY);
  return materialCombineLight(ld, lb);
}

// PBR surface sample from the three 48×48 SVG-generated arrays.
struct PbrSurface {
  albedo : vec3f,
  normal : vec3f,
  roughness : f32,
};

fn materialSamplePbr(uv : vec2f, layer : i32) -> PbrSurface {
  if (material.flags.z < 0.5) {
    return PbrSurface(vec3f(1.0), vec3f(0.5, 0.5, 1.0), 0.65);
  }
  let idx = clamp(layer, 0, 9);
  let albedo = textureSampleLevel(albedoArray, materialSamp, uv, idx, 0.0).rgb;
  let normal = textureSampleLevel(normalArray, materialSamp, uv, idx, 0.0).rgb;
  let rough = textureSampleLevel(roughnessArray, materialSamp, uv, idx, 0.0).r;
  return PbrSurface(albedo, normal, rough);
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

// Specular sun reflection into the orthographic camera — strongest on
// roofs/slopes, gated by direct sun visibility. Roughness controls the
// highlight width/strength; roof reflections are broken up by a fine
// noise grain and carry a thin sunlit dust sheen.
fn materialRoofGrain(worldXY : vec2f, uv : vec2f) -> f32 {
  // explicit LOD: safe in the non-uniform roof/visibility branches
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
  let shininess = mix(56.0, 4.0, r);
  let strength = mix(1.4, 0.25, r);
  let spec = pow(max(dot(refl, viewDir), 0.0), shininess)
    * 2.0 * roof * visibility * strength * (0.25 + 1.4 * grain);
  let tint = frame.sunTint.xyz / 255.0;
  return mix(vec3f(1.0), tint, 0.35) * spec;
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
  return spec + mix(vec3f(1.0), tint, 0.35) * dust;
}
`;
