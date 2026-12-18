/**
 * The shared material / light-map WGSL bindings and sampling laws.
 * Light/radiosity maps are sampled with a normalized 5×5 convolution
 * over manual bilinear taps (r32float is unfilterable).
 *
 * Group 1 is the material bind group used by textured clumps and light
 * map consumers:
 *   0 atlas texture (filterable float)
 *   1 atlas sampler
 *   2 direct light map (r32float, unfilterable — manual bilinear load)
 *   3 radiosity map (r32float, unfilterable — manual bilinear load)
 *   4 MaterialParams uniform
 *
 * `MaterialParams` (96 bytes, 16-byte rows):
 *   plot    : x, y = world tile origin of UV (0,0); z, w = world extent
 *   flags   : x = direct lightmap on, y = radiosity on, z = textures on,
 *             w = light gain (normalises N·L so flat ground reads 1.0)
 *   maps    : x, y = direct map width/height; z, w = radiosity width/height
 *   ambient : x = ambient floor, y = debug index, z/w spare
 *   atlas   : x, y = atlas columns/rows, z/w spare
 *   extra   : spare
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
@group(1) @binding(0) var materialTex : texture_2d<f32>;
@group(1) @binding(1) var materialSamp : sampler;
@group(1) @binding(2) var directMap : texture_2d<f32>;
@group(1) @binding(3) var radioMap : texture_2d<f32>;
@group(1) @binding(4) var<uniform> material : MaterialParams;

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
const RADIOSITY_POWER : f32 = 2.0;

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

// Specular sun reflection into the orthographic camera — strongest on
// roofs/slopes, gated by direct sun visibility. Roof reflections are
// broken up by a fine noise grain and carry a thin sunlit dust sheen.
fn materialRoofGrain(worldXY : vec2f, uv : vec2f) -> f32 {
  // explicit LOD: safe in the non-uniform roof/visibility branches
  let g1 = textureSampleLevel(noiseTex, noiseSamp, worldXY * 0.31 + uv * 3.7, 0.0).g;
  let g2 = textureSampleLevel(noiseTex, noiseSamp, worldXY * 1.73 - uv * 5.3, 0.0).b;
  return clamp(0.55 * g1 + 0.45 * g2, 0.0, 1.0);
}

fn materialSpecular(n : vec3f, visibility : f32,
                    worldXY : vec2f, uv : vec2f) -> vec3f {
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
  let spec = pow(max(dot(refl, viewDir), 0.0), 6.0)
    * 2.0 * roof * visibility * (0.25 + 1.4 * grain);
  let dust = roof * (0.06 + 0.16 * grain) * visibility * max(ndl, 0.0);
  let tint = frame.sunTint.xyz / 255.0;
  return mix(vec3f(1.0), tint, 0.35) * (spec + dust);
}

// Atlas sample: uv is the face's 0..1 UV, atlasIndex picks the cell.
fn materialSampleAtlas(uv : vec2f, atlasIndex : i32) -> vec3f {
  if (material.flags.z < 0.5) {
    return vec3f(1.0);
  }
  let cols = max(i32(material.atlas.x), 1);
  let rows = max(i32(material.atlas.y), 1);
  let idx = clamp(atlasIndex, 0, cols * rows - 1);
  let cell = vec2f(f32(idx % cols), f32(idx / cols));
  let inset = 0.004;
  let local = clamp(uv, vec2f(0.0), vec2f(1.0)) * (1.0 - 2.0 * inset) + vec2f(inset);
  let atlasUV = (cell + local) / vec2f(f32(cols), f32(rows));
  return textureSample(materialTex, materialSamp, atlasUV).rgb;
}
`;
