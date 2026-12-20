/** WGSL direct-light-map and radiosity sampling chunks. */
import { kernelWgsl } from "./material-kernel-wgsl";

export function lightmapSamplingWgsl(kernelSize: 1 | 3 | 5): string {
  return /* wgsl */ `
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
${kernelWgsl(kernelSize)}
fn materialDirectAt(worldXY : vec2f) -> f32 {
  let lod = materialTextureLod(worldXY);
  return materialSampleMap(directMap, materialPlotUV(worldXY), material.maps.xy, lod);
}
`;
}

export function radioAtWgsl(): string {
  return /* wgsl */ `
fn materialRadioAt(worldXY : vec2f) -> f32 {
  let lod = materialTextureLod(worldXY);
  return materialSampleMap(radioMap, materialPlotUV(worldXY), material.maps.zw, lod);
}
`;
}

export function combineLightWgsl(radiosity: boolean): string {
  const radioTerm = radiosity
    ? `lbRaw * material.light.x * material.light.z + `
    : "";
  const lbLine = radiosity
    ? `  let lbRaw = materialRadioAt(worldXY);\n`
    : "";
  return /* wgsl */ `
fn materialCombineLight(ldNorm : f32, lbRaw : f32) -> f32 {
  return clamp(ldNorm + ${radioTerm}material.light.y, 0.0, 1.0);
}

fn materialGroundLight(worldXY : vec2f) -> f32 {
  let ldNorm = materialDirectAt(worldXY) * material.light.x;
${lbLine}  return materialCombineLight(ldNorm, ${radiosity ? "lbRaw" : "0.0"});
}
`;
}
