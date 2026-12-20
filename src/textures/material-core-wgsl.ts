/** WGSL material bindings and shared sampling helpers. */
export function coreWgsl(materialCount: number,
                         specularMask: readonly string[]): string {
  return /* wgsl */ `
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
`;
}
