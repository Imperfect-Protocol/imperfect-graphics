/** WGSL PBR texture sampling and tangent-normal chunk. */
export function texturesWgsl(materialCount: number,
                             featureOn: boolean): string {
  return /* wgsl */ `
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
`;
}
