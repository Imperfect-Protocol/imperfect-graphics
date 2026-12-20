/** WGSL roof specular glare and dust sheen chunk. */
export function specularWgsl(): string {
  return /* wgsl */ `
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
`;
}
