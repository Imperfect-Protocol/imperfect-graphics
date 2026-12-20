/** WGSL terrain height and surface normal sampling. */
export const WGSL_HEIGHT = /* wgsl */ `
// --- the terrain's height, hermite-interpolated (land.ts) -----------
// Reads the height texture exactly as the CPU heightAt reads HEIGHT:
// texel-space - 0.5, floor, smoothstep weights, 2x2 bilinear, wrapped
// by the mask (512 is a power of two).
fn heightAt(p: vec2f) -> f32 {
  let g = p / TEXEL - vec2f(0.5);
  let i = floor(g);
  let s = g - i;
  let fx = s.x * s.x * (3.0 - 2.0 * s.x);
  let fy = s.y * s.y * (3.0 - 2.0 * s.y);
  let x0 = i32(i.x) & (TEX - 1);
  let y0 = i32(i.y) & (TEX - 1);
  let x1 = (x0 + 1) & (TEX - 1);
  let y1 = (y0 + 1) & (TEX - 1);
  let h00 = textureLoad(heightTex, vec2<i32>(x0, y0), 0).r;
  let h10 = textureLoad(heightTex, vec2<i32>(x1, y0), 0).r;
  let h01 = textureLoad(heightTex, vec2<i32>(x0, y1), 0).r;
  let h11 = textureLoad(heightTex, vec2<i32>(x1, y1), 0).r;
  let a = h00 + (h10 - h00) * fx;
  let b = h01 + (h11 - h01) * fx;
  return a + (b - a) * fy;
}

// the surface normal, central differences at one texel (land.ts)
fn normalAt(p: vec2f) -> vec3f {
  let hx = heightAt(p + vec2f(TEXEL, 0.0)) - heightAt(p - vec2f(TEXEL, 0.0));
  let hy = heightAt(p + vec2f(0.0, TEXEL)) - heightAt(p - vec2f(0.0, TEXEL));
  let n = vec3f(-hx / (2.0 * TEXEL), -hy / (2.0 * TEXEL), 1.0);
  return normalize(n);
}
`;
