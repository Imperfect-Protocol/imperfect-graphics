/** WGSL unrolled bilinear convolution kernel for light-map sampling. */

interface KernelTap {
  readonly dx: number;
  readonly dy: number;
  readonly weight: number;
}

const TAPS_3: readonly KernelTap[] = [
  { dx: -1, dy: -1, weight: 1 }, { dx: 0, dy: -1, weight: 2 }, { dx: 1, dy: -1, weight: 1 },
  { dx: -1, dy: 0, weight: 2 }, { dx: 0, dy: 0, weight: 4 }, { dx: 1, dy: 0, weight: 2 },
  { dx: -1, dy: 1, weight: 1 }, { dx: 0, dy: 1, weight: 2 }, { dx: 1, dy: 1, weight: 1 },
];

const TAPS_5: readonly KernelTap[] = [
  { dx: 0, dy: -2, weight: 2 },
  { dx: -1, dy: -1, weight: 1 }, { dx: 0, dy: -1, weight: 1 }, { dx: 1, dy: -1, weight: 1 },
  { dx: -2, dy: 0, weight: 2 }, { dx: -1, dy: 0, weight: 1 }, { dx: 0, dy: 0, weight: 4 },
  { dx: 1, dy: 0, weight: 1 }, { dx: 2, dy: 0, weight: 2 },
  { dx: -1, dy: 1, weight: 1 }, { dx: 0, dy: 1, weight: 1 }, { dx: 1, dy: 1, weight: 1 },
  { dx: 0, dy: 2, weight: 2 },
];

/** Unrolled convolution over bilinear taps — only non-zero taps emitted. */
export function kernelWgsl(size: 1 | 3 | 5): string {
  if (size === 1) {
    return /* wgsl */ `
fn materialSampleMap(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, lod : f32) -> f32 {
  return materialSampleBilinear(tex, uv, dims, lod);
}
`;
  }
  const taps = size === 3 ? TAPS_3 : TAPS_5;
  const sum = taps.reduce((total, tap) => total + tap.weight, 0);
  const lines = taps.map(tapLine).join("\n");
  return /* wgsl */ `
fn materialSampleMap(tex : texture_2d<f32>, uv : vec2f, dims : vec2f, lod : f32) -> f32 {
  let stepUV = vec2f(1.0) / max(dims, vec2f(1.0));
  var sum = 0.0;
${lines}
  return sum / ${sum.toFixed(1)};
}
`;
}

function tapLine(tap: KernelTap): string {
  const offset = `vec2f(${tap.dx.toFixed(1)}, ${tap.dy.toFixed(1)})`;
  return `  sum = sum + ${tap.weight.toFixed(1)} * materialSampleBilinear(tex, uv + ${offset} * stepUV, dims, lod);`;
}
