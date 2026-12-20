/** WGSL ground paint: roads, runway and the composed ground colour. */
export const WGSL_GROUND_PAINT = /* wgsl */ `
// --- the roads and the runway (ground.ts), footprint-filtered ------
fn foldDist(v: f32, spacing: f32) -> f32 {
  let d = v - spacing * floor(v / spacing);
  return select(d, d - spacing, d > spacing * 0.5);
}

// the x/y family distances to the nearest road centreline
fn roadDistances(p: vec2f) -> vec2f {
  return vec2f(foldDist(p.x - ROAD_LINE, ROAD_SPACING),
               foldDist(p.y - ROAD_LINE, ROAD_SPACING));
}

// interval coverage in [0, 1] (ground.ts coverage)
fn intervalCoverage(a: f32, b: f32, lo: f32, hi: f32) -> f32 {
  let inside = min(b, hi) - max(a, lo);
  if (inside <= 0.0) {
    return 0.0;
  }
  return min(1.0, inside / (b - a));
}

// the runway slab's paint (ground.ts runwayShade, distance-faded)
fn runwayShade(x: f32, y: f32, distance: f32) -> vec3f {
  let along = x - RUN_NEAR;
  var paint = (2000.0 - distance) / 1000.0;
  paint = select(paint, 0.0, distance >= 2000.0);
  paint = select(paint, 1.0, distance <= 1000.0);
  let base = select(vec3f(96.0, 104.0, 114.0), vec3f(77.0, 85.0, 95.0),
                    (i32(floor(along / 110.0)) & 1) == 0);
  var colour = base;
  if (along <= 24.0) {
    // threshold stripes: 3.5 m bars with 2 m gaps, centre kept clear
    let bar = floor(y / 3.5);
    if (y - bar * 3.5 < 2.0 && bar != 0.0 && bar != -1.0) {
      colour = vec3f(232.0, 236.0, 244.0);
    }
  }
  let centre = along - 40.0;
  if (all(colour == base) && centre >= 0.0 && x <= RUN_FAR - 30.0
      && (centre % 50.0) < 30.0 && abs(y) <= 0.9) {
    colour = vec3f(232.0, 236.0, 244.0);
  }
  if (all(colour == base) && abs(abs(y) - RUN_HALF) <= 0.4) {
    colour = vec3f(232.0, 236.0, 244.0);
  }
  if (!all(colour == base) && paint < 1.0) {
    colour = mix(base, vec3f(232.0, 236.0, 244.0), paint);
  }
  return colour / 255.0;
}

// the full ground colour for one fragment: checker + roads + runway,
// all footprint-filtered — mirrors ground.ts sample() order
fn groundColour(p: vec2f, wU: f32, wV: f32, distance: f32,
                biome: i32, level: f32) -> vec3f {
  var colour = checkerColour(p.x, p.y, max(wU, wV), biome, level);
  // the roads: asphalt strips, box-filtered by coverage
  let d = roadDistances(p);
  let wUf = min(wU, 200.0);
  let wVf = min(wV, 200.0);
  let covX = intervalCoverage(p.x - wUf * 0.5, p.x + wUf * 0.5,
                              p.x - d.x - 4.0, p.x - d.x + 4.0);
  let covY = intervalCoverage(p.y - wVf * 0.5, p.y + wVf * 0.5,
                              p.y - d.y - 4.0, p.y - d.y + 4.0);
  let cov = max(covX, covY);
  if (cov > 0.0 && biome != 4) {
    let alongX = covX >= covY;
    let along = select(p.x, p.y, alongX);
    let lateral = select(abs(d.y), abs(d.x), alongX);
    let paving = along - 40.0 * floor(along / 40.0);
    var road = select(ROAD_PATCH, ROAD_COLOUR, paving < 20.0);
    let phase = along - 7.0 * floor(along / 7.0);
    if (lateral < 0.35 && phase < 3.0) {
      var paint = (800.0 - distance) / 500.0;
      paint = select(paint, 0.0, distance >= 800.0);
      paint = select(paint, 1.0, distance <= 300.0);
      road = mix(road, ROAD_DASH, paint);
    }
    colour = mix(colour, road, cov);
  }
  // the runway slab: painted over everything, soft edges by coverage
  let covR = intervalCoverage(p.x - min(wU, 300.0) * 0.5,
                              p.x + min(wU, 300.0) * 0.5, RUN_NEAR, RUN_FAR)
           * intervalCoverage(p.y - min(wV, 300.0) * 0.5,
                              p.y + min(wV, 300.0) * 0.5,
                              -RUN_HALF, RUN_HALF);
  if (covR > 0.0) {
    colour = mix(colour, runwayShade(p.x, p.y, distance), covR);
  }
  return colour;
}
`;
