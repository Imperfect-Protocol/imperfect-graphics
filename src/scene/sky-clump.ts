/**
 * SkyClump — the scene's sky (plan §3 pass B): a fullscreen triangle
 * under everything, painting the gradient (fog at the horizon, zenith
 * overhead — the exact CPU constants) plus the sun's disc and glow at
 * its fixed world direction. No depth write: the terrain and trees
 * simply draw over it.
 */
import type { GpuDevice } from "../core/gpu-device";
import type { WgpuBindGroup, WgpuBindGroupLayout,
              WgpuRenderPassEncoder, WgpuRenderPipeline } from "../types";
import { RenderClump } from "./scene";
import { WGSL_COMMON } from "../core/wgsl";
import { FAR_HALF } from "../kernels/terrain-quads";

const SKY_WGSL = /* wgsl */ `
@vertex
fn skyVs(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4f {
  // the fullscreen triangle: three corners covering the viewport
  var corners = array<vec2f, 3>(vec2f(-1.0, -1.0),
                                vec2f( 3.0, -1.0),
                                vec2f(-1.0,  3.0));
  return vec4f(corners[vi], 1.0, 1.0);
}

@fragment
fn skyFs(@builtin(position) frag : vec4f) -> @location(0) vec4f {
  // reconstruct the pixel's view ray from the framebuffer position —
  // the same pinhole the CPU path walks per pixel
  let dir = paneRay(frag.xy);
  // the gradient: fog at the horizon, deepening with elevation —
  // the mood's own colours from the uniform (0..255, normalised)
  let t = clamp(dir.z / SKY_GRAD_SIN, 0.0, 1.0);
  var col = mix(frame.fog.xyz, frame.zenith.xyz, t) / 255.0;
  // Below the horizon the backdrop is blended mud/forest/grass earth,
  // so any thin terrain LOD crack shows ground colour instead of sky.
  if (dir.z < 0.0) {
    let below = smoothstep(0.0, 0.06, -dir.z);
    var earth = SKY_GROUND_COLOUR * frame.sunTint.w;
    earth *= gradeFilter(frame.grade.w);
    // Same haze law as the terrain: grazing rays see distant ground and
    // dissolve into the horizon fog, so the earth backdrop sits below
    // the haze band instead of above it.
    let groundDist = max(frame.camPos.z, 0.0) / max(-dir.z, 0.001);
    let haze = clamp((rangeDist(groundDist) - ${FAR_HALF.toFixed(1)} * 0.55)
                     / (${FAR_HALF.toFixed(1)} * 0.40), 0.0, 1.0);
    earth = mix(earth, frame.fog.xyz / 255.0, haze);
    col = mix(col, earth, below);
  }
  // THE CRASH FLOOR: 15° under the horizon the background is black —
  // a CRASHED camera (low, frame.extras.z) looks into darkness, never
  // into sky. A flying camera keeps the haze band here instead: the
  // world's far edge dissolves into the horizon's fog, never a black
  // band (the terrain's reach ends far past where the eye can tell).
  if (dir.z < -SKY_FLOOR_SIN && frame.extras.z > 0.5) {
    col = vec3f(0.0);
  }
  // THE SUN IN POLAR COORDINATES: use the actual world-space ray from
  // the eye (dir) and the angular distance theta to the sun. This is
  // shared across the three-monitor curved projection — every pane
  // traces its own eye ray through the same sky, so the disc and glow
  // meet seamlessly at the pane seams instead of using one screen
  // direction per monitor.
  let sun = normalize(frame.sunDir.xyz);
  let theta = acos(clamp(dot(dir, sun), -1.0, 1.0));
  if (frame.fog.w > 0.001) {
    let disc = frame.zenith.w;
    let tint = frame.sunTint.xyz / 255.0;
    let core = mix(tint, vec3f(1.0), 0.45) * frame.glare.y;
    let s = clamp((disc - 0.035) / 0.055, 0.0, 1.0);
    // local polar angle around the sun axis for the atmospheric wobble
    let upRef = vec3f(0.0, 0.0, 1.0);
    var tangent = cross(upRef, sun);
    if (length(tangent) < 1e-4) {
      tangent = vec3f(1.0, 0.0, 0.0);
    }
    tangent = normalize(tangent);
    let bitangent = normalize(cross(sun, tangent));
    let rel = dir - sun * dot(dir, sun);
    let phi = atan2(dot(rel, bitangent), dot(rel, tangent));
    let wob = s * (0.08 * sin(4.0 * phi + 1.7)
                   + 0.05 * sin(9.0 * phi + 0.6));
    let radius = disc * (1.0 + wob);
    let solid = 1.0 - smoothstep(radius * 0.30, radius, theta);
    let glowScale = max(frame.pane.w, 0.0);
    let glowCenter = normalize(frame.flareCenter.xyz);
    let glowTheta = acos(clamp(dot(dir, glowCenter), -1.0, 1.0));
    let glowR = disc * SUN_GLOW * (1.0 + 0.8 * s) * 0.65
      * max(glowScale, 0.001);
    let glow = clamp(1.0 - glowTheta / glowR, 0.0, 1.0)
      * select(0.0, 1.0, glowScale > 0.0);
    col = mix(col, core, solid);
    col += mix(tint, vec3f(1.0), 0.20) * (0.10 + 0.35 * s)
           * frame.fog.w * glow * glow * (1.0 - solid) * frame.glare.y;
  }
  // HDR glare: lift darkness and desaturate when looking into the sun
  col = hdrGlare(col);
  // THE PILOT'S IRIS (HDR adaptation): facing the sun the eye
  // tightens and the whole world — sky, sun, glare — dims by the
  // exposure factor; away from it the world stays wide open (1.0)
  col *= frame.extras.y;
  return vec4f(col, 1.0);
}
`;

export class SkyClump extends RenderClump {
  private readonly pipeline: WgpuRenderPipeline;

  constructor(device: GpuDevice, canvasFormat: string,
              private readonly group0: WgpuBindGroup,
              group0Layout: WgpuBindGroupLayout) {
    super("sky");
    const dev = device.device;
    this.pipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({
        bindGroupLayouts: [group0Layout],
      }),
      vertex: {
        module: dev.createShaderModule({ code: WGSL_COMMON + SKY_WGSL }),
        entryPoint: "skyVs",
      },
      fragment: {
        module: dev.createShaderModule({ code: WGSL_COMMON + SKY_WGSL }),
        entryPoint: "skyFs",
        targets: [{ format: canvasFormat }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "always",
      },
    });
  }

  override enqueueKernels(): void {
    // the sky generates nothing — a pure draw
  }

  override drawPass(pass: WgpuRenderPassEncoder): void {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group0);
    pass.draw(3);
  }
}
