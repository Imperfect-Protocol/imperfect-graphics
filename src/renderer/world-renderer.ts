/**
 * WorldRenderer — the executor seam (plan §2): the cockpit hands one
 * frame's camera + eye height to whichever renderer is active. The GPU
 * implementation lives in gpu-world-renderer.ts; the CPU implementation
 * is the cockpit's own proven per-pixel path (the headless harness and
 * every WebGPU-less machine keep it forever — the pixel-exact
 * reference). The pick happens per frame: `gpu if ready else cpu`.
 */
import type { ViewCamera } from "../scene/camera";
import type { RenderFeatures } from "./features";
import type { TimeOfDay } from "./time-of-day";
import type { StructureInstance } from "../kernels/structures";
import type { FloraDetailBuffers } from "../kernels/flora-detail";

/** THE CRASH FLOOR'S GATE (metres above the terrain): the sky goes
 *  black below −15° only when the camera is this low — the crashed
 *  view. A flying camera keeps the horizon's haze there: the world
 *  dissolves into fog at its far edge, never into a black band (the
 *  far field's box ends long before the eye's reach at altitude). */
export const CRASH_FLOOR_EYE_M = 25.0;

/** One aircraft dynamic spot light (landing/taxi headlight) in world space. */
export interface AircraftSpotLight {
  readonly position: readonly [number, number, number];
  readonly direction: readonly [number, number, number];
  readonly intensity: number;
  readonly range: number;
  readonly cosInner: number;
  readonly cosOuter: number;
}

export interface WorldRenderer {
  /** False after device loss — the caller falls back to the CPU path. */
  readonly ready: boolean;

  /** The toolbar's current toggles (the glare gate lives here). */
  readonly featuresOf: RenderFeatures;

  /** Render one frame of the world through the given camera. The eye
   *  height drives the shadow field's altitude level. */
  renderFrame(cam: ViewCamera, eyeHeight: number): void;

  /** Dynamic aircraft spot lights that illuminate terrain texels in the
   *  fragment shader (landing/taxi headlights). */
  setAircraftLights(lights: readonly AircraftSpotLight[]): void;

  /** Solid built-world instances drawn depth-tested in the world pass
   *  (tower, houses, floodlight poles). */
  setStructures(instances: readonly StructureInstance[]): void;

  /** Worker-generated near-field L-system detail buffers. */
  setFloraDetail(buffers: FloraDetailBuffers | null): void;

  /** The render-range slider: scales high-detail terrain, texture-detail
   *  and haze distances. */
  setRenderRange(scale: number): void;

  /** The time-of-day dropdown: which sky mood the world wears. */
  setTimeOfDay(tod: TimeOfDay): void;

  /** THE PILOT'S IRIS (HDR adaptation): the exposure the whole world
   *  scales by this frame — 1.0 wide open, tightened facing the sun.
   *  The renderer carries it in the frame uniform (extras.y). */
  setExposure(level: number): void;

  /** The HDR glare amount (0..1) used for the veil/desaturation grade. */
  setGlare(level: number): void;

  /** HDR brightness multiplier applied before the tone-map shoulder. */
  setBrightness(level: number): void;

  /** The lens flare family: 0 none, 1 panavision, 2 michaelbay.
   *  Rendered in world-angular (polar) coordinates around the sun so
   *  the three curved panes share one seamless flare. */
  setFlare(mode: number): void;

  /** The shared flare alignment (the centre pane's sun alignment):
   *  one optical windshield means every pane renders the same flare
   *  strength across the curved seams. */
  setFlareAlign(align: number): void;

  /** The 5-ray sun-visibility scale: 0 = no flare/glow, 1 = current,
   *  2.5 = full five-ray visibility. Scales geometry only. */
  setFlareScale(scale: number): void;

  /** The EMA-smoothed flare anchor direction in world space. */
  setFlareCenter(direction: readonly [number, number, number]): void;
}
