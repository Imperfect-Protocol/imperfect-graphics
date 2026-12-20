/** One frame's pinhole data — structurally identical to the cockpit's
 *  Camera, so the cockpit's own object passes straight through. */
export interface ViewCamera {
  px: number; py: number; pz: number;
  fx: number; fy: number; fz: number;   // forward, unit
  ux: number; uy: number; uz: number;   // up, unit
  rx: number; ry: number; rz: number;   // right, unit
  f: number;                             // focal length, px
  cx: number; cy: number;                // viewport centre, px
  W: number; H: number;                  // viewport size, px
}
