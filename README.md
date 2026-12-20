# imperfect-graphics

Reusable WebGPU 3D rendering library — a verbatim copy of the
SkyNERD Genesis pipeline (`skynerd_genesis/src/pipeline/*`) packaged
for reuse, extended with an **isometric camera** alongside the
original perspective one.

## What's inside

- `core/` — `GpuDevice` (one device, never throws, `device.lost`
  surfaced), `KernelQueue` (compute kernels batched into one pass per
  phase), `GpuBuffer`, `FrameRecord` (the one 256-byte uniform every
  shader reads), the shared WGSL law.
- `scene/` — the scene graph: `Scene` owns camera, lights and clumps
  in draw order; `RenderClump` (kernels + draw hooks); `Camera`
  (perspective pinhole) and **`IsoCamera`** (orthographic true
  isometric, Z-up, orbitable yaw); `SkyClump` (gradient sky, sun disc,
  glare, pilot's iris).
- `kernels/` — the proven instancing engines: `TerrainClump` (the
  infinite quad stream regenerated per frame), `FloraClump`,
  `TileIndexMap` (GPU visibility flags).
- `geometries/` — `QuadGeometry`, **`BoxGeometry`** (unit cube with
  normals), `ConeGeometry`.
- `renderer/` — `GpuWorldRenderer` (the perspective conductor),
  render features, time-of-day moods.

## Use (perspective — unchanged from SkyNERD)

```ts
import { GpuWorldRenderer } from "imperfect-graphics";
const renderer = await GpuWorldRenderer.create(canvas, worldTextures);
renderer.renderFrame(cam, eyeHeight);
```

## Use (isometric — the new mode)

```ts
import {
  GpuDevice, FrameRecord, GpuBuffer, KernelQueue, Scene,
  IsoCamera, SkyClump, BUF, SKY_MOODS,
} from "imperfect-graphics";

// one device, one scene, your clumps in draw order
const gpu = await GpuDevice.create();
const scene = new Scene();
scene.addClump(new SkyClump(gpu, format, group0, group0Layout));
scene.addClump(new TileClump(/* your flat world */));
const iso = new IsoCamera();
record.viewProj = iso.adopt(halfExtent, aspect, yaw);
// then: scene.generate(queue, encoder) → one render pass → scene.draw(pass)
```

Both cameras store the same column-major `viewProj` the shaders read —
a scene built once renders through either projection.

## Deviations from the SkyNERD original

- Import specifiers are extensionless (the copy ships as source
  consumed by bundlers; SkyNERD itself keeps `.js` specifiers for its
  Node16 build).
- `IsoCamera` and `BoxGeometry` are additions; every other file is a
  byte-faithful copy apart from those import specifiers.

---

© 2026 Sadhbh Code, Imperfect Protocol, and contributors.
