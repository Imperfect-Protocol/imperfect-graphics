/** Uploads the mesh, OBB and uniform resources shared by both bakes. */
import type { GpuDevice } from "../core/gpu-device";
import { GpuBuffer } from "../core/gpu-buffer";
import { BUF } from "../types";
import type {
  LightMapBakeInput, LightMapMesh, LightMapObb,
} from "./light-map-types";

export class BakeResources {
  private constructor(
    readonly uniform: GpuBuffer,
    readonly mesh: GpuBuffer,
    readonly obbs: GpuBuffer,
    readonly obbCount: number,
    readonly meshCols: number,
    readonly meshRows: number,
  ) {}

  static prepare(gpu: GpuDevice, input: LightMapBakeInput, mapW: number,
                 mapH: number, reflectance: number, sourceAlbedo: number,
                 scale: number): BakeResources {
    const meshBuf = GpuBuffer.seeded(gpu, BakeResources.packMesh(input.mesh),
                                     BUF.STORAGE);
    const occ = input.occluders ?? [];
    const obbBuf = GpuBuffer.seeded(gpu,
      BakeResources.packOccluders(occ), BUF.STORAGE);
    const uniforms = BakeResources.packUniforms(
      input, mapW, mapH, reflectance, sourceAlbedo, scale);
    const uniformBuf = GpuBuffer.seeded(gpu, uniforms, BUF.UNIFORM);
    return new BakeResources(uniformBuf, meshBuf, obbBuf, occ.length,
      input.mesh.cols, input.mesh.rows);
  }

  private static packMesh(mesh: LightMapMesh): Float32Array {
    const vertCount = (mesh.cols + 1) * (mesh.rows + 1);
    const packed = new Float32Array(vertCount * 8);
    for (let i = 0; i < vertCount; i++) {
      BakeResources.packMeshVertex(packed, mesh.vertices, i);
    }
    return packed;
  }

  private static packMeshVertex(packed: Float32Array,
                                vertices: Float32Array, i: number): void {
    const o = i * 6;
    const d = i * 8;
    packed[d] = vertices[o];
    packed[d + 1] = vertices[o + 1];
    packed[d + 2] = vertices[o + 2];
    packed[d + 3] = 0;
    packed[d + 4] = vertices[o + 3];
    packed[d + 5] = vertices[o + 4];
    packed[d + 6] = vertices[o + 5];
    packed[d + 7] = 0;
  }

  private static packOccluders(occ: readonly LightMapObb[]): Uint8Array {
    // A runtime-sized array binding needs room for at least one element
    // even when the list is empty (16B header + 80B Obb = 96B minimum).
    const obbSlots = Math.max(1, occ.length);
    const obbBytes = new ArrayBuffer(16 + obbSlots * 80);
    const header = new Uint32Array(obbBytes, 0, 4);
    header[0] = occ.length;
    const obbFloats = new Float32Array(obbBytes, 16, obbSlots * 20);
    occ.forEach((obb, i) => {
      BakeResources.packObb(obbFloats, i * 20, obb);
    });
    return new Uint8Array(obbBytes);
  }

  private static packObb(obbFloats: Float32Array, o: number,
                         obb: LightMapObb): void {
    const axes: readonly [
      readonly [number, number, number],
      readonly [number, number, number],
      readonly [number, number, number],
    ] = obb.axes ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const footprint = obb.footprint ?? BakeResources.footprintOf(obb, axes);
    BakeResources.writeObbHeader(obbFloats, o, obb, footprint);
    BakeResources.writeObbAxes(obbFloats, o, axes, footprint);
  }

  private static writeObbHeader(obbFloats: Float32Array, o: number,
                                obb: LightMapObb,
                                footprint: readonly number[]): void {
    obbFloats[o] = obb.center[0];
    obbFloats[o + 1] = obb.center[1];
    obbFloats[o + 2] = obb.center[2];
    obbFloats[o + 3] = footprint[0];
    obbFloats[o + 4] = obb.half[0];
    obbFloats[o + 5] = obb.half[1];
    obbFloats[o + 6] = obb.half[2];
    obbFloats[o + 7] = footprint[1];
  }

  private static writeObbAxes(
    obbFloats: Float32Array, o: number,
    axes: readonly [
      readonly [number, number, number],
      readonly [number, number, number],
      readonly [number, number, number],
    ],
    footprint: readonly number[],
  ): void {
    for (let a = 0; a < 3; a++) {
      BakeResources.packAxis(obbFloats, o + 8 + a * 4, axes[a], a, footprint);
    }
  }

  private static footprintOf(obb: LightMapObb, axes: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ]): readonly [number, number, number, number] {
    const ex = Math.abs(axes[0][0]) * obb.half[0]
      + Math.abs(axes[1][0]) * obb.half[1]
      + Math.abs(axes[2][0]) * obb.half[2];
    const ey = Math.abs(axes[0][1]) * obb.half[0]
      + Math.abs(axes[1][1]) * obb.half[1]
      + Math.abs(axes[2][1]) * obb.half[2];
    return [
      obb.center[0] - ex, obb.center[1] - ey,
      obb.center[0] + ex, obb.center[1] + ey,
    ];
  }

  private static packAxis(obbFloats: Float32Array, base: number,
                          axis: readonly [number, number, number], a: number,
                          footprint: readonly number[]): void {
    obbFloats[base] = axis[0];
    obbFloats[base + 1] = axis[1];
    obbFloats[base + 2] = axis[2];
    obbFloats[base + 3] = a === 0 ? footprint[2]
      : a === 1 ? footprint[3] : 0;
  }

  private static packUniforms(
    input: LightMapBakeInput, mapW: number, mapH: number,
    reflectance: number, sourceAlbedo: number, scale: number,
  ): Float32Array {
    const uniforms = new Float32Array(40);
    BakeResources.writeSun(uniforms, input.sunDir, input.bias ?? 0.03);
    BakeResources.writeGrid(uniforms, input.mesh, mapW, mapH);
    BakeResources.writeExtent(uniforms, input.mesh,
      reflectance, sourceAlbedo, scale, input.maxDistance ?? 40);
    BakeResources.packSunDirs(uniforms, input, input.sunDir);
    return uniforms;
  }

  private static writeSun(uniforms: Float32Array,
                          sun: readonly [number, number, number],
                          bias: number): void {
    const dir = BakeResources.unit(sun);
    uniforms[0] = dir[0];
    uniforms[1] = dir[1];
    uniforms[2] = dir[2];
    uniforms[3] = bias;
  }

  private static writeGrid(uniforms: Float32Array, mesh: LightMapMesh,
                           mapW: number, mapH: number): void {
    uniforms[4] = mapW;
    uniforms[5] = mapH;
    uniforms[6] = mesh.cols;
    uniforms[7] = mesh.rows;
    uniforms[8] = mesh.originX;
    uniforms[9] = mesh.originY;
    uniforms[10] = mesh.sizeX;
    uniforms[11] = mesh.sizeY;
  }

  private static writeExtent(uniforms: Float32Array, mesh: LightMapMesh,
                             reflectance: number, sourceAlbedo: number,
                             scale: number, maxDistance: number): void {
    uniforms[12] = mesh.area;
    uniforms[13] = reflectance;
    uniforms[14] = sourceAlbedo;
    uniforms[15] = scale;
    uniforms[16] = maxDistance;
  }

  private static packSunDirs(uniforms: Float32Array,
                             input: LightMapBakeInput,
                             sun: readonly [number, number, number]): void {
    const sunDirs = input.sunDirs && input.sunDirs.length > 0
      ? input.sunDirs
      : [sun];
    for (let i = 1; i < 5; i++) {
      const d = sunDirs[Math.min(i, sunDirs.length - 1)];
      const dir = BakeResources.unit(d);
      const o = 20 + i * 4;
      uniforms[o] = dir[0];
      uniforms[o + 1] = dir[1];
      uniforms[o + 2] = dir[2];
    }
  }

  private static unit(v: readonly [number, number, number]):
      [number, number, number] {
    const len = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / len, v[1] / len, v[2] / len];
  }
}
