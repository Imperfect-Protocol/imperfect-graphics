/**
 * The library's public surface — what an app imports. Everything
 * else (WGSL, buffer plumbing, kernel internals) stays behind these
 * doors. Perspective world rendering: GpuWorldRenderer + ViewCamera.
 * Isometric world rendering: IsoCamera + Scene with your own clumps
 * (see TileClump/BoxClump in the consuming app, or use them as the
 * pattern), sharing SkyClump's sky and sun unchanged.
 */
export { GpuDevice } from "./core/gpu-device";
export { FrameRecord, GpuBuffer, KernelQueue } from "./core/kernel-queue";
export { BakeQueue } from "./core/bake-queue";
export type { BakeJob } from "./core/bake-queue";
export { WGSL_COMMON, hash01v } from "./core/wgsl";
export type { RenderFeatures } from "./renderer/features";
export { DEFAULT_FEATURES } from "./renderer/features";
export type { AircraftSpotLight, WorldRenderer } from "./renderer/world-renderer";
export { GpuWorldRenderer } from "./renderer/gpu-world-renderer";
export type { WorldTextures } from "./renderer/gpu-world-renderer";
export { CRASH_FLOOR_EYE_M } from "./renderer/world-renderer";
export type { ViewCamera } from "./scene/camera";
export { Camera } from "./scene/camera";
export { IsoCamera } from "./scene/iso-camera";
export { Scene, RenderClump } from "./scene/scene";
export { SkyClump } from "./scene/sky-clump";
export { Light } from "./scene/light";
export { Geometry } from "./scene/geometry";
export { Vertices } from "./scene/vertices";
export type { VertexChannel } from "./scene/vertices";
export { QuadGeometry } from "./geometries/quad";
export { BoxGeometry } from "./geometries/box";
export { ConeGeometry } from "./geometries/cone";
export { BallGeometry } from "./geometries/ball";
export { GableGeometry } from "./geometries/gable";
export { StructureClump, STRUCTURE_MAX } from "./kernels/structures";
export type { StructureInstance } from "./kernels/structures";
export {
  BOULDER_CHILD_RADIUS_M, BOULDER_DETAIL_RADIUS_M, BRANCH_MAX,
  GRASS_MAX, GRASS_MAX_LEAVES, GRASS_RADIUS_M, LEAF_BALL_LEVEL_GROWTH,
  LEAF_MAX, ROCK_DETAIL_MAX, TREE_BRANCH_RADIUS_M,
  TREE_LOD_FALLOFF_M, TREE_LSYSTEM_RADIUS_M, TREE_MAX_DEPTH,
  TREE_SEED_VALUES,
  boulderLodLevel, buildTreeTemplateCache, buildTreeTemplates,
  createFloraDetailCache, floraSeed, generateTreeLeaves, grassLodLeaves,
  packFloraDetail, treeLodDepth, treeSeedBucket,
} from "./kernels/flora-detail";
export type {
  FloraDetailBuffers, FloraDetailCache, FloraFieldData,
  TreeLevelTemplate, TreeTemplateCache,
} from "./kernels/flora-detail";
export { BUF, STAGE, TEXU } from "./types";
export type {
  WgpuBindGroup, WgpuBindGroupLayout, WgpuBuffer, WgpuCanvasContext,
  WgpuCanvasElement, WgpuCommandEncoder, WgpuComputePipeline, WgpuDevice,
  WgpuExternalImage, WgpuPipelineLayout, WgpuQueue, WgpuRenderPassEncoder,
  WgpuRenderPipeline, WgpuSampler, WgpuTexture, WgpuTextureView,
  WgpuTextureViewDescriptor,
} from "./types";
export {
  DEFAULT_TIME_OF_DAY, GROUND_GRADE, SKY_MOODS,
} from "./renderer/time-of-day";
export type { SkyMood, TimeOfDay } from "./renderer/time-of-day";
export {
  Texture, TextureArray, TextureCache, Material, createSampler, DEFAULT_SAMPLER,
  WGSL_MATERIAL, wgslMaterial,
} from "./textures/index";
export type {
  TextureRasterizer, TextureCreateOptions, TextureFromImageOptions,
  SVGTextureOptions, TextureArrayCreateOptions, TextureArrayFromImagesOptions,
  SVGArrayOptions, SamplerOptions, MaterialOptions, MaterialShaderConfig,
} from "./textures/index";
export {
  LightMapBaker, LightMapTexture,
} from "./bake/light-map-baker";
export type {
  LightMapMesh, LightMapObb, LightMapBakeInput, RadiosityBakeInput,
} from "./bake/light-map-baker";
export { frustumPlanes, sphereCulled } from "./util/intersect";
