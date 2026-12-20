/** An axis-aligned box in world metres. */
export interface Aabb {
  readonly lo: readonly [number, number, number];
  readonly hi: readonly [number, number, number];
}
