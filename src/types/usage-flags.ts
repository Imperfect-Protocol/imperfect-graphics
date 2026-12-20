/**
 * The WebGPU usage flag constants used by the pipeline. These are the
 * spec's fixed values (the browser globals hold exactly these numbers).
 */

/** Buffer usage flags. */
export const BUF = {
  COPY_SRC: 0x04,
  COPY_DST: 0x08,
  INDEX: 0x10,
  VERTEX: 0x20,
  UNIFORM: 0x40,
  STORAGE: 0x80,
  INDIRECT: 0x100,
} as const;

/** Texture usage flags. */
export const TEXU = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
} as const;

/** Shader stage visibility flags. */
export const STAGE = {
  VERTEX: 0x1,
  FRAGMENT: 0x2,
  COMPUTE: 0x4,
} as const;

/** Buffer map modes (for mapAsync). */
export const MAP = { READ: 0x1, WRITE: 0x2 } as const;
