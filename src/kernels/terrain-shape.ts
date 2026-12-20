/** The terrain field's fixed shape constants (plan §3: near + far). */

export const NEAR_N = 160;        // near grid slots per side
export const NEAR_CELL = 12.0;    // one checker cell at level 0, m
export const FAR_N = 160;         // far grid slots per side
export const FAR_CELL = 160.0;   // far cells, m
/** The near field's half-extent, m — the far field's interior skip. */
export const NEAR_HALF = (NEAR_N * NEAR_CELL) / 2.0;   // 960 m
/** The far field's half-extent — where the ground fully melts to fog. */
export const FAR_HALF = (FAR_N * FAR_CELL) / 2.0;      // 10240 m
