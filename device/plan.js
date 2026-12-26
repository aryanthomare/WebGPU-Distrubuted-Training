// Buffer planning for the runtime (performance sub-project): values that are never needed at the same time share a
// GPU buffer. Pure logic, no GPU: the plan is made once when a graph loads and every step replays it.

/**
 * @param parts [{ refs: string[], out: string }] in execution order (one per kernel)
 * @param bytesOf (value name) => buffer size in bytes
 * @param pinned Set of value names that keep a buffer of their own (graph inputs and outputs, empty values)
 * @param viewOf Map<view value, its source>: free views (lower.js) have no part and read their source's buffer, so
 *   reading a view keeps the source's buffer alive
 * @returns { slotOf: Map<value name, slot index>, slotBytes: number[] } (pinned values and views have no slot)
 */
export function planBuffers(parts, bytesOf, pinned, viewOf = new Map()) {
  const root = (name) => { while (viewOf.has(name)) name = viewOf.get(name); return name; };
  const lastUse = new Map();
  parts.forEach((p, k) => { for (const r of p.refs) lastUse.set(root(r), k); });
  const slotOf = new Map(), slotBytes = [], free = new Map(); // free: bytes -> slots with nothing live in them
  const release = (name) => {
    if (!slotOf.has(name)) return; // pinned
    const slot = slotOf.get(name), bytes = slotBytes[slot];
    if (!free.has(bytes)) free.set(bytes, []);
    free.get(bytes).push(slot);
  };
  parts.forEach((p, k) => {
    if (!pinned.has(p.out) && !slotOf.has(p.out)) { // (several parts may write one scratch value)
      const bytes = bytesOf(p.out);
      // the output is placed before this part's inputs are released, so it never shares a buffer with them
      slotOf.set(p.out, free.get(bytes)?.pop() ?? slotBytes.push(bytes) - 1);
    }
    for (const r of new Set(p.refs.map(root))) if (lastUse.get(r) === k) release(r);
    if (!lastUse.has(p.out)) release(p.out); // nothing reads it
  });
  return { slotOf, slotBytes };
}

/** Refuse a graph with a value too big for one GPU buffer, before any buffer is created. */
export function checkSizes(metas, limits) {
  const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  for (const [name, meta] of metas) {
    const bytes = 4 * meta.shape.reduce((a, b) => a * b, 1);
    if (bytes > limit) throw new Error(`value ${name} is ${bytes} bytes, more than this GPU's limit (${limit})`);
  }
}
