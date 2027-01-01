// The runtime's pure load step (no GPU): check a graph, lower it, generate every kernel and plan the buffers. The M5
// runtime (runtime.js) builds on it, and so does the iPhone app (M12), which runs this file in JavaScriptCore and
// takes its result as JSON: everything returned is plain arrays and objects.
import { KERNEL_NAMES, MATMUL_SETTINGS, matmulCodes } from './autotune.js';
import { generateNode } from './gpu.js';
import { KERNELS } from './kernels/index.js';
import { lower } from './lower.js';
import { planBuffers } from './plan.js';

const BYTES = 4; // every GPU storage type here (f32, i32, u32) is 4 bytes
const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);

/** Throws for a graph no runtime here can load: format, version, ops without a kernel (all listed), the matmul setting. */
export function checkGraph(ir, { matmul = 'auto' } = {}) {
  if (ir.format !== 'wgdt-ir') throw new Error(`graph format ${JSON.stringify(ir.format)} is not "wgdt-ir"`);
  if (![2, 3, 4].includes(ir.version)) { // 4: dropout (int32 hyper and state inputs, spec/ir.md)
    throw new Error(`graph version ${ir.version} is not supported (this runtime reads versions 2, 3 and 4)`);
  }
  const missing = ir.ops.filter((op) => !(op in KERNELS));
  if (missing.length) throw new Error(`unsupported ops: ${missing.join(', ')}`);
  if (!MATMUL_SETTINGS.includes(matmul)) throw new Error(`matmul must be ${MATMUL_SETTINGS.map((m) => `"${m}"`).join(', ')}, not ${JSON.stringify(matmul)}`);
}

/**
 * @param options lower.js's ({ fuse, views, splitK }) and `matmul`: the kernel the matmul nodes (and convolutions that
 *   run as matmuls) are generated with, 'tiled', 'reg8' or 'reg8x4' ('auto' generates them as 'tiled'; the runtime times each)
 * @returns {{ nodes, metas: Object<name, { dtype, shape }>, parts: Array<{ node, op, code, refs, out, numel, workgroups,
 *   scratch?, matmul? }>, pinned: string[], viewOf: Array<[view, source]>, plan: { slotBytes: number[],
 *   slotOf: Array<[name, slot]> }, matmulNodes: string[] }} parts in execution order; `pinned` values (inputs, graph
 *   outputs, empty values) keep a buffer of their own, every other value of a part takes its planned slot, and a free
 *   view (lower.js) uses its source's buffer
 */
export function prepareGraph(ir, options = {}) {
  checkGraph(ir, options);
  const matmul = KERNEL_NAMES.includes(options.matmul) ? options.matmul : 'tiled';
  const nodes = lower(ir, options);
  const metas = new Map();
  for (const i of ir.inputs) metas.set(i.name, { dtype: i.dtype, shape: i.shape });
  for (const n of ir.nodes) {
    if (n.outs) for (const o of n.outs) { if (o) metas.set(o.name, { dtype: o.dtype, shape: o.shape }); }
    else metas.set(n.name, n.out);
  }
  for (const n of nodes) if (!n.outs && !metas.has(n.name)) metas.set(n.name, n.out); // made by lower.js (split-K)
  const metaOf = (r) => metas.get(r);
  const viewOf = new Map(nodes.filter((n) => n.view).map((n) => [n.name, n.args[0].ref]));
  const matmulNodes = nodes.filter((n) => !n.view && matmulCodes(n, metaOf)).map((n) => n.name);
  const isMatmul = new Set(matmulNodes);
  const parts = nodes.filter((n) => !n.view).flatMap((node) => {
    const run = isMatmul.has(node.name) ? { ...node, matmul } : node;
    return generateNode(run, metaOf).map(({ code, refs, out, numel, workgroups, scratch }) => ({ node: node.name, op: node.op, code,
      refs, out, numel, workgroups, ...(scratch && { scratch }), ...(isMatmul.has(node.name) && { matmul }) }));
  });
  for (const p of parts) if (p.scratch) metas.set(p.out, p.scratch);
  const pinned = new Set([...ir.inputs.map((i) => i.name), ...ir.outputs.map((o) => o.ref),
    ...parts.filter((p) => p.numel === 0).map((p) => p.out)]);
  const bytesOf = (name) => Math.max(BYTES, numelOf(metaOf(name).shape) * BYTES);
  const plan = planBuffers(parts.filter((p) => p.numel > 0), bytesOf, pinned, viewOf);
  return { nodes, metas: Object.fromEntries(metas), parts, pinned: [...pinned], viewOf: [...viewOf],
    plan: { slotBytes: plan.slotBytes, slotOf: [...plan.slotOf] }, matmulNodes };
}
