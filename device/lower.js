// Graph lowering (performance sub-project): rewrite a graph's node list when it loads, before kernels are generated.
// Pure logic, no GPU. The graph on the wire (spec/ir.md) doesn't change; this is how the runtime chooses to run it.
//  - a transpose (a permute that swaps the last two dims) of a transpose is its source; so is a clone or an alias,
//    and an expand to the same shape;
//  - a matmul (mm, addmm, bmm) whose operand is a transpose reads the source in place ({ ref, t: true }, see
//    kernels/matrix.js);
//  - a view, squeeze or unsqueeze is free ({ ...node, view: true }): graph values are packed, so its value is its
//    source's bytes under a new shape. The runtime runs no kernel for it and gives it the source's buffer;
//  - nodes whose values nothing reads any more are dropped;
//  - an mm or bmm with few output tiles and a long K (a weight gradient) runs as S partial matmuls over K chunks
//    ({ ...node, name: `${name}_splitk`, split: S }, see kernels/matrix.js) and a sum over them that keeps the name;
//  - a float32 sum with few outputs over long leading dims (a bias gradient, the loss) runs as a free view
//    [S, R/S, ...kept], a sum into S partials and a sum of those that keeps the name;
//  - an element-wise node with one reader, itself element-wise and of the same shape (or with one element), is
//    computed inside that reader's kernel ({ fused: node } as the operand, see kernels/elementwise.js).
import { ELEMENTWISE } from './kernels/elementwise.js';

const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const MAX_LEAVES = 7; // a kernel has 8 storage buffers: 7 inputs and the output
// op -> positions of the matrix operands
const MATMUL = { 'aten.mm.default': [0, 1], 'aten.addmm.default': [1, 2], 'aten.bmm.default': [0, 1] };
const COPIES = new Set(['aten.clone.default', 'aten.alias.default']); // same values: graph values are always packed
const VIEWS = new Set(['aten.view.default', 'aten.squeeze.dims', 'aten.unsqueeze.default']); // same bytes, new shape

/** permute(x, [0, ..., r-1, r-2]): swaps the last two dims and nothing else */
function isTranspose(node) {
  if (node.op !== 'aten.permute.default') return false;
  const r = node.args[1].length, dims = node.args[1].map((d) => (d + r) % r);
  return r >= 2 && dims.every((d, k) => d === (k === r - 2 ? r - 1 : k === r - 1 ? r - 2 : k));
}

/** `value` (args, a nested list, a ref...) with every ref passed through `fn`. */
function mapRefs(value, fn) {
  if (Array.isArray(value)) return value.map((v) => mapRefs(v, fn));
  return isRef(value) ? fn(value) : value;
}

/** Every value name `value` (a node's args) refers to, including through fused operands. */
export function refsOf(value) {
  if (Array.isArray(value)) return value.flatMap(refsOf);
  if (isRef(value)) return [value.ref];
  return value?.fused ? refsOf(value.fused.args) : [];
}

const isOne = (shape) => shape.reduce((a, b) => a * b, 1) === 1;
const valuesOf = (node) => (node.outs ? node.outs.filter(Boolean).map((o) => o.name) : [node.name]);

const SPLIT_K = { minK: 256, minChunk: 128, targetTiles: 256, maxSplit: 16 };

/**
 * Split-K (see the top of this file): an mm / bmm with tiles = B * ceil(M/64) * ceil(N/64) < targetTiles and
 * K >= minK runs as S = min(ceil(targetTiles / tiles), floor(K / minChunk), maxSplit) partial matmuls (S >= 2).
 * `metaOf(name)` gives a graph value's { dtype, shape }.
 */
function splitMatmuls(nodes, metaOf, rule) {
  const names = new Set(nodes.flatMap(valuesOf));
  return nodes.flatMap((node) => {
    if (node.op !== 'aten.mm.default' && node.op !== 'aten.bmm.default') return [node];
    const a = node.args[0], shape = metaOf(a.ref).shape;
    const K = a.t ? shape.at(-2) : shape.at(-1);
    const out = node.out.shape, [B, M, N] = out.length === 3 ? out : [1, ...out];
    const tiles = B * Math.ceil(M / 64) * Math.ceil(N / 64);
    const S = Math.min(Math.ceil(rule.targetTiles / tiles), Math.floor(K / rule.minChunk), rule.maxSplit);
    const parts = `${node.name}_splitk`;
    if (tiles >= rule.targetTiles || K < rule.minK || S < 2 || names.has(parts)) return [node];
    return [{ ...node, name: parts, split: S, out: { dtype: node.out.dtype, shape: [S, ...out] } },
      { name: node.name, op: 'aten.sum.dim_IntList', args: [{ ref: parts }, [0], false], kwargs: {}, out: node.out }];
  });
}

const SPLIT_SUM = { maxOutputs: 4096, minReduce: 256, targetThreads: 16384, minChunk: 16 };

/**
 * Split sums (see the top of this file): a float32 sum over leading dims (keepdim false) with N <= maxOutputs kept
 * elements and R >= minReduce reduced ones runs as a view [S, R/S, ...kept], a sum over dim 1 and a sum over dim 0,
 * S the largest divisor of R with S <= min(ceil(targetThreads / N), floor(R / minChunk)), S >= 2.
 * `metaOf(name)` gives a graph value's { dtype, shape }; `names` holds every value name in the graph.
 */
function splitSums(nodes, metaOf, names, rule, views) {
  const product = (shape) => shape.reduce((a, b) => a * b, 1);
  return nodes.flatMap((node) => {
    if (node.op !== 'aten.sum.dim_IntList' || node.out.dtype !== 'float32') return [node];
    const [x, dimsArg = [], keepdim = false] = node.args;
    // the new nodes are float32 with no kwargs: a dtype kwarg or an int input would be mislabelled, not refused
    if (Object.keys(node.kwargs ?? {}).length || metaOf(x.ref).dtype !== 'float32') return [node];
    const shape = metaOf(x.ref).shape, rank = shape.length;
    const dims = dimsArg.length ? dimsArg.map((d) => (d < 0 ? d + rank : d)) : [...Array(rank).keys()];
    const k = dims.length;
    if (keepdim || !k || [...dims].sort((a, b) => a - b).some((d, i) => d !== i)) return [node];
    const R = product(shape.slice(0, k)), kept = shape.slice(k), N = product(kept);
    if (N > rule.maxOutputs || R < rule.minReduce) return [node];
    let S = Math.min(Math.ceil(rule.targetThreads / N), Math.floor(R / rule.minChunk));
    while (S >= 2 && R % S) S--;
    const view = `${node.name}_sumview`, parts = `${node.name}_sumparts`;
    if (S < 2 || names.has(view) || names.has(parts)) return [node];
    const dtype = node.out.dtype;
    return [
      { name: view, op: 'aten.view.default', args: [x, [S, R / S, ...kept]], kwargs: {}, out: { dtype, shape: [S, R / S, ...kept] }, ...(views && { view: true }) },
      { name: parts, op: 'aten.sum.dim_IntList', args: [{ ref: view }, [1], false], kwargs: {}, out: { dtype, shape: [S, ...kept] } },
      { name: node.name, op: 'aten.sum.dim_IntList', args: [{ ref: parts }, [0], false], kwargs: {}, out: node.out },
    ];
  });
}

/** Inline element-wise nodes into their single element-wise reader (see the top of this file). */
function fuseElementwise(nodes, outputs) {
  const readers = new Map(); // value name -> how many times it is read
  for (const n of nodes) for (const r of refsOf(n.args)) readers.set(r, (readers.get(r) ?? 0) + 1);
  const made = new Map(), inlined = new Set();
  const result = nodes.map((n) => {
    let node = n;
    if (n.op in ELEMENTWISE) {
      let leaves = new Set(refsOf(n.args));
      const args = n.args.map((a) => {
        const e = isRef(a) ? made.get(a.ref) : undefined;
        if (!e || !(e.op in ELEMENTWISE) || readers.get(a.ref) !== 1 || outputs.has(a.ref)) return a;
        // a one-element value is the same at every element of the reader (its operands index to 0u)
        if (!isOne(e.out.shape) && JSON.stringify(e.out.shape) !== JSON.stringify(n.out.shape)) return a;
        const after = new Set([...leaves].filter((r) => r !== a.ref).concat(refsOf(e.args)));
        if (after.size > MAX_LEAVES) return a;
        leaves = after;
        inlined.add(e);
        return { fused: e };
      });
      if (args.some((a, k) => a !== n.args[k])) node = { ...n, args };
    }
    if (!node.outs) made.set(node.name, node);
    return node;
  });
  return result.filter((n) => !inlined.has(n));
}

/** @returns the nodes to run, in order (unchanged nodes are the graph's own objects) */
export function lower(ir, { fuse = true, views = true, splitK = true, splitSum = true } = {}) {
  const outputs = new Set(ir.outputs.map((o) => o.ref));
  const metas = new Map(ir.inputs.map((i) => [i.name, i])); // value name -> { dtype, shape }, as on the wire
  for (const n of ir.nodes) for (const o of n.outs ?? [n.out && { name: n.name, ...n.out }]) if (o) metas.set(o.name, o);
  const sameShape = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const alias = new Map(); // value name -> the equal value to read instead
  const made = new Map(); // value name -> its lowered single-output node
  let nodes = ir.nodes.map((n) => {
    let node = n;
    if (refsOf(n.args).some((r) => alias.has(r))) {
      node = { ...n, args: mapRefs(n.args, (a) => (alias.has(a.ref) ? { ...a, ref: alias.get(a.ref) } : a)) };
    }
    if (isTranspose(node)) {
      const src = made.get(node.args[0].ref);
      if (src && isTranspose(src) && !outputs.has(node.name)) alias.set(node.name, src.args[0].ref);
    }
    if (COPIES.has(node.op) && !node.kwargs?.memory_format && !outputs.has(node.name)) alias.set(node.name, node.args[0].ref);
    if (node.op === 'aten.expand.default' && !outputs.has(node.name) && sameShape(metas.get(node.args[0].ref)?.shape, node.out.shape)) {
      alias.set(node.name, node.args[0].ref);
    }
    // a graph output keeps its copy: it needs a buffer of its own that lasts to the end of the step
    if (views && VIEWS.has(node.op) && !outputs.has(node.name)) node = { ...node, view: true };
    if (node.op in MATMUL) {
      const args = [...node.args];
      for (const p of MATMUL[node.op]) {
        const src = made.get(args[p].ref);
        if (src && isTranspose(src)) args[p] = { ref: src.args[0].ref, t: true };
      }
      node = { ...node, args };
    }
    if (!node.outs) made.set(node.name, node);
    return node;
  });

  // drop what nothing reads, last node first so whole dead chains go
  const used = new Set(outputs);
  nodes = nodes.reverse().filter((node) => {
    if (!valuesOf(node).some((v) => used.has(v))) return false;
    for (const r of refsOf(node.args)) used.add(r);
    return true;
  }).reverse();
  if (splitK) {
    nodes = splitMatmuls(nodes, (r) => metas.get(r), { ...SPLIT_K, ...(splitK === true ? {} : splitK) });
    for (const n of nodes) if (!metas.has(n.name)) metas.set(n.name, { name: n.name, ...n.out }); // the partial matmuls
  }
  if (splitSum) {
    nodes = splitSums(nodes, (r) => metas.get(r), new Set(metas.keys()), { ...SPLIT_SUM, ...(splitSum === true ? {} : splitSum) }, views);
  }
  return fuse ? fuseElementwise(nodes, outputs) : nodes;
}
