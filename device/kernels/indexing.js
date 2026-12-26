// Gather/scatter along one dim. Indices are int64 in PyTorch, i32 on the GPU.
import { checkKwargs, coord, kernel, literal, numel, storageType, strides } from './wgsl.js';

const norm = (d, rank) => (d < 0 ? d + rank : d);

/** gather(x, dim, index): out has index's shape; out[c] = x[c with c[dim] replaced by index[c]]. */
function gather(node, metaOf) {
  checkKwargs(node);
  const [x, dimArg, index] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref);
  const dim = norm(dimArg, xMeta.shape.length);
  const xs = strides(xMeta.shape);
  const terms = xMeta.shape.map((_, d) => (d === dim ? `u32(in1[i]) * ${xs[d]}u` : `${coord(node.out.shape, d)} * ${xs[d]}u`));
  const body = `  out[i] = in0[${terms.join(' + ')}];`;
  return { code: kernel([xMeta, iMeta], node.out, body), refs: [x.ref, index.ref], numel: numel(node.out.shape) };
}

/**
 * scatter.value(x, dim, index, value): out = x, then out[c with c[dim] = index[c]] = value for every c in index.
 * One thread per output element checks whether any index entry targets it (no write races).
 */
function scatterValue(node, metaOf) {
  checkKwargs(node);
  const [x, dimArg, index, value] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref);
  const rank = xMeta.shape.length, dim = norm(dimArg, rank);
  const is = strides(iMeta.shape);
  const others = [...Array(rank).keys()].filter((d) => d !== dim);
  const inRange = others.map((d) => `${coord(node.out.shape, d)} < ${iMeta.shape[d]}u`);
  const pos = [...others.map((d) => `${coord(node.out.shape, d)} * ${is[d]}u`), `j * ${is[dim]}u`].join(' + ');
  const v = literal(Number(typeof value === 'object' ? value.float.replace('inf', 'Infinity') : value), storageType(node.out.dtype));
  const body = `  var r = in0[i];
  if (${inRange.length ? inRange.join(' && ') : 'true'}) {
    for (var j = 0u; j < ${iMeta.shape[dim]}u; j++) {
      if (u32(in1[${pos}]) == ${coord(node.out.shape, dim)}) { r = ${v}; }
    }
  }
  out[i] = r;`;
  return { code: kernel([xMeta, iMeta], node.out, body), refs: [x.ref, index.ref], numel: numel(node.out.shape) };
}

/** embedding(weight[V, C], indices): out[..., c] = weight[indices[...], c]. Only the default options. */
function embedding(node, metaOf) {
  checkKwargs(node);
  const [w, idx, paddingIdx = -1, scaleGrad = false, sparse = false] = node.args;
  if (paddingIdx !== -1 || scaleGrad || sparse) throw new Error(`${node.name} (${node.op}): only the default options are supported`);
  const wMeta = metaOf(w.ref), C = wMeta.shape[1];
  const body = `  out[i] = in0[u32(in1[i / ${C}u]) * ${C}u + i % ${C}u];`;
  return { code: kernel([wMeta, metaOf(idx.ref)], node.out, body), refs: [w.ref, idx.ref], numel: numel(node.out.shape) };
}

/**
 * index_put(x, [indices], values, accumulate=true): out = x, then out[indices[j]] += values[j] for every j (rows along
 * dim 0; a negative index counts from the end). Embedding's backward. One thread per output element sums every matching j, so repeats add up with no races.
 */
function indexPut(node, metaOf) {
  checkKwargs(node);
  const [x, indices, values, accumulate = false] = node.args;
  if (!accumulate) throw new Error(`${node.name} (${node.op}): only accumulate=true is supported`);
  if (indices.length !== 1 || !indices[0]) throw new Error(`${node.name} (${node.op}): exactly one index tensor is supported`);
  const xMeta = metaOf(x.ref), iMeta = metaOf(indices[0].ref), vMeta = metaOf(values.ref);
  if (iMeta.dtype === 'bool') throw new Error(`${node.name} (${node.op}): a boolean mask index is not supported`);
  const row = numel(xMeta.shape.slice(1)), n = numel(iMeta.shape);
  if (numel(vMeta.shape) !== n * row) throw new Error(`${node.name} (${node.op}): values must have one row per index`);
  // shortcut: every thread scans all n indices (fine for character vocabularies); sort or bucket for big vocabularies
  const body = `  let r = i32(i / ${row}u);
  let c = i % ${row}u;
  var acc = in0[i];
  for (var j = 0u; j < ${n}u; j++) {
    if (in1[j] == r || in1[j] == r - ${xMeta.shape[0]}) { acc += in2[j * ${row}u + c]; }
  }
  out[i] = acc;`;
  return { code: kernel([xMeta, iMeta, vMeta], node.out, body), refs: [x.ref, indices[0].ref, values.ref], numel: numel(node.out.shape) };
}

export const INDEXING = {
  'aten.embedding.default': embedding,
  'aten.index_put.default': indexPut,
  'aten.gather.default': gather,
  'aten.scatter.value': scatterValue,
};
