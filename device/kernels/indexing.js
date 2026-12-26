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

// how scatter_reduce takes in an element v
const FOLDS = { sum: 'r += v;', mean: 'r += v;', prod: 'r *= v;', amax: 'r = max(r, v);', amin: 'r = min(r, v);' };

/**
 * The scatter family: out = x, and element c of index and src goes to c with c[dim] = index[c]. `fold`: WGSL that takes
 * value v into r. One thread per output element looks at every index entry in its line (no write races), in order, so
 * the last of several plain writes stays. Without `includeSelf` the first value replaces x's.
 */
function scatter(node, metaOf, value, fold, { includeSelf = true, mean = false } = {}) {
  const [x, dimArg, index] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref), T = storageType(node.out.dtype);
  const rank = xMeta.shape.length, dim = norm(dimArg, rank);
  const others = [...Array(rank).keys()].filter((d) => d !== dim);
  const inRange = others.map((d) => `${coord(node.out.shape, d)} < ${iMeta.shape[d]}u`);
  const at = (shape) => { const st = strides(shape); return [...others.map((d) => `${coord(node.out.shape, d)} * ${st[d]}u`), `j * ${st[dim] ?? 1}u`].join(' + '); };
  const src = value?.ref ? metaOf(value.ref) : null;
  const v = src ? `in2[${at(src.shape)}]` : literal(Number(typeof value === 'object' ? value.float.replace('inf', 'Infinity') : value), T);
  const body = `  var r = in0[i];
  var n = ${includeSelf ? 1 : 0}u;
  if (${inRange.length ? inRange.join(' && ') : 'true'}) {
    for (var j = 0u; j < ${iMeta.shape[dim] ?? 1}u; j++) {
      if (u32(in1[${at(iMeta.shape)}]) == ${rank ? coord(node.out.shape, dim) : '0u'}) {
        let v = ${v};
        if (n == 0u) { r = v; } else { ${fold} }
        n++;
      }
    }
  }
  out[i] = ${mean ? 'r / f32(max(n, 1u))' : 'r'};`;
  return { code: kernel(src ? [xMeta, iMeta, src] : [xMeta, iMeta], node.out, body), refs: [x.ref, index.ref, ...(src ? [value.ref] : [])], numel: numel(node.out.shape) };
}

/** scatter(x, dim, index, value or src) and scatter_add(x, dim, index, src). */
const plainScatter = (fold) => (node, metaOf) => {
  checkKwargs(node);
  return scatter(node, metaOf, node.args[3], fold);
};

/** scatter_reduce(x, dim, index, src, reduce, include_self=true). */
function scatterReduce(node, metaOf) {
  checkKwargs(node, ['include_self']);
  const [, , , src, how] = node.args;
  if (!(how in FOLDS) || (how === 'mean' && node.out.dtype !== 'float32')) throw new Error(`${node.name} (${node.op}): reduce=${how} of ${node.out.dtype} is not supported`);
  return scatter(node, metaOf, src, FOLDS[how], { includeSelf: node.kwargs.include_self ?? true, mean: how === 'mean' });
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
 * index_put(x, [indices], values, accumulate): out = x, then out[indices[j]] += values[j] (or = values[j]: the last one
 * stays) for every j (rows along dim 0; a negative index counts from the end). Embedding's backward. One thread per output
 * element goes through every j, so there are no races.
 */
function indexPut(node, metaOf) {
  checkKwargs(node);
  const [x, indices, values, accumulate = false] = node.args;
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
    if (in1[j] == r || in1[j] == r - ${xMeta.shape[0]}) { acc ${accumulate ? '+=' : '='} in2[j * ${row}u + c]; }
  }
  out[i] = acc;`;
  return { code: kernel([xMeta, iMeta, vMeta], node.out, body), refs: [x.ref, indices[0].ref, values.ref], numel: numel(node.out.shape) };
}

export const INDEXING = {
  'aten.embedding.default': embedding,
  'aten.index_put.default': indexPut,
  'aten.gather.default': gather,
  'aten.scatter.value': plainScatter('r = v;'),
  'aten.scatter.src': plainScatter('r = v;'),
  'aten.scatter_add.default': plainScatter('r += v;'),
  'aten.scatter_reduce.two': scatterReduce,
};
