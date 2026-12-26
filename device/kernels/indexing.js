// Gather/scatter along one dim. Indices are int64 in PyTorch, i32 on the GPU.
import { checkKwargs, coord, dispatch, kernel, literal, numel, storageType, strides } from './wgsl.js';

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
 * Lists of the index entries aimed at each target, built by two kernels in one scratch value: element t is the first
 * entry of target t's list, element targets + j the entry after j, -1 ends a list. `target` is WGSL that sets `to` (u32) for entry i,
 * or returns for an entry that writes nowhere. A list is in no fixed order. Reading an element then costs its own entries,
 * not all of them. @returns { parts, meta, name, walk(first): WGSL loop head over the entries j of a list }
 */
function linkEntries(node, targets, index, iMeta, target) {
  const n = numel(iMeta.shape), name = `${node.name}#links`, meta = { name, dtype: 'int32', shape: [targets + n] };
  const link = `${target}
  atomicStore(&out[${targets}u + i], atomicExchange(&out[to], i32(i)));`;
  const part = (inputs, refs, out, body, threads) => ({ code: kernel(inputs, out, body, threads), refs, numel: targets + n, workgroups: dispatch(threads), scratch: meta });
  return { name, meta, parts: [part([], [], meta, '  out[i] = -1;', targets), part([iMeta], [index.ref], { ...meta, atomic: true }, link, n)],
    walk: (first) => `for (var j = in1[${first}]; j >= 0; j = in1[${targets}u + u32(j)])` };
}

/**
 * The scatter family: out = x, and element c of index and src goes to c with c[dim] = index[c]. `fold`: WGSL that takes
 * value v of entry j into r. One thread per output element goes through its own entries (linkEntries), so there are no
 * write races. Without `includeSelf` the first value replaces x's.
 */
function scatter(node, metaOf, value, fold, { includeSelf = true, mean = false } = {}) {
  const [x, dimArg, index] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref), T = storageType(node.out.dtype);
  const rank = xMeta.shape.length, dim = norm(dimArg, rank), xs = strides(xMeta.shape);
  const place = iMeta.shape.map((_, d) => (d === dim ? `u32(in0[i]) * ${xs[d]}u` : `${coord(iMeta.shape, d)} * ${xs[d]}u`));
  const links = linkEntries(node, numel(xMeta.shape), index, iMeta,
    `  if (in0[i] < 0 || in0[i] >= ${xMeta.shape[dim] ?? 1}) { return; }\n  let to = ${place.join(' + ') || '0u'};`);
  const src = value?.ref ? metaOf(value.ref) : null;
  const at = () => iMeta.shape.map((_, d) => `${coord(iMeta.shape, d, 'u32(j)')} * ${strides(src.shape)[d]}u`).join(' + ') || '0u';
  const v = src ? `in2[${at()}]` : literal(Number(typeof value === 'object' ? value.float.replace('inf', 'Infinity') : value), T);
  const body = `  var r = in0[i];
  var n = ${includeSelf ? 1 : 0}u;
  var last = -1;
  ${links.walk('i')} {
    let v = ${v};
    if (n == 0u) { r = v; } else { ${fold} }
    n++;
  }
  out[i] = ${mean ? 'r / f32(max(n, 1u))' : 'r'};`;
  return [...links.parts, { code: kernel([xMeta, links.meta, ...(src ? [src] : [])], node.out, body), refs: [x.ref, links.name, ...(src ? [value.ref] : [])], numel: numel(node.out.shape) }];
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
 * element goes through its row's entries (linkEntries), so there are no races.
 */
function indexPut(node, metaOf) {
  checkKwargs(node);
  const [x, indices, values, accumulate = false] = node.args;
  if (indices.length !== 1 || !indices[0]) throw new Error(`${node.name} (${node.op}): exactly one index tensor is supported`);
  const xMeta = metaOf(x.ref), iMeta = metaOf(indices[0].ref), vMeta = metaOf(values.ref);
  if (iMeta.dtype === 'bool') throw new Error(`${node.name} (${node.op}): a boolean mask index is not supported`);
  const row = numel(xMeta.shape.slice(1)), n = numel(iMeta.shape);
  if (numel(vMeta.shape) !== n * row) throw new Error(`${node.name} (${node.op}): values must have one row per index`);
  const V = xMeta.shape[0];
  const links = linkEntries(node, V, indices[0], iMeta, `  let r = select(in0[i], in0[i] + ${V}, in0[i] < 0);\n  if (r < 0 || r >= ${V}) { return; }\n  let to = u32(r);`);
  const take = `in2[u32(j) * ${row}u + c]`;
  const body = `  let c = i % ${row}u;
  var acc = in0[i];
  var last = -1;
  ${links.walk(`i / ${row}u`)} {
    ${accumulate ? `acc += ${take};` : `if (j > last) { last = j; acc = ${take}; }`}
  }
  out[i] = acc;`;
  return [...links.parts, { code: kernel([xMeta, links.meta, vMeta], node.out, body), refs: [x.ref, links.name, values.ref], numel: numel(node.out.shape) }];
}

export const INDEXING = {
  'aten.embedding.default': embedding,
  'aten.index_put.default': indexPut,
  'aten.gather.default': gather,
  'aten.scatter.value': plainScatter('r = v;'),
  'aten.scatter.src': plainScatter('if (j > last) { last = j; r = v; }'),
  'aten.scatter_add.default': plainScatter('r += v;'),
  'aten.scatter_reduce.two': scatterReduce,
};
