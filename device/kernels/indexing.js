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

const CROWDED = 32; // a target with more than 1/32 of the entries that could aim at it looks through them all instead
const FEW_READS = 2 ** 20; // up to so many reads in all, looking through every entry is cheaper than building lists

/**
 * Lists of the index entries aimed at each target, in one scratch value: element t is the first entry of target t's list
 * (-1: none, -2: crowded, no list), element targets + j the entry after j. Three kernels: clear; every entry puts itself at
 * the front of its target's list; one thread per target puts its list in ascending order, so sums don't depend on which
 * thread came first. Reading a target then costs its own entries, not all of them.
 * `target`: WGSL that sets `to` (u32) for entry i, or returns for an entry that writes nowhere. `line`: how many entries could
 * aim at one target, the k-th being entry `entry(k)`, which does when `mine`, both WGSL of the reading kernel.
 * Small cases make no lists, just one kernel (`reach`: WGSL, whether output element i has entries that could aim at it).
 * The reading kernel binds `inputs` / `refs` from in<at> on. @returns { parts, inputs, refs, each(t, take): WGSL running `take` for each entry j (i32) of target t, in ascending order }
 */
function linkEntries(node, targets, index, iMeta, target, { line, entry, mine, reach = 'true', at }) {
  const n = numel(iMeta.shape), name = `${node.name}#links`, meta = { name, dtype: 'int32', shape: [targets + n] };
  const part = (inputs, refs, out, body, threads) => ({ code: kernel(inputs, out, body, threads), refs, numel: targets + n, workgroups: dispatch(threads), scratch: meta });
  const link = `${target}
  atomicStore(&out[${targets}u + i], atomicExchange(&out[to], i32(i)));`;
  const next = (j) => `out[${targets}u + u32(${j})]`;
  const order = `  var head = -1; // the list reversed: ascending already, if the entries arrived in order
  var count = 0u;
  var sorted = true;
  for (var j = out[i]; j >= 0;) {
    count++;
    if (count * ${CROWDED}u > ${line}u) { out[i] = -2; return; }
    let after = ${next('j')};
    sorted = sorted && (head < 0 || j < head);
    ${next('j')} = head;
    head = j;
    j = after;
  }
  if (!sorted) {
    for (var width = 1u; width < count; width *= 2u) { // merge sort: runs of \`width\` become runs of twice that
      var p = head;
      var tail = -1;
      head = -1;
      while (p >= 0) {
        var q = p;
        var np = 0u;
        while (np < width && q >= 0) { q = ${next('q')}; np++; }
        var nq = width;
        while (np > 0u || (nq > 0u && q >= 0)) {
          var e = p;
          if (np == 0u || (nq > 0u && q >= 0 && q < p)) { e = q; q = ${next('q')}; nq--; } else { p = ${next('p')}; np--; }
          if (tail >= 0) { ${next('tail')} = e; } else { head = e; }
          tail = e;
        }
        p = q;
      }
      ${next('tail')} = -1;
    }
  }
  out[i] = head;`;
  const parts = [part([], [], meta, '  out[i] = -1;', targets), part([iMeta], [index.ref], { ...meta, atomic: true }, link, n), part([], [], meta, order, targets)];
  const scan = (take) => `for (var k = 0u; k < ${line}u; k++) {
    let j = i32(${entry});
    if (${mine}) { ${take} }
  }`;
  if (line <= CROWDED || numel(node.out.shape) * line <= FEW_READS) return { inputs: [], refs: [], parts: [], each: (t, take) => `  if (${reach}) { ${scan(take)} }` };
  const each = (t, take) => `  let first = in${at}[${t}];
  if (first == -2) { ${scan(take)} }
  for (var j = first; j >= 0; j = in${at}[${targets}u + u32(j)]) { ${take} }`;
  return { inputs: [meta], refs: [name], parts, each };
}

/**
 * The scatter family: out = x, and element c of index and src goes to c with c[dim] = index[c]. `fold`: WGSL that takes
 * value v into r. One thread per output element goes through its own entries in order (linkEntries): no write races, and
 * the last of several plain writes stays. Without `includeSelf` the first value replaces x's.
 */
function scatter(node, metaOf, value, fold, { includeSelf = true, mean = false } = {}) {
  const [x, dimArg, index] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref), T = storageType(node.out.dtype), I = iMeta.shape;
  const rank = xMeta.shape.length, dim = norm(dimArg, rank), xs = strides(xMeta.shape), is = strides(I);
  const sum = (terms) => terms.join(' + ') || '0u';
  const place = I.map((_, d) => (d === dim ? `u32(in0[i]) * ${xs[d]}u` : `${coord(I, d)} * ${xs[d]}u`));
  const src = value?.ref ? metaOf(value.ref) : null;
  const links = linkEntries(node, numel(xMeta.shape), index, iMeta,
    `  if (in0[i] < 0 || in0[i] >= ${xMeta.shape[dim] ?? 1}) { return; }\n  let to = ${sum(place)};`, {
      line: I[dim] ?? 1,
      entry: sum(I.map((_, d) => (d === dim ? `k * ${is[d]}u` : `${coord(xMeta.shape, d)} * ${is[d]}u`))),
      mine: `in1[j] == i32(${rank ? coord(xMeta.shape, dim) : '0u'})`,
      reach: I.map((n, d) => (d === dim ? 'true' : `${coord(xMeta.shape, d)} < ${n}u`)).join(' && ') || 'true',
      at: src ? 3 : 2,
    });
  const v = src ? `in2[${sum(I.map((_, d) => `${coord(I, d, 'u32(j)')} * ${strides(src.shape)[d]}u`))}]`
    : literal(Number(typeof value === 'object' ? value.float.replace('inf', 'Infinity') : value), T);
  const body = `  var r = in0[i];
  var n = ${includeSelf ? 1 : 0}u;
${links.each('i', `let v = ${v}; if (n == 0u) { r = v; } else { ${fold} } n++;`)}
  out[i] = ${mean ? 'r / f32(max(n, 1u))' : 'r'};`;
  return [...links.parts, { code: kernel([xMeta, iMeta, ...(src ? [src] : []), ...links.inputs], node.out, body),
    refs: [x.ref, index.ref, ...(src ? [value.ref] : []), ...links.refs], numel: numel(node.out.shape) }];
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
 * element goes through its row's entries in order (linkEntries), so there are no races.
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
  const links = linkEntries(node, V, indices[0], iMeta, `  let r = select(in0[i], in0[i] + ${V}, in0[i] < 0);\n  if (r < 0 || r >= ${V}) { return; }\n  let to = u32(r);`,
    { line: n, entry: 'k', mine: `in1[k] == r || in1[k] == r - ${V}`, at: 3 });
  const body = `  let r = i32(i / ${row}u);
  let c = i % ${row}u;
  var acc = in0[i];
${links.each('r', `acc ${accumulate ? '+=' : '='} in2[u32(j) * ${row}u + c];`)}
  out[i] = acc;`;
  return [...links.parts, { code: kernel([xMeta, iMeta, vMeta, ...links.inputs], node.out, body), refs: [x.ref, indices[0].ref, values.ref, ...links.refs], numel: numel(node.out.shape) }];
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
