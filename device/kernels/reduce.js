// Reductions: one thread per output element (or per block of its values), looping with baked bounds; softmax and
// log_softmax: one workgroup per row.
import { bindings, checkKwargs, coord, isNan, kernel, literal, numel, storageType, strides } from './wgsl.js';

const norm = (d, rank) => (d < 0 ? d + rank : d);

// Reductions of at least minReduced values into at most maxOutputs run in blocks (see `reduce`).
const BLOCKS = { minReduced: 256, maxOutputs: 4096, threads: 65536 };

/**
 * op(x, dims, keepdim=false), dims == [] meaning every dim: `acc` starts as `first`, and `fold(v)` is the WGSL
 * statement that takes in one element v (cast to `acc`'s type, the output's by default); `result` is what is written.
 * With `inBlocks` (`fold` also takes in partial results), many values into few outputs run as two kernels, so that they
 * keep more threads busy than there are outputs: partial results over blocks of the values (scratch, about the square root of
 * them per output), then one thread per output over its partials.
 */
function reduce(node, metaOf, first, fold, { acc = storageType(node.out.dtype), result = 'acc', inBlocks = false } = {}) {
  checkKwargs(node);
  const [x, dimsArg = [], keepdim = false] = node.args;
  const inMeta = metaOf(x.ref);
  const rank = inMeta.shape.length;
  const reduced = new Set((dimsArg.length ? dimsArg : [...Array(rank).keys()]).map((d) => norm(d, rank)));
  const inStrides = strides(inMeta.shape);

  // offset of the first element of output o, from the output coordinate of each kept input dim
  const terms = [];
  let outPos = 0;
  for (let d = 0; d < rank; d++) {
    if (reduced.has(d)) { if (keepdim) outPos++; continue; }
    terms.push(`${coord(node.out.shape, outPos, 'o')} * ${inStrides[d]}u`);
    outPos++;
  }
  // one loop per run of neighbouring reduced dims
  const runs = [];
  for (const d of [...reduced].sort((a, b) => a - b)) {
    if (reduced.has(d - 1)) runs.push({ size: runs.pop().size * inMeta.shape[d], stride: inStrides[d] });
    else runs.push({ size: inMeta.shape[d], stride: inStrides[d] });
  }
  const outputs = numel(node.out.shape), values = runs.reduce((a, r) => a * r.size, 1);
  const split = inBlocks && values >= BLOCKS.minReduced && outputs > 0 && outputs <= BLOCKS.maxOutputs;

  let blocks = 1; // per output; block b covers block (b / before) % count of each run, the longest runs cut first
  if (split) {
    const wanted = Math.min(Math.ceil(Math.sqrt(values)), Math.ceil(BLOCKS.threads / outputs));
    for (const r of [...runs].sort((a, b) => b.size - a.size)) {
      const block = Math.ceil(r.size / Math.min(r.size, Math.ceil(wanted / blocks))), count = Math.ceil(r.size / block);
      if (count > 1) Object.assign(r, { block, count, before: blocks });
      blocks *= count;
    }
  }
  const loop = ({ size, block, count, before }, k) => (block
    ? `let s${k} = (b / ${before}u) % ${count}u * ${block}u;\n  for (var r${k} = s${k}; r${k} < min(s${k} + ${block}u, ${size}u); r${k}++) {`
    : `for (var r${k} = 0u; r${k} < ${size}u; r${k}++) {`);
  const off = ['base', ...runs.map((r, k) => `r${k} * ${r.stride}u`)].join(' + ');
  const body = (o, write) => `  let o = ${o};
  let base = ${terms.join(' + ') || '0u'};
  var acc = ${first};
  ${runs.map(loop).join('\n  ')}
    ${fold(`${acc}(in0[${off}])`)}
  ${'}'.repeat(runs.length)}
  out[i] = ${write};`;
  if (!split) return { code: kernel([inMeta], node.out, body('i', result)), refs: [x.ref], numel: outputs };
  const partial = { name: `${node.name}#partial`, dtype: node.out.dtype, shape: [blocks, outputs] }; // neighbouring threads take neighbouring outputs, so they read neighbouring values
  const combine = `  var acc = ${first};
  for (var b = 0u; b < ${blocks}u; b++) { ${fold(`in0[b * ${outputs}u + i]`)} }
  out[i] = ${result};`;
  return [{ code: kernel([inMeta], partial, `  let b = i / ${outputs}u;\n${body(`i % ${outputs}u`, 'acc')}`), refs: [x.ref], numel: outputs * blocks, scratch: partial },
    { code: kernel([partial], node.out, combine), refs: [partial.name], numel: outputs }];
}

/** sum: a bool input counts trues (int64 output). */
export const sum = (node, metaOf, result) => reduce(node, metaOf, `${storageType(node.out.dtype)}(0)`, (v) => `acc += ${v};`, { result, inBlocks: true });

/** prod(x, dim, keepdim), or of every element. In one pass: a block's product could overflow where the whole one doesn't. */
function prod(node, metaOf) {
  const [x, dim, keepdim = false] = node.args, one = `${storageType(node.out.dtype)}(1)`;
  return reduce({ ...node, args: [x, dim === undefined ? [] : [dim], keepdim] }, metaOf, one, (v) => `acc *= ${v};`);
}

/** What `sym` ('>' or '<') starts from and how it takes in an element: a NaN wins, as in torch. `then`: WGSL for a new best. */
function best(sym, dtype, then = '') {
  const max = sym === '>', nan = dtype === 'float32';
  const first = nan ? literal(max ? -Infinity : Infinity, 'f32') : dtype === 'bool' ? `u32(${max ? 0 : 1})` : max ? 'i32(-2147483647 - 1)' : 'i32(2147483647)';
  const wins = nan ? `(${isNan('v')} && !${isNan('acc')}) || (!${isNan('acc')} && v ${sym} acc)` : `v ${sym} acc`;
  return { first, fold: (v) => `{ let v = ${v}; if (${wins}) { acc = v; ${then} } }` };
}

/** amax / amin(x, dims, keepdim). */
const extreme = (sym, inBlocks = true) => (node, metaOf) => {
  const { first, fold } = best(sym, node.out.dtype);
  return reduce(node, metaOf, first, fold, { inBlocks });
};

/** argmax / argmin(x, dim, keepdim): the position of the first best element along dim. */
const arg = (sym) => (node, metaOf) => {
  const [x, dim, keepdim = false] = node.args, { dtype } = metaOf(x.ref);
  if (typeof dim !== 'number') throw new Error(`${node.name} (${node.op}): a dim is needed`);
  const { first, fold } = best(sym, dtype, 'at = r0;');
  return reduce({ ...node, args: [x, [dim], keepdim] }, metaOf, `${first};\n  var at = 0u`, fold, { acc: storageType(dtype), result: 'i32(at)' });
};

/** max.dim / min.dim(x, dim, keepdim): (the best value, its position). */
const withPosition = (sym) => (node, metaOf) => node.outs.flatMap((o, k) => {
  if (!o) return [];
  const [x, dim, keepdim = false] = node.args, part = { ...node, outs: undefined, out: o };
  return [{ ...(k ? arg(sym)(part, metaOf) : extreme(sym, false)({ ...part, args: [x, [dim], keepdim] }, metaOf)), out: k }];
});

const ROW = 64; // threads per row (softmax): each takes every ROW-th element, then they combine in workgroup memory
const MAX_GROUPS = 65535;

/**
 * Softmax-like ops along `dim`: one workgroup of ROW threads per row. The threads find the row's max and the sum of
 * exp(x - max) together (a halving tree in workgroup memory), then each writes its own elements as `finish`, a WGSL
 * expression of x (the element), mx and sum. Rows past 65,535 workgroups use a second dispatch dimension.
 */
function rowwise(node, metaOf, finish) {
  checkKwargs(node);
  const [x, dimArg, halfToFloat = false] = node.args;
  if (halfToFloat) throw new Error(`${node.name}: half_to_float=true is unsupported`);
  const inMeta = metaOf(x.ref);
  const dim = norm(dimArg, inMeta.shape.length);
  const s = strides(inMeta.shape)[dim], len = inMeta.shape[dim];
  const rows = len ? numel(inMeta.shape) / len : 0;
  const gx = Math.min(rows, MAX_GROUPS) || 1, gy = Math.ceil(rows / gx) || 1;
  const tree = (combine) => [32, 16, 8, 4, 2, 1].map((k) =>
    `  if (t < ${k}u) { part[t] = ${combine(`part[t]`, `part[t + ${k}u]`)}; }\n  workgroupBarrier();`).join('\n');
  const code = `${bindings([inMeta], node.out)}
var<workgroup> part: array<f32, ${ROW}>;
@compute @workgroup_size(${ROW})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wid.x + wid.y * ${gx}u;
  if (row >= ${rows}u) { return; } // the whole workgroup: barriers below stay uniform
  let base = (row / ${s}u) * ${len * s}u + row % ${s}u;
  let t = lid.x;
  var m = in0[base + min(t, ${len - 1}u) * ${s}u]; // a real element of the row: exact for any values (a constant isn't)
  for (var j = t; j < ${len}u; j += ${ROW}u) { m = max(m, in0[base + j * ${s}u]); }
  part[t] = m;
  workgroupBarrier();
${tree((p, q) => `max(${p}, ${q})`)}
  let mx = part[0];
  workgroupBarrier();
  var total = 0.0;
  for (var j = t; j < ${len}u; j += ${ROW}u) { total += exp(in0[base + j * ${s}u] - mx); }
  part[t] = total;
  workgroupBarrier();
${tree((p, q) => `${p} + ${q}`)}
  let sum = part[0];
  for (var j = t; j < ${len}u; j += ${ROW}u) {
    let i = base + j * ${s}u;
    out[i] = ${finish('in0[i]')};
  }
}
`;
  return { code, refs: [x.ref], numel: numel(node.out.shape), workgroups: [gx, gy] };
}

/** _log_softmax(x, dim, half_to_float): x - max - log(sum(exp(x - max))) along dim. */
const logSoftmax = (node, metaOf) => rowwise(node, metaOf, (x) => `${x} - mx - log(sum)`);

/** _softmax(x, dim, half_to_float): exp(x - max) / sum(exp(x - max)) along dim. */
const softmax = (node, metaOf) => rowwise(node, metaOf, (x) => `exp(${x} - mx) / sum`);

/** mean(x, dims, keepdim=false): sum over dims, divided by the number of elements summed. */
function mean(node, metaOf) {
  const [x, dimsArg = [], keepdim = false, dtype = null] = node.args;
  if (dtype !== null) throw new Error(`${node.name} (${node.op}): dtype is not supported`);
  const shape = metaOf(x.ref).shape, rank = shape.length;
  const dims = dimsArg.length ? dimsArg.map((d) => norm(d, rank)) : [...Array(rank).keys()];
  const count = dims.reduce((a, d) => a * shape[d], 1);
  return sum({ ...node, args: [x, dimsArg, keepdim] }, metaOf, `acc / f32(${count})`);
}

export const REDUCE = {
  'aten.sum.dim_IntList': sum,
  'aten.mean.dim': mean,
  'aten.amax.default': extreme('>'),
  'aten.amin.default': extreme('<'),
  'aten.argmax.default': arg('>'),
  'aten.argmin.default': arg('<'),
  'aten.max.dim': withPosition('>'),
  'aten.min.dim': withPosition('<'),
  'aten.prod.default': prod,
  'aten.prod.dim_int': prod,
  'aten._log_softmax.default': logSoftmax,
  'aten._softmax.default': softmax,
};
