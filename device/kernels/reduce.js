// Reductions: one thread per output element, looping over the reduced elements with baked bounds; softmax and
// log_softmax: one workgroup per row.
import { bindings, checkKwargs, coord, isNan, kernel, literal, numel, storageType, strides } from './wgsl.js';

const norm = (d, rank) => (d < 0 ? d + rank : d);

/**
 * op(x, dims, keepdim=false), dims == [] meaning every dim: `acc` starts as `first`, and `fold(v)` is the WGSL
 * statement that takes in one element v (already in the output's type).
 */
function reduce(node, metaOf, first, fold) {
  checkKwargs(node);
  const [x, dimsArg = [], keepdim = false] = node.args;
  const inMeta = metaOf(x.ref);
  const rank = inMeta.shape.length;
  const reduced = new Set((dimsArg.length ? dimsArg : [...Array(rank).keys()]).map((d) => norm(d, rank)));
  const inStrides = strides(inMeta.shape);
  const acc = storageType(node.out.dtype);

  // base offset from the output coordinate of each kept input dim
  const terms = [];
  let outPos = 0;
  for (let d = 0; d < rank; d++) {
    if (reduced.has(d)) { if (keepdim) outPos++; continue; }
    terms.push(`${coord(node.out.shape, outPos)} * ${inStrides[d]}u`);
    outPos++;
  }
  const base = terms.length ? terms.join(' + ') : '0u';

  // one nested loop per reduced dim
  const dims = [...reduced].sort((a, b) => a - b);
  const open = dims.map((d, k) => `${'  '.repeat(k + 1)}for (var r${k} = 0u; r${k} < ${inMeta.shape[d]}u; r${k}++) {`).join('\n');
  const close = dims.map((_, k) => `${'  '.repeat(dims.length - k)}}`).join('\n');
  const off = ['base', ...dims.map((d, k) => `r${k} * ${inStrides[d]}u`)].join(' + ');
  const body = `  let base = ${base};
  var acc = ${first};
${open}
${'  '.repeat(dims.length + 1)}${fold(`${acc}(in0[${off}])`)}
${close}
  out[i] = acc;`;
  return { code: kernel([inMeta], node.out, body), refs: [x.ref], numel: numel(node.out.shape) };
}

/** sum: a bool input counts trues (int64 output). */
const sum = (node, metaOf) => reduce(node, metaOf, `${storageType(node.out.dtype)}(0)`, (v) => `acc += ${v};`);

/** amax: a NaN among the elements wins, as in torch. */
function amax(node, metaOf) {
  const float = node.out.dtype === 'float32';
  const first = float ? literal(-Infinity, 'f32') : node.out.dtype === 'bool' ? 'u32(0)' : literal(-(2 ** 31), 'i32');
  const fold = (v) => (float ? `{ let v = ${v}; if (${isNan('v')} || (!${isNan('acc')} && v > acc)) { acc = v; } }` : `acc = max(acc, ${v});`);
  return reduce(node, metaOf, first, fold);
}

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
  const g = sum({ ...node, args: [x, dimsArg, keepdim] }, metaOf);
  return { ...g, code: g.code.replace('  out[i] = acc;', `  out[i] = acc / f32(${count});`) };
}

export const REDUCE = {
  'aten.sum.dim_IntList': sum,
  'aten.mean.dim': mean,
  'aten.amax.default': amax,
  'aten._log_softmax.default': logSoftmax,
  'aten._softmax.default': softmax,
};
