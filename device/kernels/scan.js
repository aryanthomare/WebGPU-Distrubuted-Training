// Running reductions and sorting along one dim. Both work row by row, a row being the elements along that dim.
import { bindings, checkKwargs, dispatch, isNan, kernel, literal, numel, storageType, strides } from './wgsl.js';

const MAX_GROUPS = 65535;

/** The rows of x along `dimArg`: their number, length and stride, and WGSL for a row's first element. */
function rowsOf(shape, dimArg) {
  const rank = shape.length, dim = dimArg < 0 ? dimArg + rank : dimArg;
  const s = strides(shape)[dim] ?? 1, len = shape[dim] ?? 1; // a scalar is one row of one
  return { s, len, rows: len ? numel(shape) / len : 0, base: `(row / ${s}u) * ${len * s}u + row % ${s}u` };
}

/**
 * A running reduction: one thread per row goes along it once. `step` is the WGSL that takes in element v at position j
 * and updates acc (which holds the first element from j = 0 on) and at (a position); `result` is what it writes.
 */
function scan(x, dim, metaOf, out, step, result = 'acc', type = storageType(out.dtype)) {
  const meta = metaOf(x.ref), { s, len, rows, base } = rowsOf(meta.shape, dim);
  const body = `  let row = i;
  let base = ${base};
  var acc = ${type}(in0[base]);
  var at = 0u;
  for (var j = 0u; j < ${len}u; j++) {
    let v = ${type}(in0[base + j * ${s}u]);
    if (j > 0u) { ${step} }
    out[base + j * ${s}u] = ${result};
  }`;
  return { code: kernel([meta], out, body, rows), refs: [x.ref], numel: numel(out.shape), workgroups: dispatch(rows) };
}

const LONG_ROW = 256; // longer rows run in blocks

/**
 * A running sum of long rows in blocks of about sqrt(length), so a row keeps many threads busy: one thread per block
 * totals it (scratch), then one per block takes in the totals before it and goes along the block. `step` has to be
 * associative (sums are; a block's product could overflow where the running product doesn't).
 */
function scanBlocks(node, metaOf, step) {
  const [x, dim] = node.args, meta = metaOf(x.ref), { s, len, rows, base } = rowsOf(meta.shape, dim), type = storageType(node.out.dtype);
  const block = Math.ceil(Math.sqrt(len)), blocks = Math.ceil(len / block), threads = rows * blocks;
  const totals = { name: `${node.name}#totals`, dtype: node.out.dtype, shape: [rows, blocks] };
  const start = `  let row = i / ${blocks}u;
  let b = i % ${blocks}u;
  let base = ${base};
  let begin = b * ${block}u;`;
  const along = (first, then) => `  for (var j = ${first}; j < min(begin + ${block}u, ${len}u); j++) {
    let v = ${type}(in0[base + j * ${s}u]);
    ${then}
  }`;
  const total = `${start}
  var acc = ${type}(in0[base + begin * ${s}u]);
${along('begin + 1u', step)}
  out[i] = acc;`;
  const body = `${start}
  var acc = ${type}(in0[base]);
  if (b > 0u) { acc = in1[row * ${blocks}u]; }
  for (var k = 1u; k < b; k++) {
    let v = in1[row * ${blocks}u + k];
    ${step}
  }
${along('begin', `if (j > 0u) { ${step} }\n    out[base + j * ${s}u] = acc;`)}`;
  return [{ code: kernel([meta], totals, total), refs: [x.ref], numel: threads, scratch: totals },
    { code: kernel([meta, totals], node.out, body, threads), refs: [x.ref, totals.name], numel: numel(node.out.shape), workgroups: dispatch(threads) }];
}

const running = (step, inBlocks = false) => (node, metaOf) => {
  checkKwargs(node, ['dtype']);
  const [x, dim] = node.args;
  if (inBlocks && rowsOf(metaOf(x.ref).shape, dim).len > LONG_ROW) return scanBlocks(node, metaOf, step);
  return scan(x, dim, metaOf, node.out, step);
};

/** cummax / cummin: (values, positions). Of equal values the latest counts, and a NaN stays, as in torch. */
const runningBest = (sym) => (node, metaOf) => {
  checkKwargs(node);
  const [x, dim] = node.args, type = storageType(metaOf(x.ref).dtype);
  const wins = type === 'f32' ? `${isNan('v')} || (!${isNan('acc')} && v ${sym} acc)` : `v ${sym} acc`;
  return node.outs.flatMap((o, k) => (o ? [{ ...scan(x, dim, metaOf, o, `if (${wins}) { acc = v; at = j; }`, k ? 'i32(at)' : 'acc', type), out: k }] : []));
};

/**
 * sort.stable(x, stable=true, dim, descending): (values, positions). One workgroup of 64 threads per row sorts the row in
 * the output buffer with a bitonic network whose every exchange puts the earlier element first, so positions past the
 * end can be left out and any length works. Positions sort by (value, position): equal values keep their order. NaN
 * counts as the largest value, as in torch.
 */
function sort(node, metaOf) {
  checkKwargs(node, ['stable', 'dim', 'descending']);
  const x = node.args[0], { dim = -1, descending = false } = node.kwargs;
  if (node.args.length > 1) throw new Error(`${node.name} (${node.op}): options are expected as keyword arguments`);
  const meta = metaOf(x.ref), { s, len, rows, base } = rowsOf(meta.shape, dim), type = storageType(meta.dtype);
  const nan = (v) => (type === 'f32' ? isNan(v) : 'false');
  const before = descending ? `a > b || (${nan('a')} && !${nan('b')})` : `a < b || (${nan('b')} && !${nan('a')})`;
  const gx = Math.min(rows, MAX_GROUPS) || 1, gy = Math.ceil(rows / gx) || 1;
  let full = 1;
  while (full < len) full *= 2;
  return node.outs.flatMap((o, k) => {
    if (!o) return [];
    const at = (j) => `base + (${j}) * ${s}u`;
    const swap = k ? `let a = in0[${at('u32(p)')}]; let b = in0[${at('u32(q)')}]; if (before(b, a) || (!before(a, b) && q < p))`
      : 'if (before(q, p))';
    const code = `${bindings([meta], o)}
fn before(a: ${type}, b: ${type}) -> bool { return ${before}; }
fn exchange(base: u32, i: u32, j: u32) {
  if (j >= ${len}u) { return; }
  let p = out[${at('i')}];
  let q = out[${at('j')}];
  ${swap} { out[${at('i')}] = q; out[${at('j')}] = p; }
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wid.x + wid.y * ${gx}u;
  if (row >= ${rows}u) { return; }
  let base = ${base};
  for (var j = lid.x; j < ${len}u; j += 64u) { out[${at('j')}] = ${k ? 'i32(j)' : `in0[${at('j')}]`}; }
  storageBarrier();
  for (var size = 2u; size <= ${full}u; size *= 2u) { // sorted runs of size / 2 become runs of size
    for (var t = lid.x; t < ${full >> 1}u; t += 64u) {
      let first = t / (size / 2u) * size;
      let o = t % (size / 2u);
      exchange(base, first + o, first + size - 1u - o);
    }
    storageBarrier();
    for (var part = size / 2u; part >= 2u; part /= 2u) {
      for (var t = lid.x; t < ${full >> 1}u; t += 64u) {
        let i = t / (part / 2u) * part + t % (part / 2u);
        exchange(base, i, i + part / 2u);
      }
      storageBarrier();
    }
  }
}
`;
    return [{ code, refs: [x.ref], numel: numel(o.shape), workgroups: [gx, gy], out: k }];
  });
}

export const SCAN = {
  'aten.cumsum.default': running('acc += v;', true),
  'aten.cumprod.default': running('acc *= v;'),
  // log(exp(acc) + exp(v)); two -inf stay -inf
  'aten.logcumsumexp.default': running(`let m = max(acc, v); if (m > ${literal(-3.4e38, 'f32')}) { acc = m + log(1.0 + exp(min(acc, v) - m)); }`, true),
  'aten.cummax.default': runningBest('>='),
  'aten.cummin.default': runningBest('<='),
  'aten.sort.stable': sort,
};
