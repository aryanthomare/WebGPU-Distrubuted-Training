// Matrix multiply: a workgroup computes one 64x64 tile of the output. The inner dimension K is walked in blocks of
// 16: the threads copy a 64x16 piece of `a` and a 16x64 piece of `b` into workgroup memory together, then multiply
// from there, so each value read from GPU memory is used 64 times. Two kernels (the node's `matmul`, set by the
// runtime per shape, autotune.js): `tiled` (16x16 threads, 4x4 outputs each; the default), `reg8` (8x8 threads,
// 8x8 outputs each, reading workgroup memory as vec4) and `reg8x4` (16x8 threads, 8x4 outputs each, vec4 workgroup
// memory): each is faster on some shapes and devices, slower on others (docs/benchmarks.md).
// An operand marked `t` (lower.js) is stored transposed and read in place, with no copy. bmm runs one grid of tiles
// per batch entry (workgroup_id.z).
import { bindings, broadcastIndex, checkKwargs, numel } from './wgsl.js';

const TILE = 64, KBLOCK = 16; // 2 * TILE * KBLOCK f32 of workgroup memory = 8 KB (the default limit is 16 KB)
const SIDE = 16, PER = TILE / SIDE; // tiled: threads per side of the workgroup; outputs per thread per side (vec4f: 4)
const range = (n) => Array.from({ length: n }, (_, i) => i);

/** tiled: 16x16 threads, each 4x4 outputs (one vec4 accumulator per row). */
function tiledCode({ head, M, N, prologue, a, b, store }) {
  return `${head}
var<workgroup> ta: array<f32, ${TILE * KBLOCK}>; // [row in tile][k in block]
var<workgroup> tb: array<f32, ${KBLOCK * TILE}>; // [k in block][column in tile]
@compute @workgroup_size(${SIDE}, ${SIDE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  ${prologue}
  let m0 = wid.y * ${TILE}u;
  let n0 = wid.x * ${TILE}u;
  var acc: array<vec4f, ${PER}>; // this thread's outputs: rows lid.y * ${PER} + j, columns lid.x * ${PER} + c
  for (var k0 = kBegin; k0 < kEnd; k0 += ${KBLOCK}u) {
    for (var j = 0u; j < ${PER}u; j++) { // each thread loads ${PER} values of each piece; past an edge it loads zero
      {
        let r = lid.y * ${PER}u + j;
        let m = m0 + r;
        let k = k0 + lid.x;
        var v = 0.0;
        if (m < ${M}u && k < kEnd) { v = ${a}; }
        ta[r * ${KBLOCK}u + lid.x] = v;
      }
      {
        let c = lid.x * ${PER}u + j;
        let n = n0 + c;
        let k = k0 + lid.y;
        var v = 0.0;
        if (n < ${N}u && k < kEnd) { v = ${b}; }
        tb[lid.y * ${TILE}u + c] = v;
      }
    }
    workgroupBarrier();
    for (var kk = 0u; kk < ${KBLOCK}u; kk++) {
      let o = kk * ${TILE}u + lid.x * ${PER}u;
      let bv = vec4f(tb[o], tb[o + 1u], tb[o + 2u], tb[o + 3u]);
      for (var j = 0u; j < ${PER}u; j++) { acc[j] += ta[(lid.y * ${PER}u + j) * ${KBLOCK}u + kk] * bv; }
    }
    workgroupBarrier();
  }
  for (var j = 0u; j < ${PER}u; j++) {
    for (var c = 0u; c < ${PER}u; c++) {
${store(`m0 + lid.y * ${PER}u + j`, `n0 + lid.x * ${PER}u + c`, 'acc[j][c]')}
    }
  }
}
`;
}

/**
 * reg8: 8x8 threads, each 8x8 outputs in 16 vec4 accumulators (acc<row>_<half>), the inner block unrolled. Workgroup
 * memory is [k in block][64 rows or columns] as vec4, so one read gives a thread 4 rows of `a` or 4 columns of `b`;
 * each thread loads 4 of those vec4s per piece and writes them whole.
 */
function reg8Code({ head, M, N, prologue, a, b, store }) {
  const W = TILE / 4; // vec4s per k row of a piece
  const acc = range(8).flatMap((r) => range(2).map((h) => `acc${r}_${h}`));
  const inner = `    for (var kk = 0u; kk < ${KBLOCK}u; kk++) {
      let a0 = ta[kk * ${W}u + lid.y * 2u]; let a1 = ta[kk * ${W}u + lid.y * 2u + 1u];
      let b0 = tb[kk * ${W}u + lid.x * 2u]; let b1 = tb[kk * ${W}u + lid.x * 2u + 1u];
${range(8).map((r) => { const v = `${r < 4 ? 'a0' : 'a1'}.${'xyzw'[r % 4]}`; return `      acc${r}_0 += ${v} * b0; acc${r}_1 += ${v} * b1;`; }).join('\n')}
    }`;
  const writes = range(8).flatMap((r) => range(2).flatMap((h) => range(4).map((c) =>
    store(`m0 + lid.y * 8u + ${r}u`, `n0 + lid.x * 8u + ${h * 4 + c}u`, `acc${r}_${h}[${c}]`)))).join('\n');
  return `${head}
var<workgroup> ta: array<vec4f, ${KBLOCK * W}>; // [k in block][row in tile / 4]
var<workgroup> tb: array<vec4f, ${KBLOCK * W}>; // [k in block][column in tile / 4]
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u,
        @builtin(local_invocation_index) li: u32) {
  ${prologue}
  let m0 = wid.y * ${TILE}u;
  let n0 = wid.x * ${TILE}u;
${acc.map((a) => `  var ${a} = vec4f(0.0);`).join('\n')}
  for (var k0 = kBegin; k0 < kEnd; k0 += ${KBLOCK}u) {
    // Each piece is ${KBLOCK * W} vec4s; thread li writes entries li + 64p whole. A lane write to a shared vector may
    // touch the whole vector (WGSL): WebKit's compiler does, and four threads raced (iPhone, 2026-11-11).
    for (var p = 0u; p < 4u; p++) {
      let idx = li + p * 64u;
      let k = k0 + idx / ${W}u; // entry idx: k in block idx / ${W}, rows (columns) 4 * (idx % ${W}) + 0..3
      let w4 = (idx % ${W}u) * 4u;
      {
        var v = vec4f(0.0);
        for (var c = 0u; c < 4u; c++) { let m = m0 + w4 + c; if (m < ${M}u && k < kEnd) { v[c] = ${a}; } }
        ta[idx] = v;
      }
      {
        var v = vec4f(0.0);
        for (var c = 0u; c < 4u; c++) { let n = n0 + w4 + c; if (n < ${N}u && k < kEnd) { v[c] = ${b}; } }
        tb[idx] = v;
      }
    }
    workgroupBarrier();
${inner}
    workgroupBarrier();
  }
${writes}
}
`;
}

/**
 * reg8x4: 16 threads across the columns by 8 down the rows, each 8 rows by 4 columns of outputs (acc<row>, one vec4
 * of columns each). Workgroup memory is [k in block][64 rows or columns] as vec4 along the outputs. Each thread loads
 * its own rows of `a` (k = lid.x) and its own 4 columns of `b` (k = lid.y and lid.y + 8), writing whole vec4s. Each
 * output is summed over k in the same order as tiled.
 */
function reg8x4Code({ head, M, N, prologue, a, b, store }) {
  const W = TILE / 4; // vec4s per k row of a piece
  const writes = range(8).flatMap((r) => range(4).map((c) =>
    store(`m0 + lid.y * 8u + ${r}u`, `n0 + lid.x * 4u + ${c}u`, `acc${r}[${c}]`))).join('\n');
  return `${head}
var<workgroup> ta: array<vec4f, ${KBLOCK * W}>; // [k in block][row in tile / 4]
var<workgroup> tb: array<vec4f, ${KBLOCK * W}>; // [k in block][column in tile / 4]
@compute @workgroup_size(16, 8)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  ${prologue}
  let m0 = wid.y * ${TILE}u;
  let n0 = wid.x * ${TILE}u;
${range(8).map((r) => `  var acc${r} = vec4f(0.0);`).join('\n')}
  for (var k0 = kBegin; k0 < kEnd; k0 += ${KBLOCK}u) {
    for (var j = 0u; j < 2u; j++) { // a: block row lid.x, rows lid.y * 8 + 4j .. + 3
      let k = k0 + lid.x;
      let w = lid.y * 2u + j;
      var v = vec4f(0.0);
      for (var c = 0u; c < 4u; c++) { let m = m0 + w * 4u + c; if (m < ${M}u && k < kEnd) { v[c] = ${a}; } }
      ta[lid.x * ${W}u + w] = v;
    }
    for (var i = 0u; i < 2u; i++) { // b: block rows lid.y and lid.y + 8, columns lid.x * 4 .. + 3
      let kb = lid.y + i * 8u;
      let k = k0 + kb;
      var v = vec4f(0.0);
      for (var c = 0u; c < 4u; c++) { let n = n0 + lid.x * 4u + c; if (n < ${N}u && k < kEnd) { v[c] = ${b}; } }
      tb[kb * ${W}u + lid.x] = v;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < ${KBLOCK}u; kk++) {
      let a0 = ta[kk * ${W}u + lid.y * 2u]; let a1 = ta[kk * ${W}u + lid.y * 2u + 1u];
      let bv = tb[kk * ${W}u + lid.x];
${range(8).map((r) => `      acc${r} += ${r < 4 ? 'a0' : 'a1'}.${'xyzw'[r % 4]} * bv;`).join('\n')}
    }
    workgroupBarrier();
  }
${writes}
}
`;
}

const CODE = { tiled: tiledCode, reg8: reg8Code, reg8x4: reg8x4Code };

/** Whether `tiles` can run this in one dispatch: at most 65,535 workgroups on each side. */
export const canTile = ({ B = 1, M, N, S = 1 }) => Math.ceil(N / TILE) <= 65535 && Math.ceil(M / TILE) <= 65535 && B * S <= 65535;

/**
 * A kernel for B products of [M, K] by [K, N], with the node's matmul kernel (default tiled). `a` and `b` are WGSL
 * expressions for the elements at (q: which product, m, k) and (q, k, n), over the inputs `metas` (in0, in1, ...) and any
 * functions in `head`. Output (q, m, n) goes to `at`, where `fits` holds, with `plus` in front of the sum.
 * With S > 1 (split-K) the output is [S, B, M, N], in that order: S partial sums, split sp over K chunk
 * [sp * Kc, min(K, (sp + 1) * Kc)), Kc = ceil(K / S), one workgroup layer per (product, split).
 */
export function tiles(node, { refs, metas, out, B = 1, M, N, K, S = 1, a, b, at, fits, plus = '', head = '' }) {
  const kernel = node.matmul ?? 'tiled';
  if (!(kernel in CODE)) throw new Error(`${node.name} (${node.op}): unknown matmul kernel ${JSON.stringify(kernel)}`);
  if (!canTile({ B, M, N, S })) throw new Error(`${node.name} (${node.op}): too large for one dispatch (${JSON.stringify(out.shape)})`);
  const Kc = Math.ceil(K / S);
  // q: which product; kBegin..kEnd: the K range this workgroup sums (all of K unless split)
  const prologue = S > 1
    ? `let q = wid.z / ${S}u; let sp = wid.z % ${S}u; let kBegin = sp * ${Kc}u; let kEnd = min(${K}u, kBegin + ${Kc}u);`
    : `let q = wid.z; let kBegin = 0u; let kEnd = ${K}u;`;
  const index = S === 1 && at ? at : `${S > 1 ? `(sp * ${B}u + q)` : 'q'} * ${M * N}u + m * ${N}u + n`;
  /** Write one output (m, n): skipped past the matrix's edge. */
  const store = (m, n, value) => `  { let m = ${m}; let n = ${n};
    if (m < ${M}u && n < ${N}u${fits ? ` && ${fits}` : ''}) { let i = ${index}; out[i] = ${plus}${value}; } }`;
  const code = CODE[kernel]({ head: `${bindings(metas, out)}${head && `\n${head}`}`, M, N, prologue, a, b, store });
  return { code, refs, numel: numel(out.shape), workgroups: [Math.ceil(N / TILE), Math.ceil(M / TILE), B * S] };
}

/**
 * out[(B,) M, N] = (bias broadcast to [M,N] +) a[(B,) M, K] @ b[(B,) K, N]. With `split: S` (split-K, lower.js) the
 * node's out is [S, (B,) M, N], partial sums (see `tiles`); a sum adds them.
 */
function matmul(node, metaOf, a, b, bias) {
  const S = node.split ?? 1;
  if (S > 1 && bias) throw new Error(`${node.name} (${node.op}): split-K needs mm or bmm`);
  const shape = S > 1 ? node.out.shape.slice(1) : node.out.shape; // the product's own shape
  const batched = shape.length === 3;
  const [B, M, N] = batched ? shape : [1, ...shape];
  const mat = (shape) => shape.slice(-2), swap = ([r, c]) => [c, r];
  const aShape = mat(metaOf(a.ref).shape), bShape = mat(metaOf(b.ref).shape);
  const K = a.t ? aShape[0] : aShape[1];
  const want = JSON.stringify([[M, K], [K, N]]);
  const have = JSON.stringify([a.t ? swap(aShape) : aShape, b.t ? swap(bShape) : bShape]);
  if (batched && (metaOf(a.ref).shape[0] !== B || metaOf(b.ref).shape[0] !== B)) {
    throw new Error(`${node.name} (${node.op}): batch sizes differ`);
  }
  if (want !== have) throw new Error(`${node.name} (${node.op}): operand shapes ${have} do not give ${JSON.stringify(shape)}`);
  const refs = bias ? [bias.ref, a.ref, b.ref] : [a.ref, b.ref];
  const ia = bias ? 1 : 0;
  return tiles(node, {
    refs, metas: refs.map(metaOf), out: node.out, B, M, N, K, S,
    a: `in${ia}[q * ${M * K}u + ${a.t ? `k * ${M}u + m` : `m * ${K}u + k`}]`,
    b: `in${ia + 1}[q * ${K * N}u + ${b.t ? `n * ${K}u + k` : `k * ${N}u + n`}]`,
    plus: bias ? `in0[${broadcastIndex(node.out.shape, metaOf(bias.ref).shape)}] + ` : '',
  });
}

/** mm(a[M,K], b[K,N]) -> [M,N] */
function mm(node, metaOf) {
  checkKwargs(node);
  const [a, b] = node.args;
  return matmul(node, metaOf, a, b, null);
}

/** addmm(bias, a[M,K], b[K,N]) -> bias + a @ b, bias broadcast to [M,N]. Only beta = alpha = 1. */
function addmm(node, metaOf) {
  checkKwargs(node, ['beta', 'alpha']);
  const [bias, a, b] = node.args;
  const { beta = 1, alpha = 1 } = node.kwargs;
  if (beta !== 1 || alpha !== 1) throw new Error(`${node.name}: addmm with beta=${beta}, alpha=${alpha} is unsupported`);
  return matmul(node, metaOf, a, b, bias);
}

/** bmm(a[B,M,K], b[B,K,N]) -> [B,M,N] */
function bmm(node, metaOf) {
  checkKwargs(node);
  const [a, b] = node.args;
  return matmul(node, metaOf, a, b, null);
}

export const MATRIX = {
  'aten.bmm.default': bmm,
  'aten.mm.default': mm,
  'aten.addmm.default': addmm,
};
