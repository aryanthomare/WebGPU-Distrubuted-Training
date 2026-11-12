// Matrix multiply: a workgroup computes one 64x64 tile of the output. The inner dimension K is walked in blocks of
// 16: the threads copy a 64x16 piece of `a` and a 16x64 piece of `b` into workgroup memory together, then multiply
// from there, so each value read from GPU memory is used 64 times. Two kernels (the node's `matmul`, set by the
// runtime per shape, autotune.js): `tiled` (16x16 threads, 4x4 outputs each; the default) and `reg8` (8x8 threads,
// 8x8 outputs each, reading workgroup memory as vec4: faster on some shapes and devices, slower on others).
// An operand marked `t` (lower.js) is stored transposed and read in place, with no copy. bmm runs one grid of tiles
// per batch entry (workgroup_id.z).
import { bindings, broadcastIndex, checkKwargs, numel } from './wgsl.js';

const TILE = 64, KBLOCK = 16; // 2 * TILE * KBLOCK f32 of workgroup memory = 8 KB (the default limit is 16 KB)
const SIDE = 16, PER = TILE / SIDE; // tiled: threads per side of the workgroup; outputs per thread per side (vec4f: 4)
const range = (n) => Array.from({ length: n }, (_, i) => i);

/** tiled: 16x16 threads, each 4x4 outputs (one vec4 accumulator per row). */
function tiledCode({ head, M, N, prologue, ia, ib, aAt, bAt, store }) {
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
        if (m < ${M}u && k < kEnd) { v = in${ia}[${aAt}]; }
        ta[r * ${KBLOCK}u + lid.x] = v;
      }
      {
        let c = lid.x * ${PER}u + j;
        let n = n0 + c;
        let k = k0 + lid.y;
        var v = 0.0;
        if (n < ${N}u && k < kEnd) { v = in${ib}[${bAt}]; }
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
function reg8Code({ head, M, N, prologue, ia, ib, aAt, bAt, store }) {
  const W = TILE / 4; // vec4s per k row of a piece
  const acc = range(8).flatMap((r) => range(2).map((h) => `acc${r}_${h}`));
  const inner = `    for (var kk = 0u; kk < ${KBLOCK}u; kk++) {
      let a0 = ta[kk * ${W}u + lid.y * 2u]; let a1 = ta[kk * ${W}u + lid.y * 2u + 1u];
      let b0 = tb[kk * ${W}u + lid.x * 2u]; let b1 = tb[kk * ${W}u + lid.x * 2u + 1u];
${range(8).map((r) => { const a = `${r < 4 ? 'a0' : 'a1'}.${'xyzw'[r % 4]}`; return `      acc${r}_0 += ${a} * b0; acc${r}_1 += ${a} * b1;`; }).join('\n')}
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
        for (var c = 0u; c < 4u; c++) { let m = m0 + w4 + c; if (m < ${M}u && k < kEnd) { v[c] = in${ia}[${aAt}]; } }
        ta[idx] = v;
      }
      {
        var v = vec4f(0.0);
        for (var c = 0u; c < 4u; c++) { let n = n0 + w4 + c; if (n < ${N}u && k < kEnd) { v[c] = in${ib}[${bAt}]; } }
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

const CODE = { tiled: tiledCode, reg8: reg8Code };

/**
 * out[(B,) M, N] = (bias broadcast to [M,N] +) a[(B,) M, K] @ b[(B,) K, N], with the node's kernel (default tiled).
 * With `split: S` (split-K, lower.js) the node's out is [S, (B,) M, N]: S partial sums, split sp over K chunk
 * [sp * Kc, min(K, (sp + 1) * Kc)), Kc = ceil(K / S), one workgroup layer per (batch, split); a sum adds them.
 */
function matmul(node, metaOf, a, b, bias) {
  const kernel = node.matmul ?? 'tiled';
  if (!(kernel in CODE)) throw new Error(`${node.name} (${node.op}): unknown matmul kernel ${JSON.stringify(kernel)}`);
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
  const ia = bias ? 1 : 0, ib = ia + 1;
  const aAt = `q * ${M * K}u + ${a.t ? `k * ${M}u + m` : `m * ${K}u + k`}`;
  const bAt = `q * ${K * N}u + ${b.t ? `n * ${K}u + k` : `k * ${N}u + n`}`;
  const biasTerm = bias ? `in0[${broadcastIndex(node.out.shape, metaOf(bias.ref).shape)}] + ` : '';
  const Kc = Math.ceil(K / S);
  // q: batch entry; kBegin..kEnd: the K range this workgroup sums (all of K unless split)
  const prologue = S > 1
    ? `let q = wid.z / ${S}u; let sp = wid.z % ${S}u; let kBegin = sp * ${Kc}u; let kEnd = min(${K}u, kBegin + ${Kc}u);`
    : `let q = wid.z; let kBegin = 0u; let kEnd = ${K}u;`;
  const entry = S > 1 ? `(sp * ${B}u + q)` : 'q'; // which [M, N] matrix of the output
  /** Write one output (m, n): skipped past the matrix's edge. */
  const store = (m, n, value) => `  { let m = ${m}; let n = ${n};
    if (m < ${M}u && n < ${N}u) { let i = ${entry} * ${M * N}u + m * ${N}u + n; out[i] = ${biasTerm}${value}; } }`;
  const code = CODE[kernel]({ head: bindings(refs.map(metaOf), node.out), M, N, prologue, ia, ib, aAt, bAt, store });
  if (Math.ceil(N / TILE) > 65535 || Math.ceil(M / TILE) > 65535 || B * S > 65535) {
    throw new Error(`${node.name} (${node.op}): too large for one dispatch (${JSON.stringify(node.out.shape)})`);
  }
  return { code, refs, numel: numel(node.out.shape), workgroups: [Math.ceil(N / TILE), Math.ceil(M / TILE), B * S] };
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
