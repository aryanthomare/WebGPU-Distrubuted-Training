// Matrix multiply, tiled: a workgroup of 16x16 threads computes one 64x64 tile of the output, each thread 4x4 of
// it. The inner dimension K is walked in blocks of 16: the threads copy a 64x16 piece of `a` and a 16x64 piece of `b`
// into workgroup memory together, then multiply from there, so each value read from GPU memory is used 64 times.
// An operand marked `t` (lower.js) is stored transposed and read in place, with no copy.
import { bindings, broadcastIndex, checkKwargs, numel } from './wgsl.js';

const TILE = 64, KBLOCK = 16; // 2 * TILE * KBLOCK f32 of workgroup memory = 8 KB (the default limit is 16 KB)
const SIDE = 16, PER = TILE / SIDE; // threads per side of the workgroup; outputs per thread per side (vec4f: 4)

/** out[M,N] = (bias broadcast to [M,N] +) a[M,K] @ b[K,N]. */
function tiled(node, metaOf, a, b, bias) {
  const [M, N] = node.out.shape;
  const aShape = metaOf(a.ref).shape, bShape = metaOf(b.ref).shape;
  const K = a.t ? aShape[0] : aShape[1];
  const want = JSON.stringify([[M, K], [K, N]]);
  const have = JSON.stringify([a.t ? [aShape[1], aShape[0]] : aShape, b.t ? [bShape[1], bShape[0]] : bShape]);
  if (want !== have) throw new Error(`${node.name} (${node.op}): operand shapes ${have} do not give ${JSON.stringify(node.out.shape)}`);
  const refs = bias ? [bias.ref, a.ref, b.ref] : [a.ref, b.ref];
  const ia = bias ? 1 : 0, ib = ia + 1;
  const aAt = a.t ? `k * ${M}u + m` : `m * ${K}u + k`;
  const bAt = b.t ? `n * ${K}u + k` : `k * ${N}u + n`;
  const biasTerm = bias ? `in0[${broadcastIndex(node.out.shape, metaOf(bias.ref).shape)}] + ` : '';
  const code = `${bindings(refs.map(metaOf), node.out)}
var<workgroup> ta: array<f32, ${TILE * KBLOCK}>; // [row in tile][k in block]
var<workgroup> tb: array<f32, ${KBLOCK * TILE}>; // [k in block][column in tile]
@compute @workgroup_size(${SIDE}, ${SIDE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let m0 = wid.y * ${TILE}u;
  let n0 = wid.x * ${TILE}u;
  var acc: array<vec4f, ${PER}>; // this thread's outputs: rows lid.y * ${PER} + j, columns lid.x * ${PER} + c
  for (var k0 = 0u; k0 < ${K}u; k0 += ${KBLOCK}u) {
    for (var j = 0u; j < ${PER}u; j++) { // each thread loads ${PER} values of each piece; past an edge it loads zero
      {
        let r = lid.y * ${PER}u + j;
        let m = m0 + r;
        let k = k0 + lid.x;
        var v = 0.0;
        if (m < ${M}u && k < ${K}u) { v = in${ia}[${aAt}]; }
        ta[r * ${KBLOCK}u + lid.x] = v;
      }
      {
        let c = lid.x * ${PER}u + j;
        let n = n0 + c;
        let k = k0 + lid.y;
        var v = 0.0;
        if (n < ${N}u && k < ${K}u) { v = in${ib}[${bAt}]; }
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
      let m = m0 + lid.y * ${PER}u + j;
      let n = n0 + lid.x * ${PER}u + c;
      if (m < ${M}u && n < ${N}u) {
        let i = m * ${N}u + n;
        out[i] = ${biasTerm}acc[j][c];
      }
    }
  }
}
`;
  return { code, refs, numel: numel(node.out.shape), workgroups: [Math.ceil(N / TILE), Math.ceil(M / TILE)] };
}

/** mm(a[M,K], b[K,N]) -> [M,N] */
function mm(node, metaOf) {
  checkKwargs(node);
  const [a, b] = node.args;
  return tiled(node, metaOf, a, b, null);
}

/** addmm(bias, a[M,K], b[K,N]) -> bias + a @ b, bias broadcast to [M,N]. Only beta = alpha = 1. */
function addmm(node, metaOf) {
  checkKwargs(node, ['beta', 'alpha']);
  const [bias, a, b] = node.args;
  const { beta = 1, alpha = 1 } = node.kwargs;
  if (beta !== 1 || alpha !== 1) throw new Error(`${node.name}: addmm with beta=${beta}, alpha=${alpha} is unsupported`);
  return tiled(node, metaOf, a, b, bias);
}

export const MATRIX = {
  'aten.mm.default': mm,
  'aten.addmm.default': addmm,
};
