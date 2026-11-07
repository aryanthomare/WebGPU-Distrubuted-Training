// Matrix multiply: one thread per output element (m, n), looping over k. Naive on purpose for the proof of
// concept; tiled shared-memory versions belong to the performance sub-project.
import { broadcastIndex, checkKwargs, kernel, numel } from './wgsl.js';

function matmulBody(M, K, N, aBinding, bBinding) {
  return `  let m = i / ${N}u;
  let n = i % ${N}u;
  var acc = 0.0;
  for (var k = 0u; k < ${K}u; k++) { acc += in${aBinding}[m * ${K}u + k] * in${bBinding}[k * ${N}u + n]; }`;
}

/** mm(a[M,K], b[K,N]) -> [M,N] */
function mm(node, metaOf) {
  checkKwargs(node);
  const [a, b] = node.args;
  const [M, K] = metaOf(a.ref).shape, N = metaOf(b.ref).shape[1];
  const body = `${matmulBody(M, K, N, 0, 1)}\n  out[i] = acc;`;
  return { code: kernel([metaOf(a.ref), metaOf(b.ref)], node.out, body), refs: [a.ref, b.ref], numel: numel(node.out.shape) };
}

/** addmm(bias, a[M,K], b[K,N]) -> bias + a @ b, bias broadcast to [M,N]. Only beta = alpha = 1. */
function addmm(node, metaOf) {
  checkKwargs(node, ['beta', 'alpha']);
  const [bias, a, b] = node.args;
  const { beta = 1, alpha = 1 } = node.kwargs;
  if (beta !== 1 || alpha !== 1) throw new Error(`${node.name}: addmm with beta=${beta}, alpha=${alpha} is unsupported`);
  const [M, K] = metaOf(a.ref).shape, N = metaOf(b.ref).shape[1];
  const biasIndex = broadcastIndex(node.out.shape, metaOf(bias.ref).shape);
  const body = `${matmulBody(M, K, N, 1, 2)}\n  out[i] = in0[${biasIndex}] + acc;`;
  return {
    code: kernel([metaOf(bias.ref), metaOf(a.ref), metaOf(b.ref)], node.out, body),
    refs: [bias.ref, a.ref, b.ref],
    numel: numel(node.out.shape),
  };
}

export const MATRIX = {
  'aten.mm.default': mm,
  'aten.addmm.default': addmm,
};
