// Reductions: one thread per output element, looping over the reduced elements with baked bounds.
import { checkKwargs, coord, kernel, numel, storageType, strides } from './wgsl.js';

const norm = (d, rank) => (d < 0 ? d + rank : d);

/** sum(x, dims, keepdim=false). dims == [] means every dim. bool input counts trues (int64 output). */
function sum(node, metaOf) {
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
  var acc = ${acc}(0);
${open}
${'  '.repeat(dims.length + 1)}acc += ${acc}(in0[${off}]);
${close}
  out[i] = acc;`;
  return { code: kernel([inMeta], node.out, body), refs: [x.ref], numel: numel(node.out.shape) };
}

/** _log_softmax(x, dim, half_to_float): x - max - log(sum(exp(x - max))) along dim. */
function logSoftmax(node, metaOf) {
  checkKwargs(node);
  const [x, dimArg, halfToFloat = false] = node.args;
  if (halfToFloat) throw new Error(`${node.name}: half_to_float=true is unsupported`);
  const inMeta = metaOf(x.ref);
  const dim = norm(dimArg, inMeta.shape.length);
  const s = strides(inMeta.shape)[dim], len = inMeta.shape[dim];
  const body = `  let base = i - ${coord(inMeta.shape, dim)} * ${s}u;
  var m = in0[base];
  for (var j = 1u; j < ${len}u; j++) { m = max(m, in0[base + j * ${s}u]); }
  var total = 0.0;
  for (var j = 0u; j < ${len}u; j++) { total += exp(in0[base + j * ${s}u] - m); }
  out[i] = in0[i] - m - log(total);`;
  return { code: kernel([inMeta], node.out, body), refs: [x.ref], numel: numel(node.out.shape) };
}

export const REDUCE = {
  'aten.sum.dim_IntList': sum,
  'aten._log_softmax.default': logSoftmax,
};
