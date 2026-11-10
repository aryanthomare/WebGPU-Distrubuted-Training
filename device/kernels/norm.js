// Layer norm: native_layer_norm(x, normalized_shape, weight, bias, eps) -> [y, mean, rstd] over the last dims.
import { checkKwargs, kernel, numel } from './wgsl.js';

/** The WGSL that computes `mean` and `rstd` of row `r` (biased variance, two passes). */
function stats(N, eps) {
  return `  var mean = 0.0;
  for (var j = 0u; j < ${N}u; j++) { mean += in0[r * ${N}u + j]; }
  mean = mean / f32(${N});
  var sq = 0.0;
  for (var j = 0u; j < ${N}u; j++) { let d = in0[r * ${N}u + j] - mean; sq += d * d; }
  let rstd = 1.0 / sqrt(sq / f32(${N}) + ${Number(eps).toExponential()});`;
}

function layerNorm(node, metaOf) {
  checkKwargs(node);
  const [x, normalized, w, b, eps] = node.args;
  const xMeta = metaOf(x.ref);
  const N = numel(normalized);
  const [yOut, meanOut, rstdOut] = node.outs;
  const parts = [];
  const rowPart = (o, k, value) => parts.push({ code: kernel([xMeta], o, `  let r = i;\n${stats(N, eps)}\n  out[i] = ${value};`),
    refs: [x.ref], numel: numel(o.shape), out: k });
  if (meanOut) rowPart(meanOut, 1, 'mean');
  if (rstdOut) rowPart(rstdOut, 2, 'rstd');
  if (yOut) {
    const refs = [x.ref];
    const at = (ref) => { refs.push(ref); return refs.length - 1; };
    const wi = w ? at(w.ref) : -1, bi = b ? at(b.ref) : -1;
    // reuse the node's own mean and rstd when it writes both (they run first); otherwise compute them per element
    const reuse = meanOut && rstdOut;
    const mi = reuse ? at(meanOut.name) : -1, ri = reuse ? at(rstdOut.name) : -1;
    const head = reuse ? `  let r = i / ${N}u;\n  let mean = in${mi}[r];\n  let rstd = in${ri}[r];` : `  let r = i / ${N}u;\n${stats(N, eps)}`;
    let value = '(in0[i] - mean) * rstd';
    if (wi >= 0) value = `${value} * in${wi}[i % ${N}u]`;
    if (bi >= 0) value = `${value} + in${bi}[i % ${N}u]`;
    const metas = refs.map((ref, k) => (k === mi ? meanOut : k === ri ? rstdOut : metaOf(ref)));
    parts.push({ code: kernel(metas, yOut, `${head}\n  out[i] = ${value};`), refs, numel: numel(yOut.shape), out: 0 });
  }
  return parts;
}

export const NORM = { 'aten.native_layer_norm.default': layerNorm };
