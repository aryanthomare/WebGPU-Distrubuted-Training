// Gather/scatter along one dim. Indices are int64 in PyTorch, i32 on the GPU.
import { checkKwargs, coord, kernel, literal, numel, storageType, strides } from './wgsl.js';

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

/**
 * scatter.value(x, dim, index, value): out = x, then out[c with c[dim] = index[c]] = value for every c in index.
 * One thread per output element checks whether any index entry targets it (no write races).
 */
function scatterValue(node, metaOf) {
  checkKwargs(node);
  const [x, dimArg, index, value] = node.args;
  const xMeta = metaOf(x.ref), iMeta = metaOf(index.ref);
  const rank = xMeta.shape.length, dim = norm(dimArg, rank);
  const is = strides(iMeta.shape);
  const others = [...Array(rank).keys()].filter((d) => d !== dim);
  const inRange = others.map((d) => `${coord(node.out.shape, d)} < ${iMeta.shape[d]}u`);
  const pos = [...others.map((d) => `${coord(node.out.shape, d)} * ${is[d]}u`), `j * ${is[dim]}u`].join(' + ');
  const v = literal(Number(typeof value === 'object' ? value.float.replace('inf', 'Infinity') : value), storageType(node.out.dtype));
  const body = `  var r = in0[i];
  if (${inRange.length ? inRange.join(' && ') : 'true'}) {
    for (var j = 0u; j < ${iMeta.shape[dim]}u; j++) {
      if (u32(in1[${pos}]) == ${coord(node.out.shape, dim)}) { r = ${v}; }
    }
  }
  out[i] = r;`;
  return { code: kernel([xMeta, iMeta], node.out, body), refs: [x.ref, index.ref], numel: numel(node.out.shape) };
}

export const INDEXING = {
  'aten.gather.default': gather,
  'aten.scatter.value': scatterValue,
};
