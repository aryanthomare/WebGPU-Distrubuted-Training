// Layout ops. Tensors are always packed, so these are plain copies (zero-copy views are parked in docs/future.md).
import { broadcastIndex, checkKwargs, coord, kernel, numel, strides } from './wgsl.js';

/** permute(x, dims): out[..., c_d, ...] = x[... at position dims[d] ...]. */
function permute(node, metaOf) {
  checkKwargs(node);
  const [x, dims] = node.args;
  const inMeta = metaOf(x.ref);
  const inStrides = strides(inMeta.shape);
  const terms = dims.map((src, d) => `${coord(node.out.shape, d)} * ${inStrides[src]}u`);
  const index = terms.length ? terms.join(' + ') : '0u';
  return { code: kernel([inMeta], node.out, `  out[i] = in0[${index}];`), refs: [x.ref], numel: numel(node.out.shape) };
}

/** view / squeeze / unsqueeze: same elements in the same order, new shape. */
function copy(node, metaOf) {
  checkKwargs(node);
  const x = node.args[0];
  return { code: kernel([metaOf(x.ref)], node.out, '  out[i] = in0[i];'), refs: [x.ref], numel: numel(node.out.shape) };
}

/** expand(x, sizes): broadcast x to the output shape (numpy rules). */
function expand(node, metaOf) {
  checkKwargs(node, ['implicit']);
  const x = node.args[0], inMeta = metaOf(x.ref);
  return { code: kernel([inMeta], node.out, `  out[i] = in0[${broadcastIndex(node.out.shape, inMeta.shape)}];`), refs: [x.ref], numel: numel(node.out.shape) };
}

/** Flat index into `inShape` for output element i, with dim `dim`'s coordinate replaced by `dimExpr`. */
function indexWith(outShape, inShape, dim, dimExpr) {
  const st = strides(inShape);
  return outShape.map((_, d) => `${d === dim ? `(${dimExpr})` : coord(outShape, d)} * ${st[d]}u`).join(' + ') || '0u';
}

/** slice.Tensor(x, dim=0, start=None, end=None, step=1): out coordinate c along dim reads x at start + c * step. */
function slice(node, metaOf) {
  checkKwargs(node);
  const [x, dimArg = 0, startArg = null, , step = 1] = node.args;
  const inMeta = metaOf(x.ref), rank = inMeta.shape.length;
  const dim = dimArg < 0 ? dimArg + rank : dimArg, size = inMeta.shape[dim];
  let start = startArg ?? 0;
  if (start < 0) start += size;
  start = Math.min(Math.max(start, 0), size);
  const at = `${start}u + ${coord(node.out.shape, dim)} * ${step}u`;
  return { code: kernel([inMeta], node.out, `  out[i] = in0[${indexWith(node.out.shape, inMeta.shape, dim, at)}];`), refs: [x.ref], numel: numel(node.out.shape) };
}

/** slice_scatter(x, src, dim=0, start=None, end=None, step=1): x, with src written over x[..., start:end:step, ...]. */
function sliceScatter(node, metaOf) {
  checkKwargs(node);
  const [x, src, dimArg = 0, startArg = null, , step = 1] = node.args;
  const inMeta = metaOf(x.ref), srcMeta = metaOf(src.ref), rank = inMeta.shape.length;
  const dim = dimArg < 0 ? dimArg + rank : dimArg, size = inMeta.shape[dim];
  let start = startArg ?? 0;
  if (start < 0) start += size;
  start = Math.min(Math.max(start, 0), size);
  const c = coord(node.out.shape, dim), n = srcMeta.shape[dim];
  // src covers coordinates start, start + step, ... (n of them), so end needs no separate check
  const body = `  let c = ${c};
  let k = (c - ${start}u) / ${step}u;
  if (c >= ${start}u && (c - ${start}u) % ${step}u == 0u && k < ${n}u) {
    out[i] = in1[${indexWith(node.out.shape, srcMeta.shape, dim, 'k')}];
  } else {
    out[i] = in0[i];
  }`;
  return { code: kernel([inMeta, srcMeta], node.out, body), refs: [x.ref, src.ref], numel: numel(node.out.shape) };
}

/** cat(tensors, dim=0): each output element comes from the input whose range along dim holds its coordinate. */
function cat(node, metaOf) {
  checkKwargs(node);
  const [tensors, dimArg = 0] = node.args;
  if (tensors.length > 7) throw new Error(`${node.name} (${node.op}): at most 7 inputs (a kernel has 8 storage buffers), got ${tensors.length}`);
  const metas = tensors.map((t) => metaOf(t.ref));
  const rank = node.out.shape.length, dim = dimArg < 0 ? dimArg + rank : dimArg;
  const c = coord(node.out.shape, dim);
  let off = 0;
  const branches = metas.map((m, k) => {
    const idx = indexWith(node.out.shape, m.shape, dim, `${c} - ${off}u`);
    const line = `${k ? ' else ' : '  '}if (${c} < ${off + m.shape[dim]}u) { out[i] = in${k}[${idx}]; }`;
    off += m.shape[dim];
    return line;
  });
  return { code: kernel(metas, node.out, branches.join('')), refs: tensors.map((t) => t.ref), numel: numel(node.out.shape) };
}

export const LAYOUT = {
  'aten.expand.default': expand,
  'aten.slice.Tensor': slice,
  'aten.slice_scatter.default': sliceScatter,
  'aten.cat.default': cat,
  'aten.permute.default': permute,
  'aten.view.default': copy,
  'aten.squeeze.dims': copy,
  'aten.unsqueeze.default': copy,
};
