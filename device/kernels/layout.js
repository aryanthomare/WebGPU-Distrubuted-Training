// Layout ops. Tensors are always packed, so these are plain copies (zero-copy views are parked in docs/future.md).
import { checkKwargs, coord, kernel, numel, strides } from './wgsl.js';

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

export const LAYOUT = {
  'aten.permute.default': permute,
  'aten.view.default': copy,
  'aten.squeeze.dims': copy,
  'aten.unsqueeze.default': copy,
};
