// Elementwise ops with numpy broadcasting. Operands are tensor refs or literal scalars.
import { broadcastIndex, checkKwargs, kernel, literal, numel, storageType } from './wgsl.js';

const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const outType = (node) => storageType(node.out.dtype);
const firstRefType = (node, metaOf) => storageType(metaOf(node.args.find(isRef).ref).dtype);

// op -> { kwargs: allowed kwargs, operands(node), castTo(node, metaOf, k), expr(exprs, node, metaOf) }
const SPECS = {
  'aten.tanh.default': { expr: ([a]) => `tanh(clamp(${a}, -15.0, 15.0))` }, // clamp: some backends overflow exp inside tanh
  'aten.exp.default': { expr: ([a]) => `exp(${a})` },
  'aten.neg.default': { expr: ([a]) => `-(${a})` },
  'aten.mul.Tensor': { expr: ([a, b]) => `(${a}) * (${b})` },
  'aten.sub.Tensor': {
    kwargs: ['alpha'],
    expr: ([a, b], node) => {
      const alpha = node.kwargs.alpha ?? 1;
      return alpha === 1 ? `(${a}) - (${b})` : `(${a}) - ${literal(alpha, outType(node))} * (${b})`;
    },
  },
  'aten.div.Tensor': { expr: ([a, b]) => `(${a}) / (${b})` },
  // select, not max(): max(NaN, 0) may give 0 in WGSL, while torch's relu keeps NaN
  'aten.relu.default': { expr: ([a], node) => `select(${a}, ${literal(0, outType(node))}, (${a}) < ${literal(0, outType(node))})` },
  'aten.le.Scalar': {
    castTo: (node, metaOf) => firstRefType(node, metaOf), // compare in the tensor operand's own type
    expr: ([a, b]) => `select(0u, 1u, (${a}) <= (${b}))`,
  },
  'aten.ne.Scalar': {
    castTo: (node, metaOf) => firstRefType(node, metaOf), // compare in the tensor operand's own type
    expr: ([a, b]) => `select(0u, 1u, (${a}) != (${b}))`,
  },
  'aten.where.self': {
    castTo: (node, metaOf, k) => (k === 0 ? 'u32' : outType(node)),
    expr: ([c, a, b]) => `select(${b}, ${a}, (${c}) != 0u)`,
  },
  'aten._to_copy.default': {
    kwargs: ['dtype'],
    // to bool: test against zero in the source type (a plain u32() cast truncates floats and reinterprets ints)
    castTo: (node, metaOf) => (node.out.dtype === 'bool' ? firstRefType(node, metaOf) : outType(node)),
    expr: ([a], node, metaOf) => (node.out.dtype === 'bool'
      ? `select(0u, 1u, (${a}) != ${literal(0, firstRefType(node, metaOf))})`
      : a),
  },
  'aten.full_like.default': { kwargs: ['dtype'], operands: (node) => [node.args[1]], expr: ([v]) => v },
  'aten.scalar_tensor.default': { kwargs: ['dtype'], operands: (node) => [node.args[0]], expr: ([v]) => v },
};

function generate(node, metaOf) {
  const spec = SPECS[node.op];
  checkKwargs(node, spec.kwargs);
  const operands = spec.operands ? spec.operands(node) : node.args;
  const refs = [], inMetas = [], exprs = [];
  operands.forEach((a, k) => {
    const type = spec.castTo ? spec.castTo(node, metaOf, k) : outType(node);
    if (isRef(a)) {
      const meta = metaOf(a.ref);
      exprs.push(`${type}(in${refs.length}[${broadcastIndex(node.out.shape, meta.shape)}])`);
      refs.push(a.ref);
      inMetas.push(meta);
    } else if (typeof a === 'number' || typeof a === 'boolean') {
      exprs.push(literal(Number(a), type));
    } else if (a && typeof a === 'object' && 'float' in a) {
      exprs.push(literal(Number(a.float.replace('inf', 'Infinity')), type));
    } else {
      throw new Error(`${node.name} (${node.op}): unsupported operand ${JSON.stringify(a)}`);
    }
  });
  const body = `  out[i] = ${spec.expr(exprs, node, metaOf)};`;
  return { code: kernel(inMetas, node.out, body), refs, numel: numel(node.out.shape) };
}

export const ELEMENTWISE = Object.fromEntries(Object.keys(SPECS).map((op) => [op, generate]));
