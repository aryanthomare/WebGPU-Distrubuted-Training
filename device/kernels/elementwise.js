// Elementwise ops with numpy broadcasting. Operands are tensor refs or literal scalars.
import { broadcastIndex, kernel, literal, numel, storageType } from './wgsl.js';

const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;

// op -> { operands(node): args used as operands, castTo(node, metaOf, k): WGSL type operand k is cast to, expr(ops) }
const outType = (node) => storageType(node.out.dtype);
const SPECS = {
  'aten.tanh.default': { expr: ([a]) => `tanh(clamp(${a}, -15.0, 15.0))` }, // clamp: some backends overflow exp inside tanh
  'aten.exp.default': { expr: ([a]) => `exp(${a})` },
  'aten.neg.default': { expr: ([a]) => `-(${a})` },
  'aten.mul.Tensor': { expr: ([a, b]) => `(${a}) * (${b})` },
  'aten.sub.Tensor': { expr: ([a, b]) => `(${a}) - (${b})` },
  'aten.div.Tensor': { expr: ([a, b]) => `(${a}) / (${b})` },
  'aten.ne.Scalar': {
    // compare in the tensor operand's own type
    castTo: (node, metaOf) => storageType(metaOf(node.args.find(isRef).ref).dtype),
    expr: ([a, b]) => `select(0u, 1u, (${a}) != (${b}))`,
  },
  'aten.where.self': {
    castTo: (node, metaOf, k) => (k === 0 ? 'u32' : outType(node)),
    expr: ([c, a, b]) => `select(${b}, ${a}, (${c}) != 0u)`,
  },
  'aten._to_copy.default': { expr: ([a]) => a },
  'aten.full_like.default': { operands: (node) => [node.args[1]], expr: ([v]) => v },
  'aten.scalar_tensor.default': { operands: (node) => [node.args[0]], expr: ([v]) => v },
};

function generate(node, metaOf) {
  const spec = SPECS[node.op];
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
  return { code: kernel(inMetas, node.out, `  out[i] = ${spec.expr(exprs)};`), refs, numel: numel(node.out.shape) };
}

export const ELEMENTWISE = Object.fromEntries(Object.keys(SPECS).map((op) => [op, generate]));
