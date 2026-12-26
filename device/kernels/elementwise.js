// Elementwise ops with numpy broadcasting. Operands are tensor refs, literal scalars, or `{ fused: node }`: another
// element-wise node of the same shape computed inside this kernel (lower.js), with no buffer in between.
import { broadcastIndex, checkKwargs, isNan, kernel, literal, numel, storageType } from './wgsl.js';

const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const outType = (node) => storageType(node.out.dtype);
// storage type of the first tensor operand (a ref or a fused node)
function firstRefType(node, metaOf) {
  const a = node.args.find((x) => isRef(x) || x?.fused);
  return storageType(a.fused ? a.fused.out.dtype : metaOf(a.ref).dtype);
}

// WGSL has no erf or log1p; these helpers are added to the kernels that use them
const ERF = `fn erf_(x: f32) -> f32 {
  let a = abs(x);
  if (a < 0.5) { // Taylor series: accurate where the rational form below loses relative precision
    let x2 = x * x;
    return x * (1.1283791671 + x2 * (-0.3761263890 + x2 * (0.1128379167 + x2 * (-0.0268661706 + x2 * 0.0052239776))));
  }
  let t = 1.0 / (1.0 + 0.3275911 * a); // Abramowitz-Stegun 7.1.26, max error 1.5e-7
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return sign(x) * y;
}`;
const LOG1P = `fn log1p_(x: f32) -> f32 {
  if (abs(x) < 0.1) { // series: GPU log() is too coarse just above 1 (log1p(1e-7) came out 60% high)
    return x * (1.0 - x * (0.5 - x * (0.33333333 - x * (0.25 - x * (0.2 - x * (0.16666667 - x * (0.14285714 - x * 0.125)))))));
  }
  return log(1.0 + x);
}`;
const EXPM1 = `fn expm1_(x: f32) -> f32 {
  if (abs(x) < 0.1) { return x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0)))); } // exp(x) - 1 would cancel
  return exp(x) - 1.0;
}`;
// sin(x + quarter * pi / 2): x minus the nearest multiple of pi / 2 (in three parts, so little is lost), then Cephes'
// polynomials for sin and cos on [-pi/4, pi/4]. shortcut: loses accuracy beyond |x| ~ 8,000, needs a longer reduction then
const SIN = `fn sin_(x: f32, quarter: i32) -> f32 {
  let k = round(x * 0.636619772);
  let r = ((x - k * 1.5703125) - k * 4.837512969970703e-4) - k * 7.54978995489188e-8;
  let z = r * r;
  let s = r + r * z * (-0.16666654611 + z * (8.3321608736e-3 + z * -1.9515295891e-4));
  let c = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5));
  let q = (i32(k) + quarter) & 3;
  let v = select(s, c, (q & 1) == 1);
  return select(v, -v, q >= 2);
}`;
// pow(x, e) for any x: WGSL's pow is undefined below zero. A negative x needs a whole e, whose parity gives the sign
const POW = `fn pow_(x: f32, e: f32, whole: bool, odd: bool) -> f32 {
  var special = vec2u(0x7fc00000u, 0x7f800000u); // NaN, +inf
  if (x == 0.0) { return select(0.0, bitcast<f32>(special.y), e < 0.0); }
  if (x < 0.0 && !whole) { return bitcast<f32>(special.x); }
  let r = pow(abs(x), e);
  return select(r, -r, x < 0.0 && odd);
}`;
// Dropout masks (spec/ir.md, op wgdt.dropout_mask.default): Threefry2x32-20, 8 masks per call, one byte each.
// Arrays are var (function memory), never dynamically indexed let values, to stay on the plainest WGSL path.
const THREEFRY = `fn threefry_(k0: u32, k1: u32, c0: u32, c1: u32) -> vec2u {
  var ks = array<u32, 3>(k0, k1, k0 ^ k1 ^ 0x1BD11BDAu);
  var rot = array<u32, 8>(13u, 15u, 26u, 6u, 17u, 29u, 16u, 24u);
  var x0 = c0 + ks[0];
  var x1 = c1 + ks[1];
  for (var r = 0u; r < 20u; r++) {
    x0 += x1;
    let s = rot[r % 8u];
    x1 = ((x1 << s) | (x1 >> (32u - s))) ^ x0;
    if (r % 4u == 3u) {
      let j = (r + 1u) / 4u;
      x0 += ks[j % 3u];
      x1 += ks[(j + 1u) % 3u] + j;
    }
  }
  return vec2u(x0, x1);
}
fn dropmask_(seed: u32, stream: u32, ctr: u32, e: u32, t: u32, scale: f32) -> f32 { // ctr: the step counter (no built-in's name)
  let w = threefry_(seed, stream, ctr, e / 8u);
  let b = e % 8u;
  let byte = (select(w.y, w.x, b < 4u) >> ((b % 4u) * 8u)) & 0xffu;
  return select(0.0, scale, byte >= t);
}`;
/** The type a tensor and a number are compared in: an integer against a fraction in f32, a bool against a number as i32. */
function numberType(node, metaOf) {
  const type = firstRefType(node, metaOf), v = node.args[1];
  if (type === 'f32' || (typeof v !== 'boolean' && !Number.isInteger(v))) return 'f32';
  return type === 'u32' ? 'i32' : type;
}
const cmp = (sym) => ({ castTo: numberType, expr: ([a, b]) => `select(0u, 1u, (${a}) ${sym} (${b}))` });
/** The type two tensors are compared in: f32 as soon as one is a float. */
const commonType = (node, metaOf) => (node.args.some((a) => (a.fused ? a.fused.out : metaOf(a.ref)).dtype === 'float32') ? 'f32' : firstRefType(node, metaOf));
/** minimum / maximum: `a` when it wins or is NaN, else `b` (so a NaN on either side stays). */
const pick = (sym) => ({ expr: ([a, b], node) => `select(${b}, ${a}, (${a}) ${sym} (${b})${outType(node) === 'f32' ? ` || ${isNan(a)}` : ''})` });
const whole = (value) => (typeof value === 'number' && Number.isInteger(value) && Math.abs(value) <= 4);
// clamp-style bounds through select, so a NaN input stays NaN (WGSL min/max may drop it)
const lower = (x, lo) => `select(${x}, ${lo}, (${x}) < (${lo}))`;
const upper = (x, hi) => `select(${x}, ${hi}, (${x}) > (${hi}))`;

// op -> { kwargs: allowed kwargs, operands(node), castTo(node, metaOf, k), expr(exprs, node, metaOf), helpers }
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
  'aten.div.Scalar': { expr: ([a, b]) => `(${a}) / (${b})` },
  'aten.add.Tensor': {
    kwargs: ['alpha'],
    expr: ([a, b], node) => {
      const alpha = node.kwargs.alpha ?? 1;
      return alpha === 1 ? `(${a}) + (${b})` : `(${a}) + ${literal(alpha, outType(node))} * (${b})`;
    },
  },
  'aten.gt.Scalar': cmp('>'),
  'aten.eq.Scalar': cmp('=='),
  'aten.add.Scalar': {
    kwargs: ['alpha'],
    expr: ([a, b], node) => {
      const alpha = node.kwargs.alpha ?? 1;
      return alpha === 1 ? `(${a}) + (${b})` : `(${a}) + ${literal(alpha, outType(node))} * (${b})`;
    },
  },
  'aten.mul.Scalar': { expr: ([a, b]) => `(${a}) * (${b})` },
  'aten.bitwise_and.Tensor': { expr: ([a, b]) => `(${a}) & (${b})` },
  'aten.bitwise_not.default': { expr: ([a], node) => (node.out.dtype === 'bool' ? `1u - (${a})` : `~(${a})`) },
  // truthiness tested in f32: exact for zero, and NaN counts as true, as in torch
  'aten.logical_and.default': { castTo: () => 'f32', expr: ([a, b]) => `select(0u, 1u, ((${a}) != 0.0) && ((${b}) != 0.0))` },
  'aten.logical_not.default': { castTo: () => 'f32', expr: ([a]) => `select(0u, 1u, (${a}) == 0.0)` },
  'aten.sqrt.default': { expr: ([a]) => `sqrt(${a})` },
  // pow(scalar base, tensor exponent): Adam's bias correction. WGSL's pow needs a positive base
  'aten.pow.Scalar': {
    expr: ([base, e], node) => {
      if (!(typeof node.args[0] === 'number' && node.args[0] > 0)) throw new Error(`${node.name} (${node.op}): base must be a positive number`);
      return `pow(${base}, ${e})`;
    },
  },
  'aten.pow.Tensor_Scalar': {
    helpers: [POW],
    expr: ([a, e], node) => {
      const n = node.args[1], T = outType(node), one = literal(1, T);
      if (whole(n) && (n >= 0 || T === 'f32')) { // small whole powers by multiplication: exact for negative values
        if (n === 0) return `select(${one}, ${one}, (${a}) == (${a}))`; // 1, still reading x: its buffer is bound
        const product = Array(Math.abs(n)).fill(`(${a})`).join(' * ');
        return n < 0 ? `${one} / (${product})` : product;
      }
      if (T !== 'f32' || typeof n !== 'number') throw new Error(`${node.name} (${node.op}): exponent ${JSON.stringify(n)} is not supported`);
      return `pow_(${a}, ${e}, ${Number.isInteger(n)}, ${Math.abs(n % 2) === 1})`;
    },
  },
  'aten.abs.default': { expr: ([a]) => `abs(${a})` },
  'aten.sign.default': { expr: ([a]) => `sign(${a})` },
  // WGSL leaves log outside x > 0 undefined; torch gives -inf at 0 and NaN below
  'aten.log.default': { expr: ([a]) => `select(select(log(${a}), ${literal(NaN, 'f32')}, (${a}) < 0.0), ${literal(-Infinity, 'f32')}, (${a}) == 0.0)` },
  'aten.reciprocal.default': { expr: ([a]) => `1.0 / (${a})` },
  'aten.expm1.default': { helpers: [EXPM1], expr: ([a]) => `expm1_(${a})` },
  'aten.sin.default': { helpers: [SIN], expr: ([a]) => `sin_(${a}, 0)` },
  'aten.cos.default': { helpers: [SIN], expr: ([a]) => `sin_(${a}, 1)` },
  'aten.fmod.Scalar': { expr: ([a, b]) => `(${a}) % (${b})` },
  'aten.minimum.default': pick('<'),
  'aten.maximum.default': pick('>'),
  'aten.eq.Tensor': { // NaN is equal to nothing, tested by its bits (fast-math may fold x == x to true)
    castTo: commonType,
    expr: ([a, b], node, metaOf) => `select(0u, 1u, (${a}) == (${b})${commonType(node, metaOf) === 'f32' ? ` && !${isNan(a)}` : ''})`,
  },
  'aten.ne.Tensor': {
    castTo: commonType,
    expr: ([a, b], node, metaOf) => `select(0u, 1u, (${a}) != (${b})${commonType(node, metaOf) === 'f32' ? ` || ${isNan(a)}` : ''})`,
  },
  'aten.clone.default': { expr: ([a]) => a },
  'aten.alias.default': { expr: ([a]) => a },
  'aten.full.default': { kwargs: ['dtype'], operands: (node) => [node.args[1]], expr: ([v]) => v },
  'aten.ge.Scalar': cmp('>='),
  'aten.lt.Scalar': cmp('<'),
  'aten.ge.Tensor': { ...cmp('>='), castTo: commonType },
  'aten.gt.Tensor': { ...cmp('>'), castTo: commonType },
  'aten.le.Tensor': { ...cmp('<='), castTo: commonType },
  'aten.lt.Tensor': { ...cmp('<'), castTo: commonType },
  'aten.bitwise_or.Tensor': { expr: ([a, b]) => `(${a}) | (${b})` },
  'aten.clamp.default': {
    operands: (node) => node.args.filter((a) => a !== null && a !== undefined),
    expr: ([x, ...bounds], node) => {
      const [, lo = null, hi = null] = node.args;
      let r = x, k = 0;
      if (lo !== null) r = lower(r, bounds[k++]);
      if (hi !== null) r = upper(r, bounds[k++]);
      return r;
    },
  },
  'aten.hardtanh.default': { expr: ([x, lo = '-1.0', hi = '1.0']) => upper(lower(x, lo), hi) },
  'aten.sigmoid.default': { expr: ([a]) => `1.0 / (1.0 + exp(-(${a})))` },
  'aten.leaky_relu.default': { expr: ([a, slope = '0.01']) => `select(${a}, (${a}) * (${slope}), (${a}) < 0.0)` },
  // torch: x > 0 ? scale * x : scale * alpha * (exp(x * input_scale) - 1)
  'aten.elu.default': {
    expr: ([a, alpha = '1.0', scale = '1.0', inScale = '1.0']) =>
      `(${scale}) * select((${alpha}) * (exp((${a}) * (${inScale})) - 1.0), ${a}, (${a}) > 0.0)`,
  },
  'aten.gelu.default': {
    kwargs: ['approximate'],
    helpers: [ERF],
    expr: ([a], node) => {
      const approx = node.kwargs.approximate ?? 'none';
      if (approx === 'tanh') return `0.5 * (${a}) * (1.0 + tanh(clamp(0.7978845608 * ((${a}) + 0.044715 * (${a}) * (${a}) * (${a})), -15.0, 15.0)))`;
      if (approx !== 'none') throw new Error(`${node.name} (${node.op}): approximate=${approx} is not supported`);
      return `0.5 * (${a}) * (1.0 + erf_((${a}) * 0.7071067812))`;
    },
  },
  'aten.erf.default': { helpers: [ERF], expr: ([a]) => `erf_(${a})` },
  'aten.log1p.default': { helpers: [LOG1P], expr: ([a]) => `log1p_(${a})` },
  // select, not max(): max(NaN, 0) may give 0 in WGSL, while torch's relu keeps NaN
  'aten.relu.default': { expr: ([a], node) => `select(${a}, ${literal(0, outType(node))}, (${a}) < ${literal(0, outType(node))})` },
  'aten.le.Scalar': cmp('<='),
  'aten.ne.Scalar': cmp('!='),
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
  // args: seed, step (int32 scalars, used as their u32 bits: WGSL's u32(i32) keeps the bits), shape, p, stream, t, scale
  'wgdt.dropout_mask.default': {
    operands: (node) => node.args.slice(0, 2),
    castTo: () => 'u32',
    helpers: [THREEFRY],
    expr: ([seed, step], node) => {
      const [, , , , stream, t, scale] = node.args;
      return `dropmask_(${seed}, ${stream >>> 0}u, ${step}, i, ${t}u, ${literal(scale, 'f32')})`;
    },
  },
};

function generate(node, metaOf) {
  const refs = [], inMetas = [], lets = [], helpers = new Set();
  const binding = (ref) => { // one binding per distinct input buffer
    if (!refs.includes(ref)) { refs.push(ref); inMetas.push(metaOf(ref)); }
    return refs.indexOf(ref);
  };
  /** The WGSL expression for `n`'s value at output element i (in n's own storage type). */
  const build = (n) => {
    const spec = SPECS[n.op];
    checkKwargs(n, spec.kwargs);
    for (const h of spec.helpers ?? []) helpers.add(h);
    const operands = spec.operands ? spec.operands(n) : n.args;
    const exprs = operands.map((a, k) => {
      const type = spec.castTo ? spec.castTo(n, metaOf, k) : outType(n);
      if (isRef(a)) return `${type}(in${binding(a.ref)}[${broadcastIndex(n.out.shape, metaOf(a.ref).shape)}])`;
      if (a?.fused) { // a `let`, so an expression that uses its operand several times computes it once
        const value = build(a.fused), name = `v${lets.length}`;
        lets.push(`  let ${name} = ${value};`);
        return `${type}(${name})`;
      }
      if (typeof a === 'number' || typeof a === 'boolean') return literal(Number(a), type);
      if (a && typeof a === 'object' && 'float' in a) return literal(Number(a.float.replace('inf', 'Infinity')), type);
      throw new Error(`${n.name} (${n.op}): unsupported operand ${JSON.stringify(a)}`);
    });
    return spec.expr(exprs, n, metaOf);
  };
  const result = build(node);
  const body = [...lets, `  out[i] = ${result};`].join('\n');
  return { code: [...helpers, kernel(inMetas, node.out, body)].join('\n'), refs, numel: numel(node.out.shape) };
}

export const ELEMENTWISE = Object.fromEntries(Object.keys(SPECS).map((op) => [op, generate]));
