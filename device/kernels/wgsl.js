// Shared helpers for generating WGSL with shapes baked in as constants.

export const WORKGROUP = 64;

/** GPU storage type per logical dtype (spec/encoding.md wire rules). */
export function storageType(dtype) {
  if (dtype === 'float32') return 'f32';
  if (dtype === 'int32' || dtype === 'int64') return 'i32';
  if (dtype === 'bool') return 'u32';
  throw new Error(`unsupported dtype on GPU: ${dtype}`);
}

export const numel = (shape) => shape.reduce((a, b) => a * b, 1);

const MAX_GROUPS = 65535; // WebGPU's default maxComputeWorkgroupsPerDimension

/**
 * Workgroups [x, y] for a one-thread-per-element kernel over `n` elements. One row while it fits; past that
 * (4.19M elements) a 2-D grid, whose threads past the end return early (see `kernel`).
 */
export function dispatch(n) {
  const groups = Math.max(1, Math.ceil(n / WORKGROUP));
  if (groups <= MAX_GROUPS) return [groups, 1];
  const x = 32768;
  return [x, Math.ceil(groups / x)];
}

/** Row-major strides. */
export function strides(shape) {
  const s = new Array(shape.length);
  let acc = 1;
  for (let d = shape.length - 1; d >= 0; d--) { s[d] = acc; acc *= shape[d]; }
  return s;
}

/** A WGSL literal of the given storage type. */
export function literal(value, type) {
  if (type === 'f32') {
    // WGSL refuses non-finite constants, so these read the bit patterns from a variable `kernel()` declares
    if (Number.isNaN(value)) return 'bitcast<f32>(nonfinite.z)';
    if (value === Infinity) return 'bitcast<f32>(nonfinite.x)';
    if (value === -Infinity) return 'bitcast<f32>(nonfinite.y)';
    const s = String(value);
    return /[.e]/i.test(s) ? `f32(${s})` : `f32(${s}.0)`;
  }
  if (type === 'i32') return `i32(${Math.trunc(value)})`;
  if (type === 'u32') return `u32(${value ? 1 : 0})`;
  throw new Error(`no literal for ${type}`);
}

/** WGSL: whether the f32 `v` is NaN, as a bit test that no fast-math can fold away. */
export const isNan = (v) => `((bitcast<u32>(${v}) & 0x7fffffffu) > 0x7f800000u)`;

/** Coordinate of output element `i` along dim d of `shape`, as a WGSL expression. */
export function coord(shape, d, i = 'i') {
  const st = strides(shape)[d];
  return `((${i} / ${st}u) % ${shape[d]}u)`;
}

/**
 * Flat index into an operand of shape `inShape`, broadcast against `outShape` (numpy rules, aligned right),
 * for output element `i`. Broadcast dims contribute nothing.
 */
export function broadcastIndex(outShape, inShape, i = 'i') {
  const inStrides = strides(inShape);
  const off = outShape.length - inShape.length;
  const terms = [];
  for (let d = 0; d < outShape.length; d++) {
    const k = d - off;
    if (k < 0 || inShape[k] === 1) continue;
    terms.push(`${coord(outShape, d, i)} * ${inStrides[k]}u`);
  }
  return terms.length ? terms.join(' + ') : '0u';
}

/** Binding declarations: inputs at 0..k-1 (read), output at k (read_write; `out.atomic`: elements written by several threads). */
export function bindings(inputs, out) {
  const lines = inputs.map((m, b) => `@group(0) @binding(${b}) var<storage, read> in${b}: array<${storageType(m.dtype)}>;`);
  const type = storageType(out.dtype);
  lines.push(`@group(0) @binding(${inputs.length}) var<storage, read_write> out: array<${out.atomic ? `atomic<${type}>` : type}>;`);
  return lines.join('\n');
}

/** A complete kernel of `threads` threads, one per output element by default. Thread (x, y) of the `dispatch` grid handles
 * element x + y * row width. */
export function kernel(inputs, out, body, threads = numel(out.shape)) {
  return `${bindings(inputs, out)}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * ${dispatch(threads)[0] * WORKGROUP}u;
  if (i >= ${threads}u) { return; }
  var nonfinite = vec3u(0x7f800000u, 0xff800000u, 0x7fc00000u); // +inf, -inf, NaN bits (see literal)
${body}
}
`;
}

/** Refuse kwargs a generator doesn't implement, so an unhandled option can't silently change the result. */
export function checkKwargs(node, allowed = []) {
  const bad = Object.keys(node.kwargs ?? {}).filter((k) => !allowed.includes(k));
  if (bad.length) throw new Error(`${node.name} (${node.op}): unsupported kwarg(s) ${bad.join(', ')}`);
}
