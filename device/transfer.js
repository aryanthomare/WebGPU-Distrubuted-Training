// Float16 transfers on the GPU (spec/encoding.md, "Float16"): float16 weights -> float32 (exact), and a round's change
// (trained - start) -> float16 bits with a per-tensor power-of-two scale. u32/i32 arithmetic on bit patterns only:
// pack2x16float's rounding isn't the same on every GPU, and no optional WebGPU feature (shader-f16) is used.
// The rounding is host/transfer.py f16_bits step for step; fixtures/transfer/f16_vectors.json holds both to it.
import { WORKGROUP, dispatch } from './kernels/wgsl.js';

const NON_FINITE = 0x7f800000; // |x| bits at or above this are infinity or NaN; the max kernel marks them 0xFFFFFFFF
const BYTES = 4;

// float16 bits -> float32 bits: normal values re-bias the exponent; subnormals (f * 2^-24) are normal in float32.
// `planes`: src holds 2 byte planes (spec/encoding.md, "Byte shuffle"): value i's bytes are byte i and byte n + i.
const decodeCode = (planes) => `
struct P { n: u32, row: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

fn f32Bits(h: u32) -> u32 {
  let sign = (h & 0x8000u) << 16u;
  let e = (h >> 10u) & 31u;
  let f = h & 1023u;
  if (e == 0u) {
    if (f == 0u) { return sign; }
    let lead = firstLeadingBit(f); // f = 2^lead + rest, lead in 0..9
    return sign | ((lead + 103u) << 23u) | ((f << (23u - lead)) & 0x7fffffu);
  }
  if (e == 31u) { return sign | 0x7f800000u | (f << 13u); } // never sent: decoders refuse it (encoding.js)
  return sign | ((e + 112u) << 23u) | (f << 13u);
}

fn byte(k: u32) -> u32 { return (src[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu; }

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * p.row;
  if (i >= p.n) { return; }
  ${planes ? 'dst[i] = f32Bits(byte(i) | (byte(p.n + i) << 8u));' : 'dst[i] = f32Bits((src[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);'}
}
`;

// Per tensor: n, the max kernel's row width, the encode kernel's row width, its index in maxima/scales
const UNIFORM = 'struct P { n: u32, row: u32, wrow: u32, index: u32 }';

// `raw`: the input is the float32 bits themselves (the rounding vectors), else trained - start in float32
const changeFn = (raw) => (raw ? 'fn change(i: u32) -> u32 { return trained[i]; }'
  : 'fn change(i: u32) -> u32 { return bitcast<u32>(bitcast<f32>(trained[i]) - bitcast<f32>(start[i])); }');
const startBinding = (raw) => (raw ? '' : '@group(0) @binding(1) var<storage, read> start: array<u32>;');

// atomicMax over |change| bits (for non-negative floats u32 order is value order), per workgroup, then per tensor.
// A non-finite trained value (or change) is marked 0xFFFFFFFF: the GPU may not keep NaN through the subtraction.
const maxCode = (raw) => `
${UNIFORM}
@group(0) @binding(0) var<storage, read> trained: array<u32>;
${startBinding(raw)}
@group(0) @binding(2) var<storage, read_write> maxima: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> top: atomic<u32>;
${changeFn(raw)}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = gid.x + gid.y * p.row;
  var a = 0u;
  if (i < p.n) { // no early return: the barrier below needs every thread
    a = change(i) & 0x7fffffffu;
    if ((trained[i] & 0x7f800000u) == 0x7f800000u || a >= 0x7f800000u) { a = 0xffffffffu; }
  }
  atomicMax(&top, a);
  workgroupBarrier();
  if (li == 0u) { atomicMax(&maxima[p.index], atomicLoad(&top)); }
}
`;

// s with 2^14 <= max * 2^s < 2^15 (14 - floor(log2 max)); 0 for an all-zero tensor (or a non-finite one: refused)
const SCALE = `
@group(0) @binding(0) var<storage, read> maxima: array<u32>;
@group(0) @binding(1) var<storage, read_write> scales: array<i32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= arrayLength(&scales)) { return; }
  let m = maxima[t];
  var s = 0;
  if (m != 0u && m < 0x7f800000u) {
    var e = i32(firstLeadingBit(m)) - 149; // a float32 subnormal: m * 2^-149
    if ((m >> 23u) != 0u) { e = i32(m >> 23u) - 127; }
    s = 14 - e;
  }
  scales[t] = s;
}
`;

// host/transfer.py f16_bits: |x| = m * 2^e (m < 2^24), the spacing exponent q at |x * 2^s|, then m in units of
// 2^q, rounded to nearest, ties to even; ((q + 24) << 10) + r (a carry out of the mantissa bumps the exponent by
// itself). Two values per word, the first in the low half; an odd count's last high half is 0. A result above 65,504
// becomes 0x7C00 (the scale rules it out for changes; decoders refuse it). `planes`: the words hold 2 byte planes
// instead (the low byte of every value, then the high bytes; the same number of words), 4 bytes per thread.
const encodeCode = (raw, planes = false) => `
${UNIFORM}
@group(0) @binding(0) var<storage, read> trained: array<u32>;
${startBinding(raw)}
@group(0) @binding(2) var<storage, read> scales: array<i32>;
@group(0) @binding(3) var<storage, read_write> words: array<u32>;
@group(0) @binding(4) var<uniform> p: P;
${changeFn(raw)}

fn f16Bits(u: u32, s: i32) -> u32 {
  let sign = (u >> 16u) & 0x8000u;
  let ef = (u >> 23u) & 0xffu;
  var m = u & 0x7fffffu;
  if (ef != 0u) { m = m | 0x800000u; }
  if (m == 0u) { return sign; }
  let e = i32(max(ef, 1u)) - 150 + s;
  let k = i32(firstLeadingBit(m)) + e; // floor(log2 |x * 2^s|)
  let q = max(k - 10, -24);
  let shift = q - e;
  var r = 0u;
  if (shift <= 0) {
    r = m << u32(-shift); // exact (at most 10 places)
  } else if (shift < 25) { // shift >= 25: below half the smallest subnormal, r = 0
    let sh = u32(shift);
    let kept = m >> sh;
    let rem = m & ((1u << sh) - 1u);
    let half = 1u << (sh - 1u);
    r = kept + select(0u, 1u, rem > half || (rem == half && (kept & 1u) == 1u));
  }
  return sign | min(u32(q + 24) * 1024u + r, 0x7c00u);
}

fn planeByte(k: u32, s: i32) -> u32 {
  if (k < p.n) { return f16Bits(change(k), s) & 0xffu; }
  if (k < 2u * p.n) { return f16Bits(change(k - p.n), s) >> 8u; }
  return 0u;
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x + gid.y * p.wrow;
  if (j >= (p.n + 1u) / 2u) { return; }
  let s = scales[p.index];
${planes ? `  let k = 4u * j;
  words[j] = planeByte(k, s) | (planeByte(k + 1u, s) << 8u) | (planeByte(k + 2u, s) << 16u) | (planeByte(k + 3u, s) << 24u);`
    : `  var hi = 0u;
  if (2u * j + 1u < p.n) { hi = f16Bits(change(2u * j + 1u), s); }
  words[j] = f16Bits(change(2u * j), s) | (hi << 16u);`}
}
`;

const cache = new WeakMap(); // device -> Map<code, pipeline>

function pipelineFor(device, code) {
  let byCode = cache.get(device);
  if (!byCode) cache.set(device, byCode = new Map());
  let pipe = byCode.get(code);
  if (!pipe) {
    pipe = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    byCode.set(code, pipe);
  }
  return pipe;
}

const groupOf = (device, pipe, buffers) => device.createBindGroup({
  layout: pipe.getBindGroupLayout(0),
  entries: buffers.filter(([, b]) => b).map(([binding, resource]) => ({ binding, resource: resource.buffer ? resource : { buffer: resource } })),
});

function run(pass, pipe, group, workgroups) {
  pass.setPipeline(pipe);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(...workgroups);
}

/**
 * Decode `n` float16 values (two per 32-bit word of `src`, the first in the low half; with `planes`, 2 byte planes)
 * into `dst` as float32, exactly. Encodes and submits its own command buffer, so it runs in queue order with
 * writeBuffer calls around it.
 */
export function decodeF16(device, src, dst, n, { planes = false } = {}) {
  if (n === 0) return;
  const pipe = pipelineFor(device, decodeCode(planes));
  const groups = dispatch(n);
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(params, 0, Uint32Array.of(n, groups[0] * WORKGROUP, 0, 0));
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  run(pass, pipe, groupOf(device, pipe, [[0, src], [1, dst], [2, params]]), groups);
  pass.end();
  device.queue.submit([enc.finish()]);
  params.destroy(); // freed once the submitted work is done
}

/**
 * The float16 bits of each item's values: items [{ trained, start, n }] (GPUBuffers of float32; with `raw`, `trained`
 * holds the values' bits and `start` is unused). `scales`: one s per item, or null to pick each item's own from its
 * largest |value|. One submit and one readback of every item's words plus the maxima and scales. `planes`: each
 * item's bits come back as 2 byte planes (its Uint16Array then holds plane bytes, not values).
 * @returns Promise<{ bits: Uint16Array[], maxima: Uint32Array, scales: Int32Array }>
 */
async function encode(device, items, { raw = false, scales = null, planes = false } = {}) {
  const count = items.length;
  const align = (x, a) => Math.ceil(x / a) * a;
  const sAlign = device.limits.minStorageBufferOffsetAlignment, uAlign = device.limits.minUniformBufferOffsetAlignment;
  const wordBytes = items.map((it) => Math.max(BYTES, Math.ceil(it.n / 2) * BYTES));
  const offsets = [];
  let total = 0;
  for (const b of wordBytes) { offsets.push(total); total = align(total + b, sAlign); }
  const made = [];
  const buffer = (size, usage) => { const b = device.createBuffer({ size: Math.max(BYTES, size), usage }); made.push(b); return b; };
  try {
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let staging;
    try {
      const words = buffer(total, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const maxima = buffer(count * BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      const scaleBuf = buffer(count * BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      const params = buffer(count * uAlign, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      staging = buffer(total + 2 * count * BYTES, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const blocks = new Uint32Array(count * uAlign / BYTES);
      items.forEach((it, k) => blocks.set([it.n, dispatch(it.n)[0] * WORKGROUP, dispatch(Math.ceil(it.n / 2))[0] * WORKGROUP, k], k * uAlign / BYTES));
      device.queue.writeBuffer(params, 0, blocks);
      if (scales) device.queue.writeBuffer(scaleBuf, 0, Int32Array.from(scales));
      const maxPipe = pipelineFor(device, maxCode(raw)), encPipe = pipelineFor(device, encodeCode(raw, planes));
      const block = (k) => ({ buffer: params, offset: k * uAlign, size: 16 });
      const start = (it) => (raw ? null : it.start);
      const enc = device.createCommandEncoder();
      enc.clearBuffer(maxima);
      const pass = enc.beginComputePass(); // each dispatch sees the ones before it (WebGPU usage scopes)
      items.forEach((it, k) => {
        if (it.n) run(pass, maxPipe, groupOf(device, maxPipe, [[0, it.trained], [1, start(it)], [2, maxima], [3, block(k)]]), dispatch(it.n));
      });
      if (!scales && count) {
        const scalePipe = pipelineFor(device, SCALE);
        run(pass, scalePipe, groupOf(device, scalePipe, [[0, maxima], [1, scaleBuf]]), [Math.ceil(count / WORKGROUP), 1]);
      }
      items.forEach((it, k) => {
        if (!it.n) return;
        const out = { buffer: words, offset: offsets[k], size: wordBytes[k] };
        run(pass, encPipe, groupOf(device, encPipe, [[0, it.trained], [1, start(it)], [2, scaleBuf], [3, out], [4, block(k)]]),
          dispatch(Math.ceil(it.n / 2)));
      });
      pass.end();
      enc.copyBufferToBuffer(words, 0, staging, 0, total);
      if (count) {
        enc.copyBufferToBuffer(maxima, 0, staging, total, count * BYTES);
        enc.copyBufferToBuffer(scaleBuf, 0, staging, total + count * BYTES, count * BYTES);
      }
      device.queue.submit([enc.finish()]);
    } finally {
      const validation = await device.popErrorScope(), oom = await device.popErrorScope();
      if (validation) throw new Error(`GPU validation error (float16 encode): ${validation.message}`);
      if (oom) throw new Error(`GPU out-of-memory error (float16 encode): ${oom.message}`);
    }
    await staging.mapAsync(GPUMapMode.READ);
    const all = staging.getMappedRange().slice(0);
    staging.unmap();
    return {
      // each in a buffer of whole words, so it can go back to the GPU without a copy
      bits: items.map((it, k) => new Uint16Array(all.slice(offsets[k], offsets[k] + wordBytes[k]), 0, it.n)),
      maxima: new Uint32Array(all, total, count),
      scales: new Int32Array(all, total + count * BYTES, count),
    };
  } finally {
    for (const b of made) b.destroy();
  }
}

/**
 * A round's change per tensor, as float16: pairs [{ name, trained, start, n }] (float32 GPUBuffers of n values),
 * change = trained - start in float32, scaled by 2^s so its largest |value| is in [2^14, 2^15) (s = 0 for an
 * unchanged tensor), rounded to nearest, ties to even (spec/encoding.md), as 2 byte planes (`shuffle: 2`, the
 * upload's layout). A NaN or infinite change, or one whose value scaled back would be beyond float32, throws an
 * error with code 'non_finite' (spec/protocol.md).
 * @returns Promise<Map<name, { data: Uint16Array, scaleExp, shuffle: 2 }>> in the pairs' order
 */
export async function encodeChanges(device, pairs) {
  const { bits, maxima, scales } = await encode(device, pairs, { planes: true });
  const out = new Map();
  pairs.forEach(({ name }, k) => {
    const nonFinite = () => Object.assign(new Error(`non-finite change in ${name}`), { code: 'non_finite' });
    if (maxima[k] >= NON_FINITE) throw nonFinite();
    // only a maximum in float32's top binade (s = -113) can round up to 2^15 and decode to 2^128: a high byte (plane 1)
    // of 0x78 or more, sign aside
    const n = bits[k].length, high = new Uint8Array(bits[k].buffer, bits[k].byteOffset + n, n);
    if (scales[k] <= -113 && high.some((b) => (b & 0x7f) >= 0x78)) throw nonFinite();
    out.set(name, { data: bits[k], scaleExp: scales[k], shuffle: 2 });
  });
  return out;
}

/**
 * Tests: float16 bits of float32 values given as bits (Uint32Array per item), with the given scales (one per item)
 * or, with `scales` null, each item's own scale as encodeChanges picks it. @returns Promise<{ bits, scales, maxima }>
 */
export async function roundF16(device, values, scales = null) {
  const bufs = values.map((x) => {
    const b = device.createBuffer({ size: Math.max(BYTES, x.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (x.byteLength) device.queue.writeBuffer(b, 0, x);
    return b;
  });
  try {
    const r = await encode(device, values.map((x, k) => ({ trained: bufs[k], start: null, n: x.length })), { raw: true, scales });
    return { bits: r.bits, scales: Array.from(r.scales), maxima: Array.from(r.maxima) };
  } finally {
    for (const b of bufs) b.destroy();
  }
}
