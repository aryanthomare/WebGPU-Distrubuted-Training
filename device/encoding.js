// Tensor sets <-> bytes, JS side of spec/encoding.md. The encoder writes the same bytes as host/encoding.py.
// A Tensor is { dtype, shape, data } where data is the wire/GPU array: int64 -> Int32Array, bool -> Uint32Array.
// A float32 tensor that travels as float16 (version 2) is { dtype: 'float32', wire: 'float16', shape, data: Uint16Array
// of the float16 bits, scaleExp }: its values are float16 value * 2^-scaleExp (the GPU decodes it, transfer.js).
// With `shuffle: 2` its data holds the bytes as 2 planes (low bytes, then high bytes; spec/encoding.md, "Byte
// shuffle") instead of in element order: the GPU kernels read and write that layout, and float16Bits gives the bits.

const MAGIC = 'WGTS';
const VERSION = 1;
const VERSION_F16 = 2; // sets with a float16 tensor; decoders accept both
const ALIGN = 256;
const SCALE_EXP_LIMIT = 255;

// logical dtype -> [wire dtype, wire typed-array constructor]
export const DTYPES = {
  float32: ['float32', Float32Array],
  int32: ['int32', Int32Array],
  int64: ['int32', Int32Array],
  bool: ['uint32', Uint32Array],
  uint8: ['uint8', Uint8Array],
};

const align = (n) => Math.ceil(n / ALIGN) * ALIGN;
const isCount = (d) => Number.isInteger(d) && d >= 0;

const PLANES = { float32: 4, float16: 2 }; // the shuffle each wire dtype may carry

/** Undo the byte shuffle (spec/encoding.md): 4 planes of n bytes back to n little-endian 4-byte values. */
function unshuffle(planes) {
  const n = planes.length / 4, out = new Uint8Array(planes.length);
  for (let k = 0; k < 4; k++) {
    const plane = planes.subarray(k * n, (k + 1) * n);
    for (let i = 0, j = k; i < n; i++, j += 4) out[j] = plane[i];
  }
  return out;
}

/** A float16 tensor's bits in element order: its data, or for `shuffle: 2` the planes put back together (a copy). */
export function float16Bits(t) {
  if (t.shuffle !== 2) return t.data;
  const n = t.data.length, b = new Uint8Array(t.data.buffer, t.data.byteOffset, 2 * n), out = new Uint16Array(n);
  for (let i = 0; i < n; i++) out[i] = b[i] | (b[n + i] << 8);
  return out;
}

/** float16 bits -> Float32Array of value * 2^-scaleExp, exactly as host/transfer.py f16_values (tests, timing). */
export function float16Values(bits, scaleExp = 0) {
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) {
    const b = bits[i], exp = (b >> 10) & 31, frac = b & 1023;
    const mag = exp ? (frac | 1024) * 2 ** (exp - 25) : frac * 2 ** -24; // exact in a double
    out[i] = (b & 0x8000 ? -mag : mag) * 2 ** -scaleExp; // exact; rounded only below float32's normal range
  }
  return out;
}

/**
 * Check a float16 tensor's bits (spec/encoding.md, "Decoder checks"): no infinity or NaN, finite once unscaled.
 * `planes`: the bytes are 2 planes (shuffle 2), read in place.
 */
function checkFloat16(name, bits, scaleExp, planes = false) {
  let top = 0;
  if (planes) {
    const n = bits.length, b = new Uint8Array(bits.buffer, bits.byteOffset, 2 * n);
    for (let i = 0; i < n; i++) { const m = ((b[n + i] & 0x7f) << 8) | b[i]; if (m > top) top = m; }
  } else {
    for (let i = 0; i < bits.length; i++) { const m = bits[i] & 0x7fff; if (m > top) top = m; } // magnitude order
  }
  if (top >= 0x7c00) throw new Error(`tensor "${name}": bad float16 data: float16 infinity or NaN`);
  if (top && float16Values([top], scaleExp)[0] === Infinity) {
    throw new Error(`tensor "${name}": bad float16 data: float16 value * 2^${-scaleExp} is beyond float32's range`);
  }
}

/** @param {ArrayBuffer|Uint8Array} input @returns {Map<string, {dtype:string, shape:number[], data:ArrayLike<number>}>} */
export function decodeTensorSet(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 12) throw new Error('file too short for the magic/version/header_len prefix');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== MAGIC) throw new Error(`bad magic ${JSON.stringify(magic)}, expected "${MAGIC}"`);
  const version = view.getUint32(4, true);
  if (version !== VERSION && version !== VERSION_F16) throw new Error(`unknown version ${version}`);
  const hlen = view.getUint32(8, true);
  if (12 + hlen > bytes.length) throw new Error('header_len runs past the end of the file');
  let entries;
  try {
    entries = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(12, 12 + hlen))).tensors;
    if (!Array.isArray(entries)) throw new Error('"tensors" is not a list');
  } catch (e) {
    throw new Error(`header is not valid tensor-set JSON: ${e.message}`);
  }
  const dataStart = align(12 + hlen);
  const out = new Map();
  for (const e of entries) {
    if (e === null || typeof e !== 'object') throw new Error(`header entry ${JSON.stringify(e)} is not an object`);
    const { name, dtype, wire_dtype: wire, shape, nbytes, offset, shuffle, scale_exp: scale } = e;
    if (typeof name !== 'string') throw new Error(`tensor name ${JSON.stringify(name)} is not a string`);
    if (!Array.isArray(shape) || !shape.every(isCount)) throw new Error(`tensor "${name}": shape must be a list of non-negative integers`);
    if (out.has(name)) throw new Error(`duplicate tensor name "${name}"`);
    const f16 = dtype === 'float32' && wire === 'float16';
    if (!(dtype in DTYPES) || (DTYPES[dtype][0] !== wire && !f16)) throw new Error(`tensor "${name}": dtype/wire_dtype pair ${dtype}/${wire} is not allowed`);
    const Ctor = f16 ? Uint16Array : DTYPES[dtype][1];
    const numel = shape.reduce((a, b) => a * b, 1);
    if (nbytes !== numel * Ctor.BYTES_PER_ELEMENT) throw new Error(`tensor "${name}": nbytes ${nbytes} does not match shape`);
    if (!Number.isInteger(offset) || offset < 0 || offset % ALIGN) throw new Error(`tensor "${name}": offset ${offset} is not a multiple of ${ALIGN}`);
    const start = dataStart + offset;
    if (start + nbytes > bytes.length) throw new Error(`tensor "${name}": data runs past the end of the file`);
    if (shuffle !== undefined && PLANES[wire] !== shuffle) {
      throw new Error(`tensor "${name}": shuffle ${JSON.stringify(shuffle)} is not allowed (4 on float32, 2 on float16)`);
    }
    if (f16 && version === VERSION) throw new Error(`tensor "${name}": float16 needs version ${VERSION_F16}, the file says version ${version}`);
    if (scale !== undefined && !f16) throw new Error(`tensor "${name}": scale_exp is allowed on float16 tensors only`);
    if (f16) {
      if (scale !== undefined && !(Number.isInteger(scale) && Math.abs(scale) <= SCALE_EXP_LIMIT)) {
        throw new Error(`tensor "${name}": scale_exp ${JSON.stringify(scale)} must be an integer in [-${SCALE_EXP_LIMIT}, ${SCALE_EXP_LIMIT}]`);
      }
      // whole 32-bit words (an odd count's last half zero), so the GPU upload needs no copy (runtime.js); planes stay
      // planes, which the GPU decode reads as they are
      const data = new Uint16Array(new ArrayBuffer(Math.ceil(nbytes / 4) * 4), 0, numel);
      new Uint8Array(data.buffer).set(bytes.subarray(start, start + nbytes));
      checkFloat16(name, data, scale ?? 0, shuffle === 2);
      out.set(name, { dtype, wire, shape, data, scaleExp: scale ?? 0, ...(shuffle === 2 && { shuffle }) });
      continue;
    }
    // copy into a fresh, aligned buffer: the input may sit at any byte offset, and Node's Buffer.slice is a view
    const raw = new Uint8Array(bytes.subarray(start, start + nbytes));
    const data = new Ctor((shuffle ? unshuffle(raw) : raw).buffer);
    out.set(name, { dtype, shape, data });
  }
  return out;
}

/**
 * Encode tensors (Map<name, Tensor>, in the caller's order) deterministically: header JSON with sorted keys and no
 * whitespace (non-ASCII escaped, as Python's json.dumps does), each tensor's data at the next 256-byte boundary.
 * Float16 tensors (`wire: 'float16'`) are written as host/encoding.py encode_change writes them: `scale_exp` always
 * present, `"shuffle": 2` for one whose data is planes (`shuffle: 2`); the file is version 2 if any tensor is float16,
 * else version 1.
 * @returns {Uint8Array}
 */
export function encodeTensorSet(tensors) {
  const entries = [];
  let offset = 0, anyF16 = false;
  for (const [name, t] of tensors) {
    if (!(t.dtype in DTYPES)) throw new Error(`tensor "${name}": dtype ${t.dtype} is not supported`);
    const f16 = t.wire === 'float16';
    if (f16 && t.dtype !== 'float32') throw new Error(`tensor "${name}": float16 is a wire dtype of float32 only`);
    const [wire, Ctor] = f16 ? ['float16', Uint16Array] : DTYPES[t.dtype];
    const numel = t.shape.reduce((a, b) => a * b, 1);
    if (!(t.data instanceof Ctor) || t.data.length !== numel) {
      throw new Error(`tensor "${name}": data must be a ${Ctor.name} of ${numel} elements`);
    }
    const scale = t.scaleExp ?? 0;
    if (f16 && !(Number.isInteger(scale) && Math.abs(scale) <= SCALE_EXP_LIMIT)) {
      throw new Error(`tensor "${name}": scale_exp ${scale} must be an integer in [-${SCALE_EXP_LIMIT}, ${SCALE_EXP_LIMIT}]`);
    }
    if (t.shuffle !== undefined && !(f16 && t.shuffle === 2)) {
      throw new Error(`tensor "${name}": shuffle ${JSON.stringify(t.shuffle)} is not allowed (2, on float16 only)`);
    }
    anyF16 ||= f16;
    // keys in sorted order, matching Python's sort_keys
    entries.push({ dtype: t.dtype, name, nbytes: t.data.byteLength, offset, ...(f16 && { scale_exp: scale }), shape: t.shape,
      ...(t.shuffle && { shuffle: t.shuffle }), wire_dtype: wire });
    offset = align(offset + t.data.byteLength);
  }
  const json = JSON.stringify({ tensors: entries })
    .replace(/[\u0080-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`);
  const header = new TextEncoder().encode(json);
  const dataStart = align(12 + header.length);
  const last = entries.at(-1);
  const out = new Uint8Array(dataStart + (last ? last.offset + last.nbytes : 0));
  const view = new DataView(out.buffer);
  out.set(new TextEncoder().encode(MAGIC), 0);
  view.setUint32(4, anyF16 ? VERSION_F16 : VERSION, true);
  view.setUint32(8, header.length, true);
  out.set(header, 12);
  let k = 0;
  for (const t of tensors.values()) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), dataStart + entries[k++].offset);
  }
  return out;
}

/** The bytes as one gzip member (CompressionStream): a change upload when the job asks (spec/protocol.md, protocol 5). */
export async function gzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Content ID: lowercase hex SHA-256 of the bytes (spec/protocol.md). */
export async function contentId(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
