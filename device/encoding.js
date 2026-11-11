// Tensor sets <-> bytes, JS side of spec/encoding.md. The encoder writes the same bytes as host/encoding.py.
// A Tensor is { dtype, shape, data } where data is the wire/GPU array: int64 -> Int32Array, bool -> Uint32Array.

const MAGIC = 'WGTS';
const VERSION = 1;
const ALIGN = 256;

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

/** Undo the byte shuffle (spec/encoding.md): 4 planes of n bytes back to n little-endian 4-byte values. */
function unshuffle(planes) {
  const n = planes.length / 4, out = new Uint8Array(planes.length);
  for (let k = 0; k < 4; k++) {
    const plane = planes.subarray(k * n, (k + 1) * n);
    for (let i = 0, j = k; i < n; i++, j += 4) out[j] = plane[i];
  }
  return out;
}

/** @param {ArrayBuffer|Uint8Array} input @returns {Map<string, {dtype:string, shape:number[], data:ArrayLike<number>}>} */
export function decodeTensorSet(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 12) throw new Error('file too short for the magic/version/header_len prefix');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== MAGIC) throw new Error(`bad magic ${JSON.stringify(magic)}, expected "${MAGIC}"`);
  const version = view.getUint32(4, true);
  if (version !== VERSION) throw new Error(`unknown version ${version}`);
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
    const { name, dtype, wire_dtype: wire, shape, nbytes, offset, shuffle } = e;
    if (typeof name !== 'string') throw new Error(`tensor name ${JSON.stringify(name)} is not a string`);
    if (!Array.isArray(shape) || !shape.every(isCount)) throw new Error(`tensor "${name}": shape must be a list of non-negative integers`);
    if (out.has(name)) throw new Error(`duplicate tensor name "${name}"`);
    if (!(dtype in DTYPES) || DTYPES[dtype][0] !== wire) throw new Error(`tensor "${name}": dtype/wire_dtype pair ${dtype}/${wire} is not allowed`);
    const Ctor = DTYPES[dtype][1];
    const numel = shape.reduce((a, b) => a * b, 1);
    if (nbytes !== numel * Ctor.BYTES_PER_ELEMENT) throw new Error(`tensor "${name}": nbytes ${nbytes} does not match shape`);
    if (!Number.isInteger(offset) || offset < 0 || offset % ALIGN) throw new Error(`tensor "${name}": offset ${offset} is not a multiple of ${ALIGN}`);
    const start = dataStart + offset;
    if (start + nbytes > bytes.length) throw new Error(`tensor "${name}": data runs past the end of the file`);
    if (shuffle !== undefined && (shuffle !== 4 || wire !== 'float32')) {
      throw new Error(`tensor "${name}": shuffle ${JSON.stringify(shuffle)} is not allowed (4, on float32 only)`);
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
 * @returns {Uint8Array}
 */
export function encodeTensorSet(tensors) {
  const entries = [];
  let offset = 0;
  for (const [name, t] of tensors) {
    if (!(t.dtype in DTYPES)) throw new Error(`tensor "${name}": dtype ${t.dtype} is not supported`);
    const [wire, Ctor] = DTYPES[t.dtype];
    const numel = t.shape.reduce((a, b) => a * b, 1);
    if (!(t.data instanceof Ctor) || t.data.length !== numel) {
      throw new Error(`tensor "${name}": data must be a ${Ctor.name} of ${numel} elements`);
    }
    // keys in sorted order, matching Python's sort_keys
    entries.push({ dtype: t.dtype, name, nbytes: t.data.byteLength, offset, shape: t.shape, wire_dtype: wire });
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
  view.setUint32(4, VERSION, true);
  view.setUint32(8, header.length, true);
  out.set(header, 12);
  let k = 0;
  for (const t of tensors.values()) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), dataStart + entries[k++].offset);
  }
  return out;
}

/** Content ID: lowercase hex SHA-256 of the bytes (spec/protocol.md). */
export async function contentId(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
