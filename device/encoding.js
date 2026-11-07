// Tensor sets <-> bytes, JS side of spec/encoding.md (decode only for now).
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
    const { name, dtype, wire_dtype: wire, shape, nbytes, offset } = e;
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
    // copy into a fresh, aligned buffer: the input may sit at any byte offset, and Node's Buffer.slice is a view
    const data = new Ctor(new Uint8Array(bytes.subarray(start, start + nbytes)).buffer);
    out.set(name, { dtype, shape, data });
  }
  return out;
}
