// Tensor comparison used by kernel tests (runs in the page and in Node).
// Ints/bools exact; float32 within 1e-5 + 1e-5*|ref|, and finite wherever ref is finite.
// Returns null when equal, otherwise a message naming the first mismatch.
export function compareTensors(got, want, label) {
  if (JSON.stringify(got.shape) !== JSON.stringify(want.shape)) return `${label}: shape ${JSON.stringify(got.shape)} != ${JSON.stringify(want.shape)}`;
  if (got.dtype !== want.dtype) return `${label}: dtype ${got.dtype} != ${want.dtype}`;
  if (got.data.length !== want.data.length) return `${label}: length ${got.data.length} != ${want.data.length}`;
  for (let i = 0; i < want.data.length; i++) {
    const g = got.data[i], w = want.data[i];
    let ok;
    if (want.dtype !== 'float32') ok = g === w;
    else if (Number.isFinite(w)) ok = Number.isFinite(g) && Math.abs(g - w) <= 1e-5 + 1e-5 * Math.abs(w);
    else ok = Object.is(g, w) || (Number.isNaN(g) && Number.isNaN(w));
    if (!ok) return `${label}[${i}]: got ${g}, want ${w}`;
  }
  return null;
}

/** Threefry2x32-20 in plain JS (spec/ir.md, op wgdt.dropout_mask.default): the reference for the GPU's dropout masks. */
export function threefryRef(k0, k1, c0, c1) {
  const R = [13, 15, 26, 6, 17, 29, 16, 24];
  const ks = [k0 >>> 0, k1 >>> 0, (k0 ^ k1 ^ 0x1bd11bda) >>> 0];
  let x0 = (c0 + ks[0]) >>> 0, x1 = (c1 + ks[1]) >>> 0;
  for (let i = 0; i < 20; i++) {
    x0 = (x0 + x1) >>> 0;
    x1 = (((x1 << R[i % 8]) | (x1 >>> (32 - R[i % 8]))) ^ x0) >>> 0;
    if (i % 4 === 3) {
      const j = (i + 1) / 4;
      x0 = (x0 + ks[j % 3]) >>> 0;
      x1 = (x1 + ks[(j + 1) % 3] + j) >>> 0;
    }
  }
  return [x0, x1];
}

/** The n-element dropout mask: element e is `scale` when byte e % 8 of Threefry(seed, stream; step, e / 8) >= t. */
export function dropMaskRef(seed, step, n, stream, t, scale) {
  return Array.from({ length: n }, (_, e) => {
    const [w0, w1] = threefryRef(seed >>> 0, stream, step >>> 0, Math.floor(e / 8));
    const b = e % 8;
    return (((b < 4 ? w0 : w1) >>> (8 * (b % 4))) & 0xff) >= t ? scale : 0;
  });
}

/**
 * host/transfer.py f16_bits for one float32 value given as its bits `u`, scaled by 2^s (plain JS, tests only: a
 * reference for random GPU inputs; held to fixtures/transfer/f16_vectors.json like the GPU). Overflow gives 0x7C00.
 */
export function f16BitsRef(u, s = 0) {
  const sign = (u >>> 16) & 0x8000, ef = (u >>> 23) & 0xff;
  const m = ef ? (u & 0x7fffff) | 0x800000 : u & 0x7fffff;
  if (m === 0) return sign;
  const e = Math.max(ef, 1) - 150 + s;
  const q = Math.max(31 - Math.clz32(m) + e - 10, -24), shift = q - e;
  let r = 0;
  if (shift <= 0) r = m * 2 ** -shift;
  else if (shift < 25) {
    const kept = Math.floor(m / 2 ** shift), rem = m - kept * 2 ** shift, half = 2 ** (shift - 1);
    r = kept + (rem > half || (rem === half && kept % 2 === 1) ? 1 : 0);
  }
  return sign | Math.min((q + 24) * 1024 + r, 0x7c00);
}
