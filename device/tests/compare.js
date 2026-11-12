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
