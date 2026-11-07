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
