// Shared test utilities: load the M3-recorded kernel cases and compare tensors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { decodeTensorSet } from '../encoding.js';

const ROOT = new URL('../../', import.meta.url);

export function fixture(path) {
  return readFileSync(new URL(path, ROOT));
}

const WIRE = { float32: Float32Array, int32: Int32Array, int64: Int32Array, bool: Uint32Array, uint8: Uint8Array };

/** Build a Tensor in its GPU/wire representation. */
export function tensor(dtype, shape, values) {
  return { dtype, shape, data: WIRE[dtype].from(values) };
}

/** The spiral graph plus every input/node tensor of one probe step, as recorded by M3. */
export function loadEnvCases() {
  const ir = JSON.parse(fixture('fixtures/ir/spiral_mlp/graph.json').toString('utf8'));
  const env = decodeTensorSet(fixture('fixtures/kernels/spiral_probe/env.wgts'));
  const metas = new Map();
  for (const i of ir.inputs) metas.set(i.name, { dtype: i.dtype, shape: i.shape });
  for (const n of ir.nodes) metas.set(n.name, n.out);
  return { ir, env, metaOf: (name) => metas.get(name) };
}

/** Ints/bools exact; float32 within 1e-5 + 1e-5*|ref|, and finite wherever ref is finite. */
export function assertClose(got, want, label) {
  assert.deepEqual(got.shape, want.shape, `${label}: shape`);
  assert.equal(got.dtype, want.dtype, `${label}: dtype`);
  assert.equal(got.data.length, want.data.length, `${label}: length`);
  for (let i = 0; i < want.data.length; i++) {
    const g = got.data[i], w = want.data[i];
    if (want.dtype !== 'float32') {
      assert.equal(g, w, `${label}[${i}]: ${g} != ${w}`);
    } else if (Number.isFinite(w)) {
      assert.ok(Number.isFinite(g) && Math.abs(g - w) <= 1e-5 + 1e-5 * Math.abs(w), `${label}[${i}]: ${g} vs ${w}`);
    } else {
      assert.ok(Object.is(g, w) || (Number.isNaN(g) && Number.isNaN(w)), `${label}[${i}]: ${g} vs ${w}`);
    }
  }
}
