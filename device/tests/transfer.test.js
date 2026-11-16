// Float16 transfers on the GPU (device/transfer.js): the rounding vectors, odd sizes, non-finite changes, timing.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';
import { f16BitsRef } from './compare.js';

after(closeBrowser);

test('the JS reference rounding (tests only) reproduces every float16 vector', () => {
  const doc = JSON.parse(readFileSync(new URL('../../fixtures/transfer/f16_vectors.json', import.meta.url)));
  for (const c of doc.cases) assert.deepEqual(c.x.map((u) => f16BitsRef(u, c.s)), c.bits, `s = ${c.s}`);
});

test('the GPU encoder and decoder reproduce every float16 vector', async () => {
  const r = await inPage('transferVectors');
  assert.deepEqual(r.mismatches, []);
  assert.ok(r.checked >= 80, `checked ${r.checked}`);
});

test('decodeF16 of 0, 1, 2, 3 and 1,025 values, in element order and as byte planes, equals the host', async () => {
  const r = await inPage('transferSizes', 'decode');
  assert.deepEqual(r.sizes, [0, 1, 2, 3, 1025]);
  assert.deepEqual(r.mismatches, []);
});

test('encodeChanges of 0, 1, 3 and 1,025 values and an unchanged tensor equals the host, as byte planes', async () => {
  const r = await inPage('transferSizes', 'encode');
  assert.deepEqual(r.sizes, [0, 1, 3, 1025, 2]);
  assert.deepEqual(r.mismatches, []);
});

test('a tensor too big for one row of workgroups (2-D dispatch) decodes and encodes', async () => {
  const r = await inPage('transferSizes', 'big');
  assert.deepEqual(r.mismatches, []);
});

test('a NaN or infinite change, or one beyond float32 once scaled back, throws non_finite', async () => {
  const r = await inPage('transferNonFinite');
  for (const kind of ['nan', 'inf', '-inf', 'beyond']) {
    assert.equal(r[kind]?.code, 'non_finite', `${kind}: ${JSON.stringify(r[kind])}`);
    assert.match(r[kind].message, /non-finite change in w/, kind);
  }
  assert.equal(r.fine, 'no error');
});

test('transferTiming gives decode and encode times for a model', async () => {
  const r = await inPage('transferTiming', 'spiral_mlp');
  assert.equal(r.values, 99);
  assert.ok(r.decodeMs > 0 && r.encodeMs > 0, JSON.stringify(r));
  assert.ok(r.planesDecodeMs > 0 && r.gzipMs > 0, JSON.stringify(r));
  assert.ok(r.gzipBytes > 0 && r.setBytes > 0, JSON.stringify(r));
});
