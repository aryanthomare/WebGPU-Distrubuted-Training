import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeTensorSet } from '../encoding.js';
import { getDevice, requireRealAdapter, runNode } from '../gpu.js';
import { fixture, loadEnvCases } from './helpers.js';

test('decodes the probe fixture', () => {
  const probe = decodeTensorSet(fixture('fixtures/ir/spiral_mlp/probe.wgts'));
  assert.deepEqual([...probe.keys()], ['x', 'y']);
  const x = probe.get('x'), y = probe.get('y');
  assert.equal(x.dtype, 'float32');
  assert.deepEqual(x.shape, [8, 2]);
  assert.ok(x.data instanceof Float32Array);
  assert.equal(y.dtype, 'int64');
  assert.ok(y.data instanceof Int32Array);
  assert.deepEqual([...y.data], [...loadEnvCases().env.get('y_1').data]);
});

test('rejects bad magic', () => {
  const bad = new Uint8Array(fixture('fixtures/ir/spiral_mlp/probe.wgts'));
  bad[0] = 0x58;
  assert.throws(() => decodeTensorSet(bad), /magic/);
});

test('requireRealAdapter rejects fallback and missing adapters', () => {
  assert.throws(() => requireRealAdapter({ info: { isFallbackAdapter: true } }), /fallback/);
  assert.throws(() => requireRealAdapter(null), /no WebGPU adapter/);
});

test('runNode reports a missing kernel', async () => {
  const device = await getDevice();
  const node = { name: 'b', op: 'aten.bogus.default', args: [], kwargs: {}, out: { dtype: 'float32', shape: [1] } };
  await assert.rejects(runNode(device, node, new Map(), () => undefined), /no kernel/);
});
