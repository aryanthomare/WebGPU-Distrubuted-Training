// Matmul kernel choice (no GPU): which kernel a node asks for, and which one the timings pick.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { matmulFlops, pickMatmul } from '../autotune.js';
import { generateNode } from '../gpu.js';

const f32 = (shape) => ({ dtype: 'float32', shape });
const metas = new Map([['a', f32([70, 33])], ['b', f32([33, 65])]]);
const mm = (extra = {}) => ({ name: 'mat', op: 'aten.mm.default', args: [{ ref: 'a' }, { ref: 'b' }], kwargs: {},
  out: f32([70, 65]), ...extra });

test('pickMatmul keeps reg8 only when it is at least 10% faster, and tiled when reg8 failed', () => {
  assert.equal(pickMatmul({ tiled: 1, reg8: 0.89 }), 'reg8');
  assert.equal(pickMatmul({ tiled: 1, reg8: 0.95 }), 'tiled'); // within timing noise
  assert.equal(pickMatmul({ tiled: 1, reg8: 1.4 }), 'tiled');
  assert.equal(pickMatmul({ tiled: 1, reg8: null }), 'tiled'); // reg8 did not compile
});

test('matmulFlops: 2 * outputs * inner length, times the batch for bmm', () => {
  assert.equal(matmulFlops(mm(), (r) => metas.get(r)), 2 * 70 * 65 * 33);
  const m = new Map([['a', f32([3, 33, 70])], ['b', f32([3, 33, 65])], ['c', f32([65])]]);
  const bmm = { name: 'q', op: 'aten.bmm.default', args: [{ ref: 'a', t: true }, { ref: 'b' }], kwargs: {}, out: f32([3, 70, 65]) };
  assert.equal(matmulFlops(bmm, (r) => m.get(r)), 2 * 3 * 70 * 65 * 33);
  const addmm = { ...mm(), op: 'aten.addmm.default', args: [{ ref: 'c' }, { ref: 'a' }, { ref: 'b' }] };
  assert.equal(matmulFlops(addmm, (r) => metas.get(r) ?? m.get(r)), 2 * 70 * 65 * 33);
});

test('node.matmul picks the kernel (tiled when unset); an unknown kernel is refused', () => {
  const [tiled] = generateNode(mm(), (r) => metas.get(r));
  const [reg8] = generateNode(mm({ matmul: 'reg8' }), (r) => metas.get(r));
  assert.deepEqual(generateNode(mm({ matmul: 'tiled' }), (r) => metas.get(r))[0].code, tiled.code);
  assert.match(tiled.code, /@workgroup_size\(16, 16\)/);
  assert.match(reg8.code, /@workgroup_size\(8, 8\)/);
  for (const key of ['refs', 'numel', 'workgroups', 'out']) assert.deepEqual(reg8[key], tiled[key], key);
  assert.throws(() => generateNode(mm({ matmul: 'fast' }), (r) => metas.get(r)), /unknown matmul kernel "fast"/);
});
