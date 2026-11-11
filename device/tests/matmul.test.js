// Matmul kernel choice (no GPU): which kernel a node asks for, and which one the step timings pick.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { pickMatmul } from '../autotune.js';
import { generateNode } from '../gpu.js';

const f32 = (shape) => ({ dtype: 'float32', shape });
const metas = new Map([['a', f32([70, 33])], ['b', f32([33, 65])]]);
const mm = (extra = {}) => ({ name: 'mat', op: 'aten.mm.default', args: [{ ref: 'a' }, { ref: 'b' }], kwargs: {},
  out: f32([70, 65]), ...extra });

test('pickMatmul keeps reg8 only when a step is at least 5% faster, and tiled when reg8 failed', () => {
  assert.equal(pickMatmul({ tiled: 1, reg8: 0.94 }), 'reg8');
  assert.equal(pickMatmul({ tiled: 1, reg8: 0.97 }), 'tiled'); // within timing noise
  assert.equal(pickMatmul({ tiled: 1, reg8: 1.4 }), 'tiled');
  assert.equal(pickMatmul({ tiled: 1, reg8: null }), 'tiled'); // reg8 did not compile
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

test('split: S partial results over K chunks, one workgroup layer per (batch, split)', () => {
  const g = generateNode(mm({ split: 3, out: f32([3, 70, 65]) }), (r) => metas.get(r))[0];
  assert.deepEqual(g.workgroups, [2, 2, 3]);
  assert.equal(g.numel, 3 * 70 * 65);
  assert.match(g.code, /kEnd/);
  const addmm = { ...mm({ split: 2, out: f32([2, 70, 65]) }), op: 'aten.addmm.default', args: [{ ref: 'c' }, { ref: 'a' }, { ref: 'b' }] };
  assert.throws(() => generateNode(addmm, (r) => (r === 'c' ? f32([65]) : metas.get(r))), /split-K needs mm or bmm/);
});
