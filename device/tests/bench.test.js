// Benchmark page helpers (no GPU).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { groupSteps } from '../bench/page.js';

test('groupSteps: kernels grouped by short op name, kernels writing params or state as the optimizer, in step order', () => {
  const steps = [{ label: 'mm', op: 'aten.mm.default' }, { label: 'add', op: 'aten.add.Tensor' },
    { label: 'mm_1', op: 'aten.mm.default' }, { label: 'w_new', op: 'aten.sub.Tensor' }, { label: 'm_new', op: 'aten.add.Tensor' }];
  const groups = groupSteps(steps, new Set(['w_new', 'm_new']));
  assert.deepEqual([...groups.keys()], ['mm', 'add', 'optimizer (writes params/state)']);
  assert.deepEqual(groups.get('mm').map((s) => s.label), ['mm', 'mm_1']);
  assert.deepEqual(groups.get('optimizer (writes params/state)').map((s) => s.label), ['w_new', 'm_new']);
});
