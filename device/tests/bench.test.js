// Benchmark page helpers (no GPU).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { groupSteps, indexedRows, nodeSteps } from '../bench/page.js';

test('groupSteps: kernels grouped by short op name, kernels writing params or state as the optimizer, in step order', () => {
  const steps = [{ label: 'mm', op: 'aten.mm.default' }, { label: 'add', op: 'aten.add.Tensor' },
    { label: 'mm_1', op: 'aten.mm.default' }, { label: 'w_new', op: 'aten.sub.Tensor' }, { label: 'm_new', op: 'aten.add.Tensor' }];
  const groups = groupSteps(steps, new Set(['w_new', 'm_new']));
  assert.deepEqual([...groups.keys()], ['mm', 'add', 'optimizer (writes params/state)']);
  assert.deepEqual(groups.get('mm').map((s) => s.label), ['mm', 'mm_1']);
  assert.deepEqual(groups.get('optimizer (writes params/state)').map((s) => s.label), ['w_new', 'm_new']);
});

test('nodeSteps: the kernels of one node stay together, in step order', () => {
  // timed alone, index_put's linking kernel made lists that never end, and Windows reset the GPU
  const steps = ['mm', 'put#links', 'put#links', 'put#links', 'put', 'sum#partial', 'sum'].map((label) => ({ label }));
  assert.deepEqual(nodeSteps(steps).map((g) => g.map((s) => s.label)), [['mm'], ['put#links', 'put#links', 'put#links', 'put'], ['sum#partial', 'sum']]);
});

test('indexedRows: how many rows an integer constant picks from, through the operations in between; 1 when it is no index', () => {
  const int = (shape) => ({ dtype: 'int64', shape }), float = (shape) => ({ dtype: 'float32', shape });
  const ir = { inputs: [{ name: 'c', ...int([4]) }, { name: 'd', ...int([4, 3]) }, { name: 'mask', ...int([4]) }, { name: 'x', ...float([10, 3]) }, { name: 'v', ...float([4, 3]) }],
    nodes: [
      { name: 'neg', op: 'aten.lt.Scalar', args: [{ ref: 'c' }, 0], out: { dtype: 'bool', shape: [4] } },
      { name: 'up', op: 'aten.add.Tensor', args: [{ ref: 'c' }, 10], out: int([4]) },
      { name: 'at', op: 'aten.where.self', args: [{ ref: 'neg' }, { ref: 'up' }, { ref: 'c' }], out: int([4]) },
      { name: 'put', op: 'aten.index_put.default', args: [{ ref: 'x' }, [{ ref: 'at' }], { ref: 'v' }, true], out: float([10, 3]) },
      { name: 'pick', op: 'aten.gather.default', args: [{ ref: 'x' }, -1, { ref: 'd' }], out: float([4, 3]) },
      { name: 'scaled', op: 'aten.mul.Tensor', args: [{ ref: 'v' }, { ref: 'mask' }], out: float([4, 3]) }] };
  assert.deepEqual(['c', 'd', 'mask'].map((name) => indexedRows(ir, name)), [10, 3, 1]);
});
