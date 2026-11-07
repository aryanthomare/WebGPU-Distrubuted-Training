import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { KERNELS } from '../kernels/index.js';
import { closeBrowser, inPage } from './browser.js';
import { compareTensors } from './compare.js';

after(closeBrowser);

/** Run every real graph node whose op is in `ops` on the GPU (in Chrome) and compare with M3's recorded output. */
async function testOps(ops) {
  const { count, failures } = await inPage('runRealNodes', ops);
  assert.ok(count > 0, `no graph nodes for ${ops}`);
  assert.deepEqual(failures, []);
  return count;
}

const ref = (name) => ({ ref: name });
const t = (dtype, shape, values) => ({ dtype, shape, values });

const ELEMENTWISE = ['aten.tanh.default', 'aten.exp.default', 'aten.neg.default', 'aten.mul.Tensor', 'aten.sub.Tensor',
  'aten.div.Tensor', 'aten.ne.Scalar', 'aten.where.self', 'aten._to_copy.default', 'aten.full_like.default',
  'aten.scalar_tensor.default'];

test('real nodes: elementwise', async () => {
  assert.equal(await testOps(ELEMENTWISE), 35);
});

test('tanh and exp at extreme values', async () => {
  const th = await inPage('runSynthetic', 'aten.tanh.default', [ref('x')], { dtype: 'float32', shape: [4] },
    { x: t('float32', [4], [-100, -20, 20, 100]) });
  assert.deepEqual(th.data, [-1, -1, 1, 1]);
  const ex = await inPage('runSynthetic', 'aten.exp.default', [ref('x')], { dtype: 'float32', shape: [4] },
    { x: t('float32', [4], [-100, 0, 1, 80]) });
  const want = { dtype: 'float32', shape: [4], data: [Math.exp(-100), 1, Math.E, Math.fround(Math.exp(80))] };
  assert.equal(compareTensors(ex, want, 'exp'), null);
});

test('ne with the ignore value present', async () => {
  const got = await inPage('runSynthetic', 'aten.ne.Scalar', [ref('y'), -100], { dtype: 'bool', shape: [4] },
    { y: t('int64', [4], [0, -100, 2, -100]) });
  assert.deepEqual(got.data, [1, 0, 1, 0]);
});

test('real nodes: layout', async () => {
  assert.equal(await testOps(['aten.permute.default', 'aten.view.default', 'aten.squeeze.dims', 'aten.unsqueeze.default']), 14);
});

test('permute on a 3-d tensor', async () => {
  const values = Array.from({ length: 24 }, (_, i) => i);
  const got = await inPage('runSynthetic', 'aten.permute.default', [ref('x'), [2, 0, 1]], { dtype: 'float32', shape: [4, 2, 3] },
    { x: t('float32', [2, 3, 4], values) });
  // out[i][j][k] = in[j][k][i] for in of shape [2,3,4]
  const want = [];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 2; j++) for (let k = 0; k < 3; k++) want.push(j * 12 + k * 4 + i);
  assert.deepEqual(got.data, want);
});

test('real nodes: reductions', async () => {
  assert.equal(await testOps(['aten.sum.dim_IntList', 'aten._log_softmax.default']), 6);
});

test('log_softmax stays finite on huge logits', async () => {
  const got = await inPage('runSynthetic', 'aten._log_softmax.default', [ref('x'), 1, false], { dtype: 'float32', shape: [2, 3] },
    { x: t('float32', [2, 3], [1000, 0, -1000, 5, 5, 5]) });
  const want = { dtype: 'float32', shape: [2, 3], data: [0, -1000, -2000, -Math.log(3), -Math.log(3), -Math.log(3)] };
  assert.equal(compareTensors(got, want, 'log_softmax'), null);
});

test('real nodes: matrix', async () => {
  assert.equal(await testOps(['aten.mm.default', 'aten.addmm.default']), 5);
});

test('real nodes: indexing', async () => {
  assert.equal(await testOps(['aten.gather.default', 'aten.scatter.value']), 2);
});

test('every op in the graph has a kernel', async () => {
  const ops = await inPage('graphOps');
  assert.equal(ops.length, 21);
  assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
});

test('all 62 nodes match M3', async () => {
  assert.equal(await testOps(await inPage('graphOps')), 62);
});

test('empty output does not dispatch', async () => {
  const got = await inPage('runSynthetic', 'aten.full_like.default', [ref('x'), 0], { dtype: 'float32', shape: [0, 3] },
    { x: t('float32', [0, 3], []) });
  assert.deepEqual(got.shape, [0, 3]);
  assert.equal(got.data.length, 0);
});
