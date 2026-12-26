// Transformer kernels: every node of the real traced transformer graphs against M3, plus edge cases.
import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';
import { compareTensors } from './compare.js';

after(closeBrowser);

const ref = (name) => ({ ref: name });
const t = (dtype, shape, values) => ({ dtype, shape, values });
const f32 = (shape) => ({ dtype: 'float32', shape });
const close = (got, want, label) => assert.equal(compareTensors(got, { dtype: got.dtype, shape: got.shape, data: want }, label), null);

const NODES = { gpt_tiny: 490, gpt_tiny_adamw: 997, gpt_tiny_muon: 1325, transformer_zoo: 865 };
for (const [fixture, count] of Object.entries(NODES)) {
  test(`real nodes: ${fixture}, every node matches M3`, async () => {
    const { count: ran, failures } = await inPage('runRealNodes', await inPage('graphOps', fixture), fixture);
    assert.deepEqual(failures, []);
    assert.equal(ran, count);
  });
}

test('index_put accumulates repeated indices (embedding backward: every batch repeats characters)', async () => {
  const got = await inPage('runSynthetic', 'aten.index_put.default', [ref('x'), [ref('i')], ref('v'), true], f32([3, 2]),
    { x: t('float32', [3, 2], [1, 1, 1, 1, 1, 1]), i: t('int64', [4], [2, 2, 2, 0]), v: t('float32', [4, 2], [1, 2, 3, 4, 5, 6, 7, 8]) });
  close(got, [8, 9, 1, 1, 10, 13], 'index_put');
});

test('index_put counts a negative index from the end', async () => {
  const got = await inPage('runSynthetic', 'aten.index_put.default', [ref('x'), [ref('i')], ref('v'), true], f32([3, 2]),
    { x: t('float32', [3, 2], [0, 0, 0, 0, 0, 0]), i: t('int64', [3], [-1, 0, -3]), v: t('float32', [3, 2], [1, 2, 3, 4, 5, 6]) });
  close(got, [8, 10, 0, 0, 1, 2], 'index_put');
});

test('index_put without accumulate is refused', async () => {
  await assert.rejects(inPage('runSynthetic', 'aten.index_put.default', [ref('x'), [ref('i')], ref('v'), false], f32([3, 2]),
    { x: t('float32', [3, 2], [0, 0, 0, 0, 0, 0]), i: t('int64', [1], [0]), v: t('float32', [1, 2], [1, 2]) }), /accumulate/);
});

test('layer norm: a constant row stays finite; weight and bias may be absent', async () => {
  const outs = [{ name: 'y', ...f32([2, 4]) }, { name: 'mean', ...f32([2, 1]) }, { name: 'rstd', ...f32([2, 1]) }];
  const x = t('float32', [2, 4], [3, 3, 3, 3, 1, 2, 3, 4]);
  const [y, mean, rstd] = await inPage('runSynthetic', 'aten.native_layer_norm.default', [ref('x'), [4], null, null, 1e-5], outs, { x });
  const r = 1 / Math.sqrt(1.25 + 1e-5);
  close(y, [0, 0, 0, 0, -1.5 * r, -0.5 * r, 0.5 * r, 1.5 * r], 'y');
  close(mean, [3, 2.5], 'mean');
  close(rstd, [1 / Math.sqrt(1e-5), r], 'rstd');
  const [scaled] = await inPage('runSynthetic', 'aten.native_layer_norm.default', [ref('x'), [4], ref('w'), ref('b'), 1e-5],
    [outs[0], null, null], { x, w: t('float32', [4], [1, 2, 3, 4]), b: t('float32', [4], [1, 1, 1, 1]) });
  close(scaled, [1, 1, 1, 1, 1 - 1.5 * r, 1 - r, 1 + 1.5 * r, 1 + 6 * r], 'scaled');
});

for (const log of [false, true]) {
  const name = log ? 'log_softmax' : 'softmax';
  test(`${name}: rows of 1, 3, 64, 65 and 300 (longer than a workgroup), a middle dim, and 70,000 rows`, async () => {
    const cases = [[[5, 1], -1], [[5, 3], -1], [[7, 64], -1], [[4, 65], 1], [[3, 300], -1], [[3, 7, 5], 1], [[2, 9, 4, 6], -2], [[70000, 2], -1]];
    for (const [shape, dim] of cases) {
      const err = await inPage('softmaxCase', { shape, dim, log });
      assert.ok(err <= 1e-5, `${name} ${JSON.stringify(shape)} dim ${dim}: error ${err}`);
    }
  });
}

test('softmax and log_softmax of a row filled with float32 min (a fully masked row, Hugging Face style) are uniform', async () => {
  const min = -3.4028234663852886e38; // torch.finfo(torch.float32).min
  const x = { x: t('float32', [2, 4], [min, min, min, min, 0, 1, 2, 3]) };
  const sm = await inPage('runSynthetic', 'aten._softmax.default', [ref('x'), -1, false], f32([2, 4]), x);
  const e = [0, 1, 2, 3].map((v) => Math.exp(v - 3)), z = e.reduce((p, q) => p + q, 0);
  close(sm, [0.25, 0.25, 0.25, 0.25, ...e.map((v) => v / z)], 'softmax');
  const lsm = await inPage('runSynthetic', 'aten._log_softmax.default', [ref('x'), -1, false], f32([2, 4]), x);
  close(lsm, [...Array(4).fill(Math.log(0.25)), ...[0, 1, 2, 3].map((v) => v - 3 - Math.log(z))], 'log_softmax');
});

test('softmax: a row masked to one entry, and huge logits', async () => {
  const got = await inPage('runSynthetic', 'aten._softmax.default', [ref('x'), -1, false], f32([2, 4]),
    { x: t('float32', [2, 4], [-Infinity, -Infinity, 0, -Infinity, 1000, 1000, -1000, 999]) });
  const e = Math.exp(-1);
  close(got, [0, 0, 1, 0, 1 / (2 + e), 1 / (2 + e), 0, e / (2 + e)], 'softmax');
});

for (const matmul of ['tiled', 'reg8']) {
  test(`bmm (${matmul}): sizes off the tile, every transposed-operand combination`, async () => {
    for (const [B, M, K, N] of [[3, 5, 7, 9], [2, 65, 17, 130], [1, 1, 1, 1]]) {
      for (const [ta, tb] of [[false, false], [true, false], [false, true], [true, true]]) {
        const err = await inPage('bmmCase', { B, M, K, N, ta, tb, matmul });
        assert.ok(err <= 1e-5, `bmm ${B}x${M}x${K}x${N} ta=${ta} tb=${tb}: error ${err}`);
      }
    }
  });

  test(`bmm (${matmul}) split-K: partial sums per batch entry add up`, async () => {
    for (const [B, M, K, N, split] of [[2, 65, 300, 130, 3], [3, 5, 7, 9, 2]]) {
      for (const [ta, tb] of [[false, false], [true, false], [false, true], [true, true]]) {
        const err = await inPage('bmmCase', { B, M, K, N, ta, tb, matmul, split });
        assert.ok(err <= 1e-5, `bmm ${B}x${M}x${K}x${N} split ${split} ta=${ta} tb=${tb}: error ${err}`);
      }
    }
  });
}

test('embedding looks rows up by index', async () => {
  const got = await inPage('runSynthetic', 'aten.embedding.default', [ref('w'), ref('i')], f32([2, 2, 2]),
    { w: t('float32', [3, 2], [0, 1, 10, 11, 20, 21]), i: t('int64', [2, 2], [2, 0, 1, 2]) });
  close(got, [20, 21, 0, 1, 10, 11, 20, 21], 'embedding');
});

test('split into unequal sizes along a middle dim, and select', async () => {
  const x = t('float32', [2, 3, 2], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  const [a, b] = await inPage('runSynthetic', 'aten.split_with_sizes.default', [ref('x'), [1, 2], 1],
    [{ name: 'a', ...f32([2, 1, 2]) }, { name: 'b', ...f32([2, 2, 2]) }], { x });
  close(a, [0, 1, 6, 7], 'split a');
  close(b, [2, 3, 4, 5, 8, 9, 10, 11], 'split b');
  const [, last] = await inPage('runSynthetic', 'aten.split.Tensor', [ref('x'), 2, 1], [null, { name: 'last', ...f32([2, 1, 2]) }], { x });
  close(last, [4, 5, 10, 11], 'split.Tensor remainder');
  close(await inPage('runSynthetic', 'aten.select.int', [ref('x'), 1, -1], f32([2, 2]), { x }), [4, 5, 10, 11], 'select');
});

test('arange with a step, full, pow.Scalar with exponent 0, sqrt, bool logic', async () => {
  const ar = await inPage('runSynthetic', 'aten.arange.start_step', [2, 11, 3], { dtype: 'int64', shape: [3] });
  assert.deepEqual(ar.data, [2, 5, 8]);
  const fl = await inPage('runSynthetic', 'aten.full.default', [[2, 2], { float: '-inf' }], f32([2, 2]), {}, { dtype: { dtype: 'float32' } });
  assert.deepEqual(fl.data, [-Infinity, -Infinity, -Infinity, -Infinity]);
  close(await inPage('runSynthetic', 'aten.pow.Scalar', [0.9, ref('e')], f32([3]), { e: t('float32', [3], [0, 1, 2]) }), [1, 0.9, 0.81], 'pow');
  close(await inPage('runSynthetic', 'aten.sqrt.default', [ref('x')], f32([2]), { x: t('float32', [2], [4, 0]) }), [2, 0], 'sqrt');
  const b = (v) => t('bool', [4], v);
  const bool4 = { dtype: 'bool', shape: [4] };
  const run = async (op, args, inputs) => (await inPage('runSynthetic', op, args, bool4, inputs)).data;
  assert.deepEqual(await run('aten.bitwise_not.default', [ref('a')], { a: b([1, 0, 1, 0]) }), [0, 1, 0, 1]);
  assert.deepEqual(await run('aten.logical_not.default', [ref('a')], { a: b([1, 0, 1, 0]) }), [0, 1, 0, 1]);
  assert.deepEqual(await run('aten.bitwise_and.Tensor', [ref('a'), ref('c')], { a: b([1, 1, 0, 0]), c: b([1, 0, 1, 0]) }), [1, 0, 0, 0]);
  assert.deepEqual(await run('aten.logical_and.default', [ref('a'), ref('c')], { a: b([1, 1, 0, 0]), c: b([1, 0, 1, 0]) }), [1, 0, 0, 0]);
  assert.deepEqual(await run('aten.eq.Scalar', [ref('x'), 0], { x: t('float32', [4], [0, 1, -0, 2]) }), [1, 0, 1, 0]);
});
