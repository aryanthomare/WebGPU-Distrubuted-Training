import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { KERNELS } from '../kernels/index.js';
import { closeBrowser, evaluate, inPage } from './browser.js';
import { compareTensors, dropMaskRef, threefryRef } from './compare.js';

after(closeBrowser);

/** Run every real graph node whose op is in `ops` on the GPU (in Chrome) and compare with M3's recorded output. */
async function testOps(ops, fixture = 'spiral_mlp') {
  const { count, failures } = await inPage('runRealNodes', ops, fixture);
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

test('real nodes: dropout masks equal M3 bit for bit', async () => {
  assert.equal(await testOps(['wgdt.dropout_mask.default'], 'gpt_tiny_dropout'), 7); // a negative seed in the fixture
});

test('dropout mask: a negative seed and a step past 2^31 match the JS reference', async () => {
  assert.deepEqual(threefryRef(0, 0, 0, 0), [0x6b200159, 0x99ba4efe]); // Random123's vectors check the reference
  assert.deepEqual(threefryRef(0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff), [0x1cb996fc, 0xbb002be7]);
  assert.deepEqual(threefryRef(0x13198a2e, 0x03707344, 0x243f6a88, 0x85a308d3), [0xc4923a9c, 0x483df7a0]);
  const scale = Math.fround(256 / 179); // p = 0.3: t = 77
  const got = await inPage('runSynthetic', 'wgdt.dropout_mask.default', [ref('seed'), ref('step'), [64], 0.3, 2, 77, scale],
    { dtype: 'float32', shape: [64] }, { seed: t('int32', [], [-1]), step: t('int32', [], [-2147483643]) });
  assert.deepEqual(got.data, dropMaskRef(-1, -2147483643, 64, 2, 77, scale));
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

// review fixes
test('sub honours alpha; unknown kwargs are refused, not ignored', async () => {
  const got = await inPage('runSynthetic', 'aten.sub.Tensor', [ref('a'), ref('b')], { dtype: 'float32', shape: [2] },
    { a: t('float32', [2], [1, 2]), b: t('float32', [2], [1, 2]) }, { alpha: 2 });
  assert.deepEqual(got.data, [-1, -2]);
  await assert.rejects(inPage('runSynthetic', 'aten.div.Tensor', [ref('a'), ref('b')], { dtype: 'float32', shape: [2] },
    { a: t('float32', [2], [1, 2]), b: t('float32', [2], [1, 2]) }, { rounding_mode: 'floor' }), /unsupported kwarg/);
});

test('_to_copy to bool gives 0/1', async () => {
  const f = await inPage('runSynthetic', 'aten._to_copy.default', [ref('x')], { dtype: 'bool', shape: [3] },
    { x: t('float32', [3], [0.5, -1, 0]) }, { dtype: { dtype: 'bool' } });
  assert.deepEqual(f.data, [1, 1, 0]);
  const i = await inPage('runSynthetic', 'aten._to_copy.default', [ref('x')], { dtype: 'bool', shape: [3] },
    { x: t('int64', [3], [-1, 2, 0]) }, { dtype: { dtype: 'bool' } });
  assert.deepEqual(i.data, [1, 1, 0]);
});

test('runNode leaves no error scope behind when it throws', async () => {
  const leftover = await evaluate(async () => {
    const { getDevice, runNode } = await import('/device/gpu.js');
    const device = await getDevice();
    const node = { name: 'n', op: 'aten.neg.default', args: [{ ref: 'missing' }], kwargs: {}, out: { dtype: 'float32', shape: [1] } };
    try { await runNode(device, node, new Map(), () => ({ dtype: 'float32', shape: [1] })); } catch { /* expected */ }
    try { await device.popErrorScope(); return 'a scope was left behind'; } catch { return 'none'; }
  });
  assert.equal(leftover, 'none');
});

test('an uncaught error in the page fails the next call', async () => {
  await evaluate(() => { setTimeout(() => { throw new Error('boom in page'); }, 0); });
  await new Promise((r) => setTimeout(r, 200));
  await assert.rejects(inPage('graphOps'), /boom in page/);
});

test('empty output does not dispatch', async () => {
  const got = await inPage('runSynthetic', 'aten.full_like.default', [ref('x'), 0], { dtype: 'float32', shape: [0, 3] },
    { x: t('float32', [0, 3], []) });
  assert.deepEqual(got.shape, [0, 3]);
  assert.equal(got.data.length, 0);
});

// mnist-mlp (784 -> 128 -> ReLU -> 10): the full-size graph, with relu and its backward mask
test('mnist graph: every op has a kernel and all nodes match M3', async () => {
  const ops = await inPage('graphOps', 'mnist_mlp');
  assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
  assert.ok(await testOps(['aten.relu.default', 'aten.le.Scalar'], 'mnist_mlp') >= 2);
  assert.ok(await testOps(ops, 'mnist_mlp') > 60);
});

test('relu and le at zero, negatives and extremes', async () => {
  const x = { x: t('float32', [5], [-3, -1e-30, 0, 2.5, 1e30]) };
  const r = await inPage('runSynthetic', 'aten.relu.default', [ref('x')], { dtype: 'float32', shape: [5] }, x);
  assert.deepEqual(r.data, [0, 0, 0, 2.5, 1e30].map(Math.fround));
  const le = await inPage('runSynthetic', 'aten.le.Scalar', [ref('x'), 0], { dtype: 'bool', shape: [5] }, x);
  assert.deepEqual(le.data, [1, 1, 1, 0, 0]);
});

// CNNs: graph version 2 (multi-output nodes), convolution and pooling
test('mnist cnn graph: every op has a kernel and all values match M3', async () => {
  const ops = await inPage('graphOps', 'mnist_cnn');
  assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
  assert.ok(await testOps(ops, 'mnist_cnn') > 60);
});

test('max pool picks the first of tied maxima and keeps NaN', async () => {
  const out = [
    { name: 'v', dtype: 'float32', shape: [1, 1, 1, 2] }, { name: 'i', dtype: 'int64', shape: [1, 1, 1, 2] }];
  const [v, i] = await inPage('runSynthetic', 'aten.max_pool2d_with_indices.default', [ref('x'), [2, 2], [2, 2]], out,
    { x: t('float32', [1, 1, 2, 4], [1, 3, 3, 0, 5, 5, 2, NaN]) });
  assert.equal(v.data[0], 5);
  assert.ok(Number.isNaN(v.data[1]));
  assert.deepEqual(i.data, [4, 7]); // torch: first 5 (row 1, col 0), and the NaN
  const [, tie] = await inPage('runSynthetic', 'aten.max_pool2d_with_indices.default', [ref('x'), [2, 2], [2, 2]],
    [{ name: 'v', dtype: 'float32', shape: [1, 1, 1, 1] }, { name: 'i', dtype: 'int64', shape: [1, 1, 1, 1] }],
    { x: t('float32', [1, 1, 2, 2], [7, 7, 7, 7]) });
  assert.deepEqual(tie.data, [0]);
});

test('a transposed convolution is refused (the exporter rewrites it)', async () => {
  const x = { x: t('float32', [1, 1, 4, 4], new Array(16).fill(1)), w: t('float32', [1, 1, 2, 2], [1, 1, 1, 1]) };
  await assert.rejects(inPage('runSynthetic', 'aten.convolution.default',
    [ref('x'), ref('w'), null, [1, 1], [0, 0], [1, 1], true, [0, 0], 1], { dtype: 'float32', shape: [1, 1, 5, 5] }, x),
  /transposed/);
});

// the CNN zoo: one graph using every supported CNN building block (docs/assumptions.md, "CNNs")
const CNN_OPS = ['convolution.default', 'convolution_backward.default', 'max_pool2d_with_indices.default',
  'max_pool2d_with_indices_backward.default', 'avg_pool2d.default', 'avg_pool2d_backward.default', 'cat.default',
  'slice.Tensor', 'expand.default', 'mean.dim', 'add.Tensor', 'div.Scalar', 'clamp.default', 'gt.Scalar',
  'ge.Scalar', 'lt.Scalar', 'bitwise_or.Tensor', 'erf.default', 'log1p.default', 'sigmoid.default', 'elu.default',
  'gelu.default', 'leaky_relu.default', 'hardtanh.default'].map((o) => `aten.${o}`);

test('cnn zoo: every op has a kernel and all values match M3', async () => {
  const ops = await inPage('graphOps', 'cnn_zoo');
  assert.deepEqual(CNN_OPS.filter((op) => !ops.includes(op)), []);
  assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
  assert.ok(await testOps(ops, 'cnn_zoo') > 100);
});

test('erf and log1p are accurate where WGSL has no built-in', async () => {
  const xs = [-3, -0.5, 0, 0.5, 1, 2];
  const erf = await inPage('runSynthetic', 'aten.erf.default', [ref('x')], { dtype: 'float32', shape: [6] },
    { x: t('float32', [6], xs) });
  [-0.9999779095, -0.5204998778, 0, 0.5204998778, 0.8427007929, 0.9953222650]
    .forEach((want, k) => assert.ok(Math.abs(erf.data[k] - want) <= 2e-7, `erf(${xs[k]}) = ${erf.data[k]}`));
  const ls = [1e-7, 1e-3, 1, -0.5];
  const l1p = await inPage('runSynthetic', 'aten.log1p.default', [ref('x')], { dtype: 'float32', shape: [4] },
    { x: t('float32', [4], ls) });
  [9.9999995e-8, 9.995003e-4, 0.6931472, -0.6931472]
    .forEach((want, k) => assert.ok(Math.abs(l1p.data[k] - want) <= 1e-6 * Math.abs(want), `log1p(${ls[k]}) = ${l1p.data[k]}`));
});

test('cat refuses more than 7 inputs', async () => {
  const ins = Object.fromEntries([...Array(8).keys()].map((k) => [`a${k}`, t('float32', [1], [k])]));
  await assert.rejects(inPage('runSynthetic', 'aten.cat.default', [Object.keys(ins).map(ref), 0],
    { dtype: 'float32', shape: [8] }, ins), /at most 7/);
});

test("the device agent's IndexedDB store: missing is null, a value round-trips, no IndexedDB is a no-op", async () => {
  assert.deepEqual(await inPage('idbStoreCase'), { missing: null, back: { kernel: 'reg8' }, blocked: null });
});

test('a split sum equals the float64 sum', async () => {
  for (const c of [{ shape: [48, 64, 128], dims: [0, 1] }, { shape: [3072], dims: [] }, { shape: [1000, 7], dims: [0] },
    { shape: [96, 32, 64], dims: [0, 1], viewInput: true }]) {
    const { nodes, err } = await inPage('splitSumCase', c);
    assert.ok(nodes >= (c.viewInput ? 4 : 3), `${JSON.stringify(c)}: ${nodes} nodes (not split)`);
    assert.ok(err <= 1e-5, `${JSON.stringify(c)}: error ${err}`);
  }
});

test('a fused one-element operand gives the same value at every element', async () => {
  assert.ok(await inPage('fusedScalarCase') <= 1e-6);
});

test('slice_scatter writes src into the sliced positions (the backward of x[:, a:b])', async () => {
  const got = await inPage('runSynthetic', 'aten.slice_scatter.default', [ref('x'), ref('src'), 1, 1, 4, 2],
    { dtype: 'float32', shape: [1, 4, 3] },
    { x: t('float32', [1, 4, 3], [...Array(12).keys()]), src: t('float32', [1, 2, 3], [-1, -2, -3, -4, -5, -6]) });
  assert.deepEqual(got.data, [0, 1, 2, -1, -2, -3, 6, 7, 8, -4, -5, -6]); // torch, with step 2
});

test('real nodes: bench_mlp, every node', async () => {
  const ops = await inPage('graphOps', 'bench_mlp');
  assert.equal(await testOps(ops, 'bench_mlp'), 127);
});

// performance sub-project: 2-D dispatch
test('dispatch fits any element count into a 2-D grid of workgroups', async () => {
  const { dispatch } = await import('../kernels/wgsl.js');
  assert.deepEqual(dispatch(1), [1, 1]);
  assert.deepEqual(dispatch(64), [1, 1]);
  assert.deepEqual(dispatch(65), [2, 1]);
  const [x, y] = dispatch(5_000_000);
  assert.ok(y > 1 && x <= 65535 && y <= 65535 && x * y * 64 >= 5_000_000, `${x} x ${y}`);
  const [bx, by] = dispatch(25_165_824); // bench_mlp's hidden values: 16,384 x 1,536
  assert.ok(bx <= 65535 && by <= 65535 && bx * by * 64 >= 25_165_824);
});

test('a kernel with more than 4.19M elements (one 1-D dispatch) is right everywhere', async () => {
  const n = 5_000_000;
  assert.deepEqual(await inPage('bigKernel', n), { wrong: 0, length: n, last: 2 * ((n - 1) % 1000) });
});

// performance sub-project: matmul kernels (64x64 output tiles, K in blocks of 16): tiled (4x4 outputs per thread)
// and reg8 (8x8 per thread); the runtime picks one per shape (autotune.js)
for (const matmul of ['tiled', 'reg8']) {
  test(`${matmul} matmul: sizes that are not multiples of the tile, with every transposed-operand combination`, async () => {
    const sizes = [[1, 1, 1], [3, 5, 7], [64, 16, 64], [65, 17, 130], [8, 1, 10], [130, 300, 65]];
    for (const [M, K, N] of sizes) {
      for (const [ta, tb] of [[false, false], [true, false], [false, true], [true, true]]) {
        const err = await inPage('matmulCase', { M, K, N, ta, tb, matmul });
        assert.ok(err <= 1e-5, `mm ${M}x${K}x${N} ta=${ta} tb=${tb}: error ${err}`);
      }
    }
  });

  test(`${matmul} matmul: addmm adds a row bias, also with transposed operands`, async () => {
    for (const [ta, tb] of [[false, false], [false, true], [true, true]]) {
      const err = await inPage('matmulCase', { M: 70, K: 33, N: 65, ta, tb, bias: true, matmul });
      assert.ok(err <= 1e-5, `addmm ta=${ta} tb=${tb}: error ${err}`);
    }
  });

  test(`${matmul} matmul split-K: partial sums over K chunks add up, including uneven and empty chunks`, async () => {
    for (const [M, K, N, split] of [[65, 300, 130, 2], [8, 1000, 10, 6], [3, 7, 5, 6], [70, 33, 65, 3]]) {
      for (const [ta, tb] of [[false, false], [true, false], [false, true], [true, true]]) {
        const err = await inPage('matmulCase', { M, K, N, ta, tb, matmul, split });
        assert.ok(err <= 1e-5, `mm ${M}x${K}x${N} split ${split} ta=${ta} tb=${tb}: error ${err}`);
      }
    }
  });

  test(`${matmul} matmul: a very long inner dimension (a weight gradient over 16,384 rows)`, async () => {
    const err = await inPage('matmulCase', { M: 4, K: 16384, N: 4, ta: true, matmul });
    assert.ok(err <= 1e-4, `error ${err}`);
  });
}

// ---- basic maths (host/models/zoo.py, ops_zoo) ----

/** One synthetic kernel over float32 (or `dtype`) operands: numbers are literal arguments, arrays are tensors. */
async function maths(op, operands, { dtype = 'float32', out = dtype, shape } = {}) {
  const inputs = {}, args = operands.map((v, k) => {
    if (!Array.isArray(v)) return v;
    inputs[`x${k}`] = t(dtype, [v.length], v);
    return ref(`x${k}`);
  });
  const n = operands.find(Array.isArray).length;
  return (await inPage('runSynthetic', `aten.${op}`, args, { dtype: out, shape: shape ?? [n] }, inputs)).data;
}
const near = (got, want, rel = 1e-6) => want.forEach((w, k) => assert.ok(Object.is(got[k], w) || got[k] === w
  || (Number.isNaN(w) && Number.isNaN(got[k])) || Math.abs(got[k] - w) <= rel * Math.abs(w), `[${k}]: got ${got[k]}, want ${w}`));

test('tensor powers: integer powers of negative numbers, roots, and the general case', async () => {
  const xs = [-3, -0.5, 2, 4];
  near(await maths('pow.Tensor_Scalar', [xs, 2]), [9, 0.25, 4, 16]);
  near(await maths('pow.Tensor_Scalar', [xs, 3]), [-27, -0.125, 8, 64]);
  near(await maths('pow.Tensor_Scalar', [xs, -1]), [-1 / 3, -2, 0.5, 0.25]);
  near(await maths('pow.Tensor_Scalar', [xs, 0]), [1, 1, 1, 1]);
  near(await maths('pow.Tensor_Scalar', [xs, 7]), [-2187, -0.0078125, 128, 16384], 1e-5);
  near(await maths('pow.Tensor_Scalar', [xs, 0.5]), [NaN, NaN, Math.SQRT2, 2]);
  near(await maths('pow.Tensor_Scalar', [[...xs, 0], 1.7]), [NaN, NaN, 2 ** 1.7, 4 ** 1.7, 0], 1e-5);
  near(await maths('pow.Tensor_Scalar', [[-3, 2], 2], { dtype: 'int64' }), [9, 4]);
});

test('abs, sign, log, reciprocal, expm1 and fmod', async () => {
  near(await maths('abs.default', [[-2.5, 0, 3]]), [2.5, 0, 3]);
  near(await maths('abs.default', [[-7, 7]], { dtype: 'int64' }), [7, 7]);
  near(await maths('sign.default', [[-2.5, 0, 3]]), [-1, 0, 1]);
  near(await maths('log.default', [[1e-3, 1, 10, 0, -1]]), [Math.log(1e-3), 0, Math.log(10), -Infinity, NaN], 1e-5);
  near(await maths('reciprocal.default', [[-2, 4]]), [-0.5, 0.25]);
  near(await maths('expm1.default', [[1e-7, -1e-3, 0.09, 1, -5]]), [1e-7, -1e-3, 0.09, 1, -5].map(Math.fround).map(Math.expm1), 2e-6);
  near(await maths('fmod.Scalar', [[-5, 5, 7.5], 3]), [-2, 2, 1.5]);
});

test('sin and cos are accurate far from 0 (WGSL promises 2^-11, and only within pi)', async () => {
  const xs = [0, 1e-3, -0.7, 1.6, 3.2, -4.8, 100, -1000.5, 8000].map(Math.fround);
  for (const fn of ['sin', 'cos']) {
    const got = await maths(`${fn}.default`, [xs]);
    xs.forEach((x, k) => assert.ok(Math.abs(got[k] - Math[fn](x)) <= 2e-7, `${fn}(${x}): got ${got[k]}, want ${Math[fn](x)}`));
  }
});

test('minimum, maximum and amax keep a NaN; eq and ne treat it as unequal', async () => {
  const a = [1, NaN, 3, -2], b = [2, 0, NaN, -2];
  near(await maths('minimum.default', [a, b]), [1, NaN, NaN, -2]);
  near(await maths('maximum.default', [a, b]), [2, NaN, NaN, -2]);
  assert.deepEqual(await maths('eq.Tensor', [a, b], { out: 'bool' }), [0, 0, 0, 1]);
  assert.deepEqual(await maths('ne.Tensor', [a, a], { out: 'bool' }), [0, 1, 0, 0]);
  const big = [2139095041, 2147483647, -1]; // int bits that look like NaN: compared as whole numbers
  assert.deepEqual(await maths('eq.Tensor', [big, big], { dtype: 'int64', out: 'bool' }), [1, 1, 1]);
  assert.deepEqual(await maths('maximum.default', [big, [1, 1, 1]], { dtype: 'int64' }), [2139095041, 2147483647, 1]);
  const amax = (values, shape, dims, keep, outShape) => inPage('runSynthetic', 'aten.amax.default', [ref('x'), dims, keep],
    { dtype: 'float32', shape: outShape }, { x: t('float32', shape, values) });
  near((await amax([1, 5, -3, -9, NaN, -7, -4, -2, -8], [3, 3], [1], true, [3, 1])).data, [5, NaN, -2]);
  near((await amax([-1, -5, -3, -9], [2, 2], [], false, [])).data, [-1]);
});

const OPS_ZOO = ['abs.default', 'sign.default', 'log.default', 'reciprocal.default', 'expm1.default', 'minimum.default',
  'maximum.default', 'eq.Tensor', 'ne.Tensor', 'pow.Tensor_Scalar', 'fmod.Scalar', 'amax.default'].map((o) => `aten.${o}`);

test('ops zoo: every op has a kernel and all values match M3', async () => {
  const ops = await inPage('graphOps', 'ops_zoo');
  assert.deepEqual(OPS_ZOO.filter((op) => !ops.includes(op)), []);
  assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
  assert.ok(await testOps(ops, 'ops_zoo') > 100);
});

for (const [zoo, nodes] of [['image_zoo', 200], ['sequence_zoo', 400]]) {
  test(`${zoo}: every op has a kernel and all values match M3`, async () => {
    const ops = await inPage('graphOps', zoo);
    assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
    assert.ok(await testOps(ops, zoo) > nodes);
  });
}

test('an integer or bool compared with a number, as in torch; amax of a bool', async () => {
  const run = async (op, x, v) => (await inPage('runSynthetic', `aten.${op}.Scalar`, [ref('x'), v], { dtype: 'bool', shape: x.shape }, { x })).data.map(Number);
  const ints = t('int64', [3], [6, 7, 8]), bools = t('bool', [2], [0, 1]);
  assert.deepEqual(await run('ge', ints, 7.5), [0, 0, 1]);
  assert.deepEqual(await run('gt', ints, 6.5), [0, 1, 1]);
  assert.deepEqual(await run('lt', ints, 7.5), [1, 1, 0]);
  assert.deepEqual(await run('le', ints, 7.5), [1, 1, 0]);
  assert.deepEqual(await run('eq', ints, 7.5), [0, 0, 0]);
  assert.deepEqual(await run('ne', ints, 7.5), [1, 1, 1]);
  assert.deepEqual(await run('ge', ints, 7), [0, 1, 1]);
  assert.deepEqual(await run('gt', bools, 0.5), [0, 1]);
  assert.deepEqual(await run('eq', bools, 2), [0, 0]);
  const any = await inPage('runSynthetic', 'aten.amax.default', [ref('x'), [1], false], { dtype: 'bool', shape: [2] }, { x: t('bool', [2, 2], [0, 0, 0, 1]) });
  assert.deepEqual(any.data.map(Number), [0, 1]);
});
