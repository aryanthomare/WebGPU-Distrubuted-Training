// The kernels added for the wider operation coverage, at values where they could go wrong (the whole graphs of
// host/models/op_cases.py run in ops-families.test.js).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

const ref = (name) => ({ ref: name });
const t = (dtype, shape, values) => ({ dtype, shape, values });
/** One kernel: arrays among `args` are 1-D tensors (or pass { shape, values }), the rest literals; dims go in as { dims }. */
async function run(op, args, out, dtype = 'float32') {
  const inputs = {};
  const wire = args.map((v, k) => {
    const list = Array.isArray(v) && typeof v[0] === 'number'; // (an array has a `values` method of its own)
    if (v?.dims) return v.dims;
    if (!list && !v?.shape) return v;
    inputs[`x${k}`] = list ? t(dtype, [v.length], v) : { dtype, ...v };
    return ref(`x${k}`);
  });
  return inPage('runSynthetic', `aten.${op}`, wire, out, inputs);
}
const value = (v) => (typeof v === 'string' ? Number(v.replace('inf', 'Infinity')) : v);
const near = (got, want, tol) => want.map(value).forEach((w, k) => assert.ok(
  Object.is(got[k], w) || got[k] === w || Math.abs(got[k] - w) <= tol * (1 + Math.abs(w)), `[${k}]: got ${got[k]}, want ${w}`));

// expected values in float64 from PyTorch (ops-maths.json)
const MATHS = JSON.parse(readFileSync(new URL('./ops-maths.json', import.meta.url)));
for (const [op, [args, want]] of Object.entries(MATHS)) {
  test(`${op} at its awkward values`, async () => {
    near((await run(op, args, { dtype: 'float32', shape: [want.length] })).data, want, 2e-6);
  });
}

test('remainder of whole numbers takes the sign of the divisor', async () => {
  assert.deepEqual((await run('remainder.Scalar', [[-5, 5, -6, 0], 3], { dtype: 'int64', shape: [4] }, 'int64')).data, [1, 2, 0, 0]);
  assert.deepEqual((await run('remainder.Scalar', [[-5, 5, -6, 0], -3], { dtype: 'int64', shape: [4] }, 'int64')).data, [-2, -1, 0, 0]);
});

// ---- sorting and running reductions ----
const nanLast = (a, b) => (Number.isNaN(a) ? (Number.isNaN(b) ? 0 : 1) : Number.isNaN(b) ? -1 : a - b);
for (const [rows, len, axis] of [[1, 1, 1], [3, 2, 1], [5, 7, 1], [2, 64, 1], [3, 65, 1], [2, 1000, 1], [4, 300, 0], [70000, 3, 1]]) {
  test(`sort of ${rows} rows of ${len} along dim ${axis}: values and stable positions, both ways, with ties and NaN`, async () => {
    let seed = 7;
    const next = () => { seed = (seed * 48271) % 2147483647; return seed; };
    const row = () => Array.from({ length: len }, () => (next() % 40 === 0 ? NaN : (next() % (len > 2 ? 23 : 5)) - 7)); // many ties
    const table = Array.from({ length: rows }, row);
    const flat = (byRow) => (axis ? byRow.flat() : byRow[0].flatMap((_, j) => byRow.map((r) => r[j])));
    const shape = axis ? [rows, len] : [len, rows];
    for (const descending of [false, true]) {
      const order = table.map((r) => [...r.keys()].sort((a, b) => (descending ? nanLast(r[b], r[a]) : nanLast(r[a], r[b])) || a - b));
      const [values, positions] = await inPage('runSynthetic', 'aten.sort.stable', [ref('x')],
        [{ name: 'v', dtype: 'float32', shape }, { name: 'p', dtype: 'int64', shape }], { x: t('float32', shape, flat(table)) },
        { stable: true, dim: axis ? -1 : 0, descending });
      assert.deepEqual(positions.data, flat(order));
      assert.deepEqual(values.data, flat(order.map((o, k) => o.map((j) => table[k][j]))));
    }
  });
}

test('running reductions along a row and along a column; cummax and cummin take the latest of equal values and keep a NaN', async () => {
  const x = { shape: [2, 4], values: [3, 1, 3, -2, 0.5, NaN, 2, 1] }, f = (shape) => ({ dtype: 'float32', shape });
  assert.deepEqual((await run('cumsum.default', [x, -1], f([2, 4]))).data, [3, 4, 7, 5, 0.5, NaN, NaN, NaN]);
  assert.deepEqual((await run('cumprod.default', [{ shape: [2, 3], values: [1, 2, 3, 4, 5, 6] }, 0], f([2, 3]))).data, [1, 2, 3, 4, 10, 18]);
  const outs = [{ name: 'v', ...f([2, 4]) }, { name: 'p', dtype: 'int64', shape: [2, 4] }];
  let [v, p] = await run('cummax.default', [x, 1], outs);
  assert.deepEqual([v.data, p.data], [[3, 3, 3, 3, 0.5, NaN, NaN, NaN], [0, 0, 2, 2, 0, 1, 1, 1]]);
  [v, p] = await run('cummin.default', [x, 1], outs);
  assert.deepEqual([v.data, p.data], [[3, 1, 1, -2, 0.5, NaN, NaN, NaN], [0, 1, 1, 3, 0, 1, 1, 1]]);
  near((await run('logcumsumexp.default', [{ shape: [4], values: [-Infinity, -Infinity, 0, 100] }, 0], f([4]))).data, [-Infinity, -Infinity, 0, 100], 1e-6);
});

test('argmax, max.dim and amin: the first of equal values, NaN wins, all -inf gives position 0', async () => {
  const x = { shape: [4, 3], values: [1, 5, 5, NaN, 9, NaN, -Infinity, -Infinity, -Infinity, -3, -7, -7] };
  assert.deepEqual((await run('argmax.default', [x, -1], { dtype: 'int64', shape: [4] })).data, [1, 0, 0, 0]);
  assert.deepEqual((await run('argmin.default', [x, -1, true], { dtype: 'int64', shape: [4, 1] })).data, [0, 0, 0, 1]);
  const [v, p] = await run('max.dim', [x, 0], [{ name: 'v', dtype: 'float32', shape: [3] }, { name: 'p', dtype: 'int64', shape: [3] }]);
  assert.deepEqual([v.data, p.data], [[NaN, 9, NaN], [1, 1, 1]]);
  assert.deepEqual((await run('amin.default', [x, { dims: [1] }], { dtype: 'float32', shape: [4] })).data, [1, NaN, -Infinity, -7]);
  assert.deepEqual((await run('prod.dim_int', [x, 1], { dtype: 'float32', shape: [4] })).data, [25, NaN, -Infinity, -147]);
});

// ---- writing through an index ----
test('the scatter family: repeats, a source larger than the index, and leaving x out of the reduction', async () => {
  const inputs = { x: t('float32', [2, 3], [1, 2, 3, 4, 5, 6]), i: t('int64', [2, 2], [0, 0, 2, 1]), s: t('float32', [2, 3], [10, 20, 99, 30, 40, 99]) };
  const go = async (op, rest = [], kwargs = {}) => (await inPage('runSynthetic', `aten.${op}`, [ref('x'), 1, ref('i'), ref('s'), ...rest],
    { dtype: 'float32', shape: [2, 3] }, inputs, kwargs)).data;
  assert.deepEqual(await go('scatter.src'), [20, 2, 3, 4, 40, 30]);
  assert.deepEqual(await go('scatter_add.default'), [31, 2, 3, 4, 45, 36]);
  near(await go('scatter_reduce.two', ['mean']), [31 / 3, 2, 3, 4, 22.5, 18], 1e-6);
  assert.deepEqual(await go('scatter_reduce.two', ['mean'], { include_self: false }), [15, 2, 3, 4, 40, 30]);
  assert.deepEqual(await go('scatter_reduce.two', ['prod'], { include_self: false }), [200, 2, 3, 4, 40, 30]);
  assert.deepEqual(await go('scatter_reduce.two', ['amin']), [1, 2, 3, 4, 5, 6]);
});

test('index_put without accumulation: the last of repeated rows stays, negative rows count from the end', async () => {
  const got = await inPage('runSynthetic', 'aten.index_put.default', [ref('x'), [ref('i')], ref('v'), false], { dtype: 'float32', shape: [3, 2] },
    { x: t('float32', [3, 2], [1, 2, 3, 4, 5, 6]), i: t('int64', [3], [0, -1, 0]), v: t('float32', [3, 2], [7, 7, 8, 8, 9, 9]) });
  assert.deepEqual(got.data, [9, 9, 3, 4, 8, 8]);
});

test('flip along one and two dims', async () => {
  const x = { shape: [2, 3], values: [1, 2, 3, 4, 5, 6] };
  assert.deepEqual((await run('flip.default', [x, { dims: [-1] }], { dtype: 'float32', shape: [2, 3] })).data, [3, 2, 1, 6, 5, 4]);
  assert.deepEqual((await run('flip.default', [x, { dims: [0, 1] }], { dtype: 'float32', shape: [2, 3] })).data, [6, 5, 4, 3, 2, 1]);
});

test('permute with dims counted from the end', async () => {
  const x = { shape: [1, 2, 3], values: [1, 2, 3, 4, 5, 6] };
  assert.deepEqual((await run('permute.default', [x, { dims: [0, -1, -2] }], { dtype: 'float32', shape: [1, 3, 2] })).data, [1, 4, 2, 5, 3, 6]);
});
