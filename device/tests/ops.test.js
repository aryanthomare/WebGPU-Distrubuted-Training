// The kernels added for the wider operation coverage, at values where they could go wrong (the whole graphs of
// host/models/op_cases.py run in ops-families.test.js).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, test } from 'node:test';

import { generateNode } from '../gpu.js';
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

// ---- kernels that run in several parts ----
const size = (shape) => shape.reduce((a, b) => a * b, 1);
const random = (n, seed = 5) => Array.from({ length: n }, () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; });
/** How many kernels a node runs as, with inputs given as { name: [dtype, shape] }. */
const partsOf = (op, args, out, inputs, kwargs = {}) => generateNode({ name: 'y', op: `aten.${op}`, args, kwargs, out },
  (r) => ({ dtype: inputs[r][0], shape: inputs[r][1] })).length;

test('index_put with many entries: repeats add up or the last stays, negative rows, rows out of range write nothing', async () => {
  const V = 200, C = 3, n = 3000, f = (shape) => ({ dtype: 'float32', shape });
  const x = random(V * C).map(Math.fround), v = random(n * C, 9).map(Math.fround);
  const rows = random(n, 11).map((u, j) => (j % 500 === 7 ? V + 5 : j % 500 === 8 ? -V - 1 : Math.floor(u * 2 * V) - V));
  for (const add of [true, false]) {
    const want = [...x];
    rows.forEach((r, j) => { if (r >= -V && r < V) for (let c = 0; c < C; c++) { const at = ((r + V) % V) * C + c; want[at] = (add ? want[at] : 0) + v[j * C + c]; } });
    const args = [ref('x'), [ref('i')], ref('v'), add];
    near((await inPage('runSynthetic', 'aten.index_put.default', args, f([V, C]), { x: t('float32', [V, C], x), i: t('int64', [n], rows), v: t('float32', [n, C], v) })).data,
      want, add ? 1e-6 : 0);
    assert.equal(partsOf('index_put.default', args, f([V, C]), { x: ['float32', [V, C]], i: ['int64', [n]], v: ['float32', [n, C]] }), 4);
  }
});

test('entries of one row are added in their own order: crowded rows, long lists and short ones', async () => {
  const V = 4000, n = 40000, f = (shape) => ({ dtype: 'float32', shape }), v = random(n, 21).map((u) => Math.fround(u * 1000 - 500));
  // row 1 gets a quarter of the entries (looked through in full), row 2 about 1,000 (a long list), the others ~7
  const rows = random(n, 8).map((u) => (u < 0.25 ? 1 : u < 0.275 ? 2 : 3 + Math.floor(u * (V - 3))));
  const want = new Float32Array(V);
  rows.forEach((r, j) => { want[r] = Math.fround(want[r] + v[j]); });
  const inputs = { x: t('float32', [V, 1], Array(V).fill(0)), i: t('int64', [n], rows), v: t('float32', [n, 1], v) };
  const got = await inPage('runSynthetic', 'aten.index_put.default', [ref('x'), [ref('i')], ref('v'), true], f([V, 1]), inputs);
  assert.deepEqual(got.data, [...want]); // bit for bit
});

test('the scatter family with many and with few entries, along each dim, with an index smaller than x and than the source', async () => {
  const X = [300, 40], S = [260, 95], f = { dtype: 'float32', shape: null };
  for (const [dim, I, parts] of [[0, [250, 90], 4], [1, [250, 90], 4], [0, [250, 60], 1], [1, [250, 20], 1]]) {
    const flip = (s) => (dim ? s : [s[1], s[0]]), [xs, is, ss] = [X, I, S].map(flip);
    const x = random(size(xs)).map(Math.fround), s = random(size(ss), 3).map(Math.fround), i = random(size(is), 4).map((u) => Math.floor(u * 40));
    const inputs = { x: t('float32', xs, x), i: t('int64', is, i), s: t('float32', ss, s) }, out = { ...f, shape: xs };
    const folds = { add: (a, b) => a + b, last: (a, b) => b, amax: Math.max, amin: Math.min };
    const expected = (fold, keep, mean) => {
      const y = [...x], n = y.map(() => (keep ? 1 : 0));
      for (let a = 0; a < is[0]; a++) for (let b = 0; b < is[1]; b++) {
        const to = i[a * is[1] + b], at = dim ? a * xs[1] + to : to * xs[1] + b, v = s[a * ss[1] + b];
        y[at] = n[at]++ ? folds[fold](y[at], v) : v;
      }
      return mean ? y.map((v, k) => v / Math.max(n[k], 1)) : y;
    };
    const go = async (op, rest = [], kwargs = {}) => (await inPage('runSynthetic', `aten.${op}`, [ref('x'), dim, ref('i'), ref('s'), ...rest], out, inputs, kwargs)).data;
    near(await go('scatter.src'), expected('last', true), 0);
    near(await go('scatter_add.default'), expected('add', true), 1e-6);
    near(await go('scatter_reduce.two', ['mean'], { include_self: false }), expected('add', false, true), 1e-6);
    near(await go('scatter_reduce.two', ['amax'], { include_self: false }), expected('amax', false), 0);
    near(await go('scatter_reduce.two', ['amin']), expected('amin', true), 0);
    assert.equal(partsOf('scatter_add.default', [ref('x'), dim, ref('i'), ref('s')], out, { x: ['float32', xs], i: ['int64', is], s: ['float32', ss] }), parts);
  }
});

test('running sums of long rows run in blocks: any length, any dim, whole numbers, NaN and infinity from where they are on', async () => {
  for (const [shape, dim] of [[[3, 256], 1], [[3, 1000], 1], [[2, 1031], -1], [[5000], 0], [[1031, 4], 0], [[2, 700, 3], 1]]) {
    const d = (dim + shape.length) % shape.length, step = size(shape.slice(d + 1)), len = shape[d];
    for (const dtype of ['float32', 'int64']) {
      const x = random(size(shape)).map((u) => (dtype === 'float32' ? Math.fround(u - 0.4) : Math.floor(u * 100) - 40));
      if (dtype === 'float32' && shape.length === 2 && dim === 1 && len === 1000) { x[1500] = NaN; x[2400] = Infinity; }
      const want = [...x];
      want.forEach((_, k) => { if (Math.floor(k / step) % len) want[k] += want[k - step]; });
      near((await run('cumsum.default', [{ shape, values: x }, dim], { dtype, shape }, dtype)).data, want, dtype === 'float32' ? 1e-5 : 0);
      assert.equal(partsOf('cumsum.default', [ref('x'), dim], { dtype, shape }, { x: [dtype, shape] }), len > 256 ? 2 : 1);
    }
  }
  const x = random(1031).map((u) => Math.fround(u * 20 - 10)), want = [];
  x[0] = -Infinity;
  x.reduce((a, v) => { want.push(Math.log(a + Math.exp(v))); return a + Math.exp(v); }, 0);
  near((await run('logcumsumexp.default', [x, 0], { dtype: 'float32', shape: [1031] })).data, want, 1e-5);
});

test('reductions of many values into few run in blocks: any dims, NaN, whole numbers', async () => {
  for (const [shape, dims] of [[[100003], []], [[257, 7], [0]], [[7, 257], [1]], [[6, 5, 20, 21], [0, 2, 3]], [[3, 40, 5, 30], [1, 3]], [[4, 9, 300], [-1]], [[4, 9], [1]]]) {
    const all = dims.length ? dims.map((d) => (d + shape.length) % shape.length) : shape.map((_, d) => d), many = all.reduce((a, d) => a * shape[d], 1) >= 256;
    for (const keep of [false, true]) {
      const out = shape.flatMap((n, d) => (all.includes(d) ? (keep ? [1] : []) : [n]));
      const x = random(size(shape)).map((u) => Math.fround(u - 0.3));
      if (keep) x[size(shape) - 2] = NaN;
      const groups = Array.from({ length: size(out) }, () => []);
      x.forEach((v, k) => {
        let at = 0, rest = k;
        const c = shape.map((_, d) => { const st = size(shape.slice(d + 1)), q = Math.floor(rest / st); rest -= q * st; return q; });
        shape.forEach((n, d) => { if (!all.includes(d)) at = at * n + c[d]; });
        groups[at].push(v);
      });
      const best = (f) => (g) => (g.some(Number.isNaN) ? NaN : g.reduce((a, b) => f(a, b))), total = (g) => g.reduce((a, b) => a + b, 0);
      for (const [op, want, tol] of [['sum.dim_IntList', total, 1e-5], ['mean.dim', (g) => total(g) / g.length, 1e-6], ['amax.default', best(Math.max), 0], ['amin.default', best(Math.min), 0]]) {
        near((await run(op, [{ shape, values: x }, { dims }, keep], { dtype: 'float32', shape: out })).data, groups.map(want), tol);
        assert.equal(partsOf(op, [ref('x'), dims, keep], { dtype: 'float32', shape: out }, { x: ['float32', shape] }), many ? 2 : 1, `${op} ${shape} ${dims}`);
      }
    }
  }
  const trues = random(5000).map((u) => (u > 0.5 ? 1 : 0));
  assert.deepEqual((await run('sum.dim_IntList', [{ shape: [5000], values: trues }, { dims: [] }], { dtype: 'int64', shape: [] }, 'bool')).data, [trues.reduce((a, b) => a + b)]);
});
