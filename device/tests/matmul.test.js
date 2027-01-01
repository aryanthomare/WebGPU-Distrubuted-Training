// Matmul kernel choice (no GPU): which kernel a node asks for, and which one the step timings pick.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { matmulCodes, matmulKey, pickMatmul, timePairs } from '../autotune.js';
import { generateNode } from '../gpu.js';
import { convNodes } from './cases.js';

const f32 = (shape) => ({ dtype: 'float32', shape });
const metas = new Map([['a', f32([70, 33])], ['b', f32([33, 65])]]);
const mm = (extra = {}) => ({ name: 'mat', op: 'aten.mm.default', args: [{ ref: 'a' }, { ref: 'b' }], kwargs: {},
  out: f32([70, 65]), ...extra });

const pairs = (ratios) => ratios.map((r) => ({ tiled: 10, reg8: 10 * r }));
test('pickMatmul: reg8 needs a 2% median speedup and wins in 7 of 10 pairs', () => {
  assert.equal(pickMatmul(pairs(Array(10).fill(0.75))), 'reg8');
  assert.equal(pickMatmul(pairs(Array(10).fill(0.965))), 'reg8'); // the Mac M4 on Baby GPT and mnist-resnet, every time
  assert.equal(pickMatmul(pairs(Array(10).fill(0.985))), 'tiled'); // within noise
  assert.equal(pickMatmul(pairs([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.1, 1.1, 1.1, 1.1])), 'tiled'); // 6 of 10 wins
  assert.equal(pickMatmul(pairs([0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.1, 1.1, 1.1])), 'reg8'); // 7 of 10
  assert.equal(pickMatmul(pairs(Array(10).fill(1.3))), 'tiled');
  assert.equal(pickMatmul([{ tiled: 10, reg8: null }]), 'tiled'); // reg8 did not compile
  assert.equal(pickMatmul([]), 'tiled');
});

const rounds = (reg8, reg8x4) => reg8x4.map((w, i) => ({ tiled: 10, reg8: reg8[i], reg8x4: w }));
test('pickMatmul: the largest qualifying gain wins among three kernels', () => {
  const all = (v) => Array(10).fill(v);
  assert.equal(pickMatmul(rounds(all(9), all(8.5))), 'reg8x4');
  assert.equal(pickMatmul(rounds(all(8.5), all(9))), 'reg8');
  assert.equal(pickMatmul(rounds(all(9), all(null))), 'reg8'); // reg8x4 did not compile
  assert.equal(pickMatmul(rounds(all(null), all(9))), 'reg8x4');
  assert.equal(pickMatmul(rounds(all(9.85), all(9.85))), 'tiled'); // both within noise
  assert.equal(pickMatmul(rounds(all(9), [8.5, 8.5, 8.5, 8.5, 8.5, 8.5, 11, 11, 11, 11])), 'reg8'); // reg8x4 wins 6 of 10
});

/**
 * A fake GPU: each encode adds its candidate's per-step cost (ms) to the pending submit; finishing a submit moves a
 * fake clock on by that cost times drift(now) (a GPU whose clock is still rising runs slower early on).
 */
function fakeDevice({ cost, drift = () => 1, encodeMs = 0 }) {
  let now = 0, pending = 0;
  const submits = []; // [candidate, steps] per submit
  const encoders = Object.fromEntries(Object.entries(cost).map(([name, ms]) => [name, (pass) => { pass.ran.push(name); pending += ms; now += encodeMs; }]));
  const device = {
    createCommandEncoder: () => {
      const pass = { ran: [], end() {} };
      return { beginComputePass: () => pass, finish: () => pass };
    },
    queue: {
      submit([pass]) { submits.push([pass.ran[0], pass.ran.length]); },
      async onSubmittedWorkDone() { now += pending * drift(now); pending = 0; },
    },
  };
  return { device, encoders, submits, clock: () => now };
}

test('timePairs: warm-up, then pairs in alternating order with n steps per submit', async () => {
  const f = fakeDevice({ cost: { tiled: 35, reg8: 26 } });
  const got = await timePairs(f.device, f.encoders, 18, f.clock);
  assert.equal(got.length, 10);
  for (const p of got) assert.deepEqual(p, { tiled: 35, reg8: 26 });
  const timed = f.submits.slice(-20);
  assert.ok(timed.every(([, n]) => n === 2), JSON.stringify(timed)); // 35 ms < 50 ms, so 2 steps per submit
  assert.deepEqual(timed.slice(0, 4).map(([c]) => c), ['tiled', 'reg8', 'reg8', 'tiled']);
  assert.equal(pickMatmul(got), 'reg8');
});

test('timePairs: three candidates rotate their order', async () => {
  const f = fakeDevice({ cost: { tiled: 35, reg8: 26, reg8x4: 30 } });
  const got = await timePairs(f.device, f.encoders, 18, f.clock);
  assert.equal(got.length, 10);
  for (const p of got) assert.deepEqual(p, { tiled: 35, reg8: 26, reg8x4: 30 });
  assert.deepEqual(f.submits.slice(-30, -21).map(([c]) => c), ['tiled', 'reg8', 'reg8x4', 'reg8', 'reg8x4', 'tiled', 'reg8x4', 'tiled', 'reg8']);
  assert.equal(pickMatmul(got), 'reg8');
});

test('timePairs: a GPU speeding up while timed does not make equal kernels differ', async () => {
  const f = fakeDevice({ cost: { tiled: 35, reg8: 35 }, drift: (t) => (t < 600 ? 2 - t / 600 : 1) });
  assert.equal(pickMatmul(await timePairs(f.device, f.encoders, 18, f.clock)), 'tiled');
});

test('timePairs: the warm-up is bounded by wall time when submits read ~0 ms (an invalid submit is skipped)', async () => {
  const f = fakeDevice({ cost: { tiled: 0.0001, reg8: 0.0001 }, encodeMs: 1 }); // encoding a step costs 1 ms of CPU
  await timePairs(f.device, f.encoders, 16, f.clock);
  assert.ok(f.submits.length < 100, `${f.submits.length} submits`);
});

test('timePairs: 1 s steps stop at 6 pairs past the budget; maxReps 1 means one step per submit', async () => {
  const f = fakeDevice({ cost: { tiled: 1000, reg8: 900 } });
  const got = await timePairs(f.device, f.encoders, 1, f.clock);
  assert.equal(got.length, 6);
  assert.ok(f.submits.every(([, n]) => n === 1));
});

test('node.matmul picks the kernel (tiled when unset); an unknown kernel is refused', () => {
  const [tiled] = generateNode(mm(), (r) => metas.get(r));
  const [reg8] = generateNode(mm({ matmul: 'reg8' }), (r) => metas.get(r));
  assert.deepEqual(generateNode(mm({ matmul: 'tiled' }), (r) => metas.get(r))[0].code, tiled.code);
  assert.match(tiled.code, /@workgroup_size\(16, 16\)/);
  assert.match(reg8.code, /@workgroup_size\(8, 8\)/);
  for (const key of ['refs', 'numel', 'workgroups', 'out']) assert.deepEqual(reg8[key], tiled[key], key);
  const [reg8x4] = generateNode(mm({ matmul: 'reg8x4' }), (r) => metas.get(r));
  assert.match(reg8x4.code, /@workgroup_size\(16, 8\)/);
  for (const key of ['refs', 'numel', 'workgroups', 'out']) assert.deepEqual(reg8x4[key], tiled[key], key);
  assert.throws(() => generateNode(mm({ matmul: 'fast' }), (r) => metas.get(r)), /unknown matmul kernel "fast"/);
});

test('reg8 writes workgroup memory only as whole vec4s (a lane write raced on the iPhone)', () => {
  for (const node of [mm({ matmul: 'reg8' }), mm({ matmul: 'reg8', split: 3, out: f32([3, 70, 65]) })]) {
    const { code } = generateNode(node, (r) => metas.get(r))[0];
    assert.doesNotMatch(code, /\bt[ab]\[[^\]\n]*\]\[[^\]\n]*\]\s*=/); // ta[i][lane] = ...
    assert.match(code, /\bta\[idx\] = v;/);
    assert.match(code, /\btb\[idx\] = v;/);
  }
  for (const node of [mm({ matmul: 'reg8x4' }), mm({ matmul: 'reg8x4', split: 3, out: f32([3, 70, 65]) })]) {
    const { code } = generateNode(node, (r) => metas.get(r))[0];
    assert.doesNotMatch(code, /\bt[ab]\[[^\]\n]*\]\[[^\]\n]*\]\s*=/);
    assert.match(code, /var<workgroup> ta: array<vec4f, 256>/);
    assert.match(code, /\bta\[[^\]\n]*\] = v;/);
    assert.match(code, /\btb\[[^\]\n]*\] = v;/);
  }
});

test('split: S partial results over K chunks, one workgroup layer per (batch, split)', () => {
  const g = generateNode(mm({ split: 3, out: f32([3, 70, 65]) }), (r) => metas.get(r))[0];
  assert.deepEqual(g.workgroups, [2, 2, 3]);
  assert.equal(g.numel, 3 * 70 * 65);
  assert.match(g.code, /kEnd/);
  const addmm = { ...mm({ split: 2, out: f32([2, 70, 65]) }), op: 'aten.addmm.default', args: [{ ref: 'c' }, { ref: 'a' }, { ref: 'b' }] };
  assert.throws(() => generateNode(addmm, (r) => (r === 'c' ? f32([65]) : metas.get(r))), /split-K needs mm or bmm/);
});

test('matmulCodes: the shaders of both kernels for a node that runs as a matmul, null for any other', () => {
  const of = (node, m = (r) => metas.get(r)) => matmulCodes(node, m);
  const [tiled, reg8, reg8x4, ...more] = of(mm());
  assert.match(tiled, /@workgroup_size\(16, 16\)/);
  assert.match(reg8, /@workgroup_size\(8, 8\)/);
  assert.match(reg8x4, /@workgroup_size\(16, 8\)/); // so a choice remembered from the two-kernel code is timed again
  assert.deepEqual(more, []);
  assert.equal(of({ name: 't', op: 'aten.tanh.default', args: [{ ref: 'a' }], kwargs: {}, out: f32([70, 33]) }), null);
  const conv = (more) => convNodes({ N: 4, ICg: 16, OCg: 16, size: [8, 8], kernel: [3, 3], ...more });
  const many = conv({}), depthwise = conv({ G: 16, ICg: 1, OCg: 1 });
  assert.equal(of(many.forward, (r) => many.metas[r]).length, 3);
  assert.ok(of(many.backward, (r) => many.metas[r]).length >= 9); // three gradients with each kernel
  for (const node of [depthwise.forward, depthwise.backward]) assert.equal(of(node, (r) => depthwise.metas[r]), null);
});

test('matmulKey: the same adapter and shaders give the same key; a changed shader or adapter does not', async () => {
  const info = { vendor: 'apple', architecture: 'common-3', description: '' };
  const k = await matmulKey(info, ['a', 'b']);
  assert.match(k, /^[0-9a-f]{64}$/);
  assert.equal(await matmulKey({ ...info }, ['a', 'b']), k);
  assert.notEqual(await matmulKey(info, ['a', 'c']), k); // Review Focus 2: kernel code changed
  assert.notEqual(await matmulKey({ ...info, vendor: 'nvidia' }, ['a', 'b']), k);
  assert.notEqual(await matmulKey(info, ['ab']), k); // codes are not just concatenated
  assert.notEqual(await matmulKey(info, ['a', 'b'], 0.05), k); // a choice made by another rule is timed again
});
