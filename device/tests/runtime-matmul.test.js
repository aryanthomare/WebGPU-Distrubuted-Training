import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

// matmul kernel chosen per device when a graph loads, from timed steps (autotune.js): any choice still matches M3;
// the auto runs also show the timing steps leave nothing behind (setWeights, then the probe matches M3)
for (const fixture of ['bench_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo', 'gpt_tiny_dropout']) {
  for (const matmul of ['reg8', 'reg8x4', 'auto']) {
    test(`${fixture}, matmul ${matmul}: probe then chunk in parts match M3`, async () => {
      const r = await inPage('runtimeScenario', 'probe+parts', fixture, { matmul });
      assert.deepEqual(r.steps, [1, 2, 3]);
      assert.deepEqual(r.mismatches, []);
    });
  }
}

test('a graph with convolutions: they take the kernel its matmuls take, and match M3', async () => {
  const codes = {};
  for (const matmul of ['tiled', 'reg8', 'reg8x4', 'auto']) {
    const r = await inPage('runtimeScenario', 'probe+parts', 'mnist_cnn', { matmul });
    assert.deepEqual(r.mismatches, [], matmul);
    codes[matmul] = r.matmul.convolutions;
  }
  assert.ok(codes.tiled.length >= 2, JSON.stringify(codes)); // a forward and a weight gradient
  for (const k of ['tiled', 'reg8', 'reg8x4']) assert.ok(codes[k].every((c) => c === k), JSON.stringify(codes));
  assert.equal(new Set(codes.auto).size, 1);
});

test('matmul auto remembers its choice per graph and GPU, and a remembered kernel that fails is an error', async () => {
  const r = await inPage('rememberCase', 'transformer_zoo', 'gpt_tiny');
  assert.equal(r.first.remembered, false, JSON.stringify(r.first));
  assert.ok(r.first.pairs >= 6, JSON.stringify(r.first));
  assert.deepEqual(r.second, { kernel: r.first.kernel, ms: null, remembered: true });
  assert.equal(r.third.remembered, false);
  assert.equal(r.size, 2);
  assert.match(r.error ?? '', /unknown matmul kernel "nope"/); // Review Focus 3: loud, not a silent fallback
  assert.deepEqual(r.cleared, [null]); // ... and forgotten, so a driver update can't block this graph for good
});

test('matmul auto: whole steps are timed with each kernel, and one is chosen for the graph', async () => {
  const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul: 'auto' });
  const { choice, steps } = r.matmul;
  assert.ok(steps > 0);
  assert.ok(['tiled', 'reg8', 'reg8x4'].includes(choice.kernel), JSON.stringify(choice));
  assert.ok(choice.ms.tiled > 0 && choice.ms.reg8 > 0 && choice.ms.reg8x4 > 0, JSON.stringify(choice));
  assert.ok(choice.pairs >= 6, JSON.stringify(choice)); // paired timing (autotune.js timePairs)
});

test('matmul forced (tiled, reg8 or reg8x4): nothing is timed', async () => {
  for (const matmul of ['tiled', 'reg8', 'reg8x4']) {
    const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul });
    assert.equal(r.matmul.choice, null, matmul);
  }
});

test('matmul: an unknown setting is refused at load', async () => {
  await assert.rejects(inPage('runtimeScenario', 'probe', 'spiral_mlp', { matmul: 'fast' }), /matmul must be/);
});

// split-K (lower.js): no fixture's K is long enough at the default thresholds, so they are forced low
for (const fixture of ['mnist_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo']) {
  for (const matmul of ['tiled', 'reg8', 'reg8x4', 'auto']) {
    test(`${fixture}, split-K forced, matmul ${matmul}: probe then chunk in parts match M3`, async () => {
      const r = await inPage('runtimeScenario', 'probe+parts', fixture, { matmul, splitK: { minK: 4, minChunk: 2 } });
      assert.ok(r.splitSteps > 0, `no split matmul in ${fixture}`);
      assert.deepEqual(r.mismatches, []);
    });
  }
}

test('splitK: false runs no split matmul', async () => {
  for (const fixture of ['mnist_mlp', 'transformer_zoo']) {
    const r = await inPage('runtimeScenario', 'probe+parts', fixture, { splitK: false });
    assert.equal(r.splitSteps, 0, fixture);
    assert.deepEqual(r.mismatches, [], fixture);
  }
});
