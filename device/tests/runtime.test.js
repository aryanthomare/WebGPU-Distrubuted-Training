import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

test('probe step matches M3', async () => {
  const r = await inPage('runtimeScenario', 'probe');
  assert.deepEqual(r.steps, [1]);
  assert.deepEqual(r.mismatches, []);
});

test('probe then chunk continues from the probe weights', async () => {
  const r = await inPage('runtimeScenario', 'probe+chunk');
  assert.deepEqual(r.steps, [1, 5]);
  assert.deepEqual(r.mismatches, []);
});

test('a full epoch matches M3', async () => {
  const r = await inPage('runtimeScenario', 'epoch');
  assert.deepEqual(r.steps, [112]);
  assert.deepEqual(r.mismatches, []);
});

test('training on the GPU reduces the loss', async () => {
  const r = await inPage('runtimeScenario', 'train');
  assert.equal(r.epochMeans.length, 10);
  assert.ok(r.epochMeans[9] < 0.5 * r.epochMeans[0], `epoch means ${r.epochMeans}`);
  assert.ok(r.gpuMs.every((ms) => ms > 0), `gpuMs ${r.gpuMs}`);
});

test('bad chunks are refused', async () => {
  assert.match(await inPage('chunkError', 'rows 20'), /multiple of 8/);
  assert.match(await inPage('chunkError', 'rows 0'), /no rows/);
  assert.match(await inPage('chunkError', 'missing y'), /missing/);
});

test('loadGraph lists every unsupported op', async () => {
  const message = await inPage('unsupportedOpsMessage', ['aten.foo.default', 'aten.bar.default']);
  assert.match(message, /aten\.foo\.default/);
  assert.match(message, /aten\.bar\.default/);
});

test('setWeights refuses weights that do not match the graph', async () => {
  assert.match(await inPage('setWeightsError', 'drop 0.bias'), /missing/);
  assert.match(await inPage('setWeightsError', 'add extra'), /unexpected/);
  assert.match(await inPage('setWeightsError', 'reshape 0.weight'), /shape/);
});

// review fixes
test('a GPU validation error fails runChunk instead of returning zeros', async () => {
  assert.match(await inPage('validationErrorScenario'), /GPU (validation|error)/);
});

test('a param passed through unchanged stays frozen; a param pointing at another param is refused', async () => {
  const r = await inPage('passThroughScenario');
  assert.equal(r.frozenUnchanged, true);
  assert.ok(r.losses.every((l) => Number.isFinite(l) && l > 0), `losses ${r.losses}`);
  assert.match(r.swapError, /another param/);
});

test('loadGraph checks format and version', async () => {
  assert.match(await inPage('graphHeaderError', { version: 5 }), /version/);
  assert.match(await inPage('graphHeaderError', { format: 'other' }), /format/);
});

test('a chunk with too many steps is refused', async () => {
  assert.match(await inPage('chunkError', 'too many steps'), /too many steps/);
});

// keep last: it destroys the page's GPU device on purpose
test('a lost device fails clearly, and getDevice recovers', async () => {
  const r = await inPage('deviceLostScenario');
  assert.match(r.runChunk, /device lost/);
  assert.match(r.readWeights, /device lost/);
  assert.equal(r.newDevice, true);
  assert.deepEqual(r.afterRecovery.mismatches, []);
});

test('mnist-mlp: probe then chunk match M3 at full size (784x128 weights, ReLU)', async () => {
  const r = await inPage('runtimeScenario', 'probe+chunk', 'mnist_mlp');
  assert.deepEqual(r.steps, [1, 5]);
  assert.deepEqual(r.mismatches, []);
});

test('a chunk run as two parts matches M3 like the whole chunk (protocol 2)', async () => {
  const r = await inPage('runtimeScenario', 'probe+parts');
  assert.deepEqual(r.steps, [1, 2, 3]);
  assert.deepEqual(r.mismatches, []);
});

test('mnist-cnn: probe then chunk in parts match M3', async () => {
  const r = await inPage('runtimeScenario', 'probe+parts', 'mnist_cnn');
  assert.deepEqual(r.steps, [1, 2, 3]);
  assert.deepEqual(r.mismatches, []);
});

test('a version-1 graph is refused', async () => {
  assert.match(await inPage('graphHeaderError', { version: 1 }), /version 1 is not supported/);
});

test('cnn zoo: probe then chunk in parts match M3', async () => {
  const r = await inPage('runtimeScenario', 'probe+parts', 'cnn_zoo');
  assert.deepEqual(r.steps, [1, 2, 3]);
  assert.deepEqual(r.mismatches, []);
});

test('bench_mlp (the performance benchmark, small): probe then chunk in parts match M3', async () => {
  const r = await inPage('runtimeScenario', 'probe+parts', 'bench_mlp');
  assert.deepEqual(r.steps, [1, 2, 3]);
  assert.deepEqual(r.mismatches, []);
});

// performance sub-project: fused element-wise chains
for (const fixture of ['bench_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'gpt_tiny_muon']) {
  test(`${fixture}: fused and unfused runtimes agree, with fewer kernels fused`, async () => {
    const r = await inPage('fuseCompare', fixture);
    assert.deepEqual(r.mismatches, []);
    assert.ok(r.kernels.fused < r.kernels.unfused, JSON.stringify(r.kernels));
  });
}

// zero-copy views: same results as copying them, with no view kernels left
for (const fixture of ['bench_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo']) {
  test(`${fixture}: free views and copied views agree, and no view kernel runs`, async () => {
    const r = await inPage('viewCompare', fixture);
    assert.deepEqual(r.mismatches, []);
    assert.ok(r.kernels.free < r.kernels.copied, JSON.stringify(r.kernels));
    assert.deepEqual(r.viewKernels, []);
  });
}

// matmul kernel chosen per device when a graph loads, from timed steps (autotune.js): any choice still matches M3;
// the auto runs also show the timing steps leave nothing behind (setWeights, then the probe matches M3)
for (const fixture of ['bench_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo', 'gpt_tiny_dropout']) {
  for (const matmul of ['reg8', 'auto']) {
    test(`${fixture}, matmul ${matmul}: probe then chunk in parts match M3`, async () => {
      const r = await inPage('runtimeScenario', 'probe+parts', fixture, { matmul });
      assert.deepEqual(r.steps, [1, 2, 3]);
      assert.deepEqual(r.mismatches, []);
    });
  }
}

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
  assert.ok(['tiled', 'reg8'].includes(choice.kernel), JSON.stringify(choice));
  assert.ok(choice.ms.tiled > 0 && choice.ms.reg8 > 0, JSON.stringify(choice));
  assert.ok(choice.pairs >= 6, JSON.stringify(choice)); // paired timing (autotune.js timePairs)
});

test('matmul forced (tiled or reg8): nothing is timed', async () => {
  for (const matmul of ['tiled', 'reg8']) {
    const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul });
    assert.equal(r.matmul.choice, null, matmul);
  }
});

test('matmul: an unknown setting is refused at load', async () => {
  await assert.rejects(inPage('runtimeScenario', 'probe', 'spiral_mlp', { matmul: 'fast' }), /matmul must be/);
});

// split-K (lower.js): no fixture's K is long enough at the default thresholds, so they are forced low
for (const fixture of ['mnist_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo']) {
  for (const matmul of ['tiled', 'reg8', 'auto']) {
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

// transformers: graph version 3 (constants and optimizer state)
for (const fixture of ['gpt_tiny', 'gpt_tiny_adamw', 'gpt_tiny_muon', 'transformer_zoo']) {
  test(`${fixture}: probe then chunk in parts match M3`, async () => {
    const r = await inPage('runtimeScenario', 'probe+parts', fixture);
    assert.deepEqual(r.steps, [1, 2, 3]);
    assert.deepEqual(r.mismatches, []);
  });
}

test('optimizer state starts from zero again after setWeights; readWeights returns no constants', async () => {
  for (const fixture of ['gpt_tiny_adamw', 'gpt_tiny_muon']) {
    const r = await inPage('runtimeScenario', 'reset', fixture);
    assert.deepEqual(r.mismatches, [], fixture);
  }
});

test('steps per submit shrink for big graphs', async () => {
  const { stepsPerSubmit } = await import('../runtime.js');
  assert.equal(stepsPerSubmit(40), 64);
  assert.equal(stepsPerSubmit(500), 16);
  assert.equal(stepsPerSubmit(3000), 2);
  assert.equal(stepsPerSubmit(20000), 1);
});
