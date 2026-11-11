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
  assert.match(await inPage('graphHeaderError', { version: 4 }), /version/);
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
for (const fixture of ['bench_mlp', 'cnn_zoo']) {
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

// matmul kernel chosen per shape when a graph loads (autotune.js): any choice still matches M3
for (const fixture of ['bench_mlp', 'cnn_zoo', 'gpt_tiny_adamw', 'transformer_zoo']) {
  for (const matmul of ['reg8', 'auto']) {
    test(`${fixture}, matmul ${matmul}: probe then chunk in parts match M3`, async () => {
      const r = await inPage('runtimeScenario', 'probe+parts', fixture, { matmul });
      assert.deepEqual(r.steps, [1, 2, 3]);
      assert.deepEqual(r.mismatches, []);
    });
  }
}

test('matmul auto: each distinct matmul shape is timed once, and every matmul kernel is covered', async () => {
  const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul: 'auto', matmulMinFlops: 0 });
  const { choices, steps } = r.matmul;
  assert.ok(steps > 0 && choices.length > 0 && choices.length < steps, JSON.stringify({ steps, n: choices.length }));
  assert.equal(new Set(choices.map((c) => c.shape)).size, choices.length); // one entry per shape
  assert.equal(choices.reduce((a, c) => a + c.kernels, 0), steps);
  for (const c of choices) {
    assert.ok(['tiled', 'reg8'].includes(c.kernel), c.kernel);
    assert.ok(c.ms.tiled > 0 && c.ms.reg8 > 0, JSON.stringify(c));
  }
});

test('matmul auto: shapes too small to matter are not timed and use tiled', async () => {
  const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul: 'auto' }); // its matmuls are tiny
  const { choices, steps } = r.matmul;
  assert.equal(choices.reduce((a, c) => a + c.kernels, 0), steps);
  for (const c of choices) assert.deepEqual([c.kernel, c.ms], ['tiled', null], c.shape);
});

test('matmul forced (tiled or reg8): nothing is timed', async () => {
  for (const matmul of ['tiled', 'reg8']) {
    const r = await inPage('runtimeScenario', 'probe', 'transformer_zoo', { matmul });
    assert.deepEqual(r.matmul.choices, [], matmul);
  }
});

test('matmul: an unknown setting is refused at load', async () => {
  await assert.rejects(inPage('runtimeScenario', 'probe', 'spiral_mlp', { matmul: 'fast' }), /matmul must be/);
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
