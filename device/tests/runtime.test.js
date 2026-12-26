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

// float16 transfers (protocol 4)
test('GPU errors setting float16 weights are thrown: out of memory as a RangeError, the rest before any training', async () => {
  const r = await inPage('setWeightsGpuErrorScenario');
  assert.match(r.oom, /^RangeError: GPU out-of-memory error/);
  assert.equal(r.startAfterOom, true);
  assert.equal(r.retry, 'no error');
  assert.deepEqual(r.mismatches, []);
  assert.equal(r.changes, 4);
  assert.match(r.staleRun, /^Error: GPU validation error/);
  assert.match(r.validation, /^Error: GPU validation error/);
});

test('float16 weights decode exactly; the change after probe + chunk is within round_tolerance of M3', async () => {
  const r = await inPage('runtimeChangeScenario');
  assert.deepEqual(r.mismatches, []);
  assert.deepEqual(r.keys, ['0.weight', '0.bias', '2.weight', '2.bias']);
  assert.ok(r.wires.every((w) => w === 'float16'), JSON.stringify(r.wires));
  console.log(`float16 spiral change vs M3: ${r.err}`);
  assert.ok(r.err <= 0.05, `||gpu - m3|| / ||m3|| = ${r.err}`);
  assert.match(r.noStart, /float16/);
  assert.match(r.scaled, /scale/);
});

// streaming (protocol 6): one group read, uploaded or merged
test('readWeights and readChanges take a list of names; merge blends the named params, refuses bad ones, keeps the optimizer state, and sets the reference', async () => {
  const r = await inPage('runtimeMergeScenario');
  assert.deepEqual(r.mismatches, []);
  assert.deepEqual(r.oneKeys, ['2.weight']);
  assert.deepEqual(r.changeKeys, ['2.weight']);
  assert.match(r.unknown, /nope/);
  assert.match(r.shape, /shape/);
  assert.ok(r.changeErr < 2e-3, `change vs (now - merged): ${r.changeErr}`);
  assert.equal(r.stateKept, true);
});
