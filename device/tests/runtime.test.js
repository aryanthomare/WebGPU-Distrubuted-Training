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

// keep last: it destroys the page's GPU device on purpose
test('a lost device fails clearly, and getDevice recovers', async () => {
  const r = await inPage('deviceLostScenario');
  assert.match(r.runChunk, /device lost/);
  assert.match(r.readWeights, /device lost/);
  assert.equal(r.newDevice, true);
  assert.deepEqual(r.afterRecovery.mismatches, []);
});
