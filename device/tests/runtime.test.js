import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

test('probe step matches M3', async () => {
  const r = await inPage('runtimeScenario', 'probe');
  assert.deepEqual(r.steps, [1]);
  assert.deepEqual(r.mismatches, []);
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
