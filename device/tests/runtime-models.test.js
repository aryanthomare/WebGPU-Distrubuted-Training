import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

// transformers: graph version 3 (constants and optimizer state)
for (const fixture of ['gpt_tiny', 'gpt_tiny_adamw', 'gpt_tiny_muon', 'transformer_zoo', 'ops_zoo', 'image_zoo', 'sequence_zoo']) {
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
