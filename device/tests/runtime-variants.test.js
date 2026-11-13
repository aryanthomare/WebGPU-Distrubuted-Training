import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { closeBrowser, inPage } from './browser.js';

after(closeBrowser);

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
