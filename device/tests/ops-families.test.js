// Every single-operation case of host/models/op_cases.py on the GPU: one graph per family, each node's values and then
// training steps compared with M3.
import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { KERNELS } from '../kernels/index.js';
import { closeBrowser, inPage } from './browser.js';
import { FAMILIES } from './cases.js';

after(closeBrowser);

for (const family of FAMILIES) {
  test(`${family}: every node matches M3`, async () => {
    const ops = await inPage('graphOps', family);
    assert.deepEqual(ops.filter((op) => !(op in KERNELS)), []);
    const { count, failures } = await inPage('runRealNodes', ops, family);
    assert.ok(count > 400);
    assert.deepEqual(failures, []);
  });

  test(`${family}: training steps match M3`, async () => {
    const r = await inPage('runtimeScenario', 'probe+parts', family);
    assert.deepEqual(r.steps, [1, 2, 3]);
    assert.deepEqual(r.mismatches, []);
  });
}
