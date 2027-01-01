// Convolution kernels: which kernel each part gets (no GPU), then every part against float64 loops on the GPU.
import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { generateNode } from '../gpu.js';
import { closeBrowser, inPage } from './browser.js';
import { convNodes } from './cases.js';

after(closeBrowser);

/** What runs for each value: 'tiles' (a matmul) or 'direct', with '+sum' for partial results and their sum. */
function kinds(shape, options) {
  const { metas, forward, backward } = convNodes(shape, options), found = {};
  for (const node of [forward, backward]) {
    let partial = '';
    for (const p of generateNode(node, (r) => metas[r])) {
      const kind = p.code.includes('var<workgroup>') ? 'tiles' : 'direct';
      if (p.scratch) partial = kind;
      else { found[p.out] = partial ? `${partial}+sum` : kind; partial = ''; }
    }
  }
  return found;
}

const square = (n) => [n, n];
test('convolutions with 16 or more channels run as matmuls, the others directly; long weight gradients in parts', () => {
  const at = (G, ICg, OCg, k = 3, more = {}) => kinds({ N: 32, G, ICg, OCg, size: square(28), kernel: square(k), pad: square(k >> 1), ...more });
  assert.deepEqual(at(1, 16, 32), { fw: 'tiles', gx: 'tiles', gw: 'tiles+sum', gb: 'direct+sum' });
  assert.deepEqual(at(1, 16, 32, 3, { stride: square(2) }), { fw: 'tiles', gx: 'tiles', gw: 'tiles+sum', gb: 'direct+sum' });
  assert.deepEqual(at(1, 1, 16), { fw: 'direct', gx: 'direct', gw: 'direct+sum', gb: 'direct+sum' }); // a first layer
  assert.deepEqual(at(1, 4, 32), { fw: 'tiles', gx: 'direct', gw: 'tiles+sum', gb: 'direct+sum' });
  assert.deepEqual(at(1, 32, 4), { fw: 'direct', gx: 'tiles', gw: 'direct+sum', gb: 'direct+sum' });
  assert.deepEqual(at(64, 1, 1), { fw: 'direct', gx: 'direct', gw: 'direct+sum', gb: 'direct+sum' }); // depthwise
  assert.deepEqual(at(2, 32, 32, 1), { fw: 'tiles', gx: 'tiles', gw: 'tiles+sum', gb: 'direct+sum' });
});

test('a convolution leaves out what its mask does, and an image too big for one dispatch of tiles runs directly', () => {
  const shape = { N: 2, ICg: 16, OCg: 16, size: [8, 8], kernel: [3, 3] };
  assert.deepEqual(kinds(shape, { mask: [false, true, false] }), { fw: 'tiles', gw: 'tiles' }); // 72 positions: too few to split
  const big = kinds({ N: 1, ICg: 16, OCg: 16, size: [2100, 2100], kernel: [3, 3], pad: [1, 1] });
  assert.deepEqual(big, { fw: 'direct', gx: 'direct', gw: 'tiles+sum', gb: 'direct+sum' });
});

// height and width differ in every option, so no part can swap them
const SHAPES = {
  'few channels': { N: 3, ICg: 3, OCg: 5, size: [11, 14], kernel: [3, 2], pad: [1, 0] },
  'many channels': { N: 3, ICg: 17, OCg: 33, size: [9, 12], kernel: [3, 2], pad: [1, 0] },
  'more than one tile each way': { N: 2, ICg: 70, OCg: 66, size: [7, 9], kernel: [1, 3], pad: [0, 1] },
  'stride, sizes it does not divide': { N: 3, ICg: 16, OCg: 20, size: [11, 13], kernel: [3, 4], stride: [2, 3], pad: [1, 2] },
  'stride wider than the kernel: pixels nothing reads': { N: 3, ICg: 32, OCg: 32, size: [10, 11], kernel: [1, 1], stride: [2, 3] },
  'dilation': { N: 3, ICg: 16, OCg: 16, size: [13, 12], kernel: [3, 2], dilation: [2, 3], pad: [2, 1] },
  'stride and dilation, no common factor': { N: 3, ICg: 16, OCg: 16, size: [17, 19], kernel: [4, 3], stride: [3, 2], dilation: [2, 3], pad: [3, 2] },
  'stride and dilation with a common factor': { N: 3, ICg: 16, OCg: 24, size: [21, 20], kernel: [3, 4], stride: [4, 2], dilation: [2, 4], pad: [3, 5] },
  'groups with many channels': { N: 3, G: 3, ICg: 16, OCg: 18, size: [9, 8], kernel: [3, 2], stride: [2, 1], pad: [1, 1] },
  'groups with few channels': { N: 3, G: 4, ICg: 2, OCg: 3, size: [9, 8], kernel: [3, 2], stride: [1, 2], pad: [0, 1] },
  'depthwise, long': { N: 8, G: 20, ICg: 1, OCg: 1, size: [15, 13], kernel: [3, 5], pad: [1, 2] },
  'weight gradient in blocks': { N: 7, ICg: 2, OCg: 5, size: [19, 23], kernel: [3, 5], stride: [1, 2], dilation: [2, 1], pad: [2, 2] },
  'weight gradient in split-K': { N: 7, ICg: 16, OCg: 17, size: [19, 23], kernel: [3, 2], stride: [2, 1], pad: [2, 1] },
};
for (const matmul of ['tiled', 'reg8', 'reg8x4']) {
  test(`convolutions, ${matmul}: forward and gradients match float64 loops`, async () => {
    const wrong = [];
    for (const [name, shape] of Object.entries(SHAPES)) {
      for (const mask of [[true, true, true], [true, true, false]]) {
        for (const [value, e] of Object.entries(await inPage('convCase', shape, { matmul, mask }))) if (!(e < 1e-5)) wrong.push(`${name}: ${value} off by ${e}`);
      }
    }
    assert.deepEqual(wrong, []);
  });
}
