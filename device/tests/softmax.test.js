// Softmax kernels (no GPU): one workgroup per row, not one thread per output that rereads its whole row.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { generateNode } from '../gpu.js';

const f32 = (shape) => ({ dtype: 'float32', shape });
const node = (op, shape, dim) => ({ name: 's', op, args: [{ ref: 'x' }, dim, false], kwargs: {}, out: f32(shape) });
const gen = (op, shape, dim) => generateNode(node(op, shape, dim), () => f32(shape))[0];

for (const op of ['aten._softmax.default', 'aten._log_softmax.default']) {
  test(`${op}: one 64-thread workgroup per row`, () => {
    const g = gen(op, [12, 4, 64, 64], -1); // Baby GPT's attention: 3,072 rows of 64
    assert.deepEqual(g.workgroups, [3072, 1]);
    assert.match(g.code, /@workgroup_size\(64\)/);
    assert.match(g.code, /var<workgroup>/);
    assert.equal(g.numel, 12 * 4 * 64 * 64);
    assert.deepEqual(gen(op, [3, 7, 5], 1).workgroups, [15, 1]); // rows along a middle dim: 3 * 5
  });

  test(`${op}: more than 65,535 rows use a second dispatch dimension`, () => {
    const [x, y] = gen(op, [64, 6, 256, 256], -1).workgroups; // nanogpt-char: 98,304 rows
    assert.ok(x <= 65535 && y > 1 && x * y >= 98304 && x * y < 2 * 98304, JSON.stringify([x, y])); // ~one per row
  });
}
