// prepareGraph (prepare.js): the runtime's pure load step, which the iPhone app (M12) runs in JavaScriptCore.
// Node only: importing it must not need WebGPU.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { matmulCodes } from '../autotune.js';
import { generateNode } from '../gpu.js';
import { lower } from '../lower.js';
import { planBuffers } from '../plan.js';
import { prepareGraph } from '../prepare.js';

const graph = (name) => JSON.parse(readFileSync(new URL(`../../fixtures/ir/${name}/graph.json`, import.meta.url), 'utf8'));

for (const name of ['spiral_mlp', 'gpt_tiny_adamw', 'mnist_cnn']) {
  test(`prepareGraph(${name}): the kernels and buffer plan the runtime would make`, () => {
    const ir = graph(name);
    const p = prepareGraph(ir, { matmul: 'tiled' });
    assert.ok(Array.isArray(p.parts) && Array.isArray(p.pinned) && Array.isArray(p.viewOf) && Array.isArray(p.matmulNodes));
    assert.deepEqual(JSON.parse(JSON.stringify(p.plan)), p.plan, 'the plan is plain JSON');

    const nodes = lower(ir, {});
    const metas = new Map(Object.entries(p.metas));
    const metaOf = (r) => metas.get(r);
    const matmuls = nodes.filter((n) => !n.view && matmulCodes(n, metaOf)).map((n) => n.name);
    assert.deepEqual(p.matmulNodes, matmuls);
    assert.ok(matmuls.length > 0);
    const want = nodes.filter((n) => !n.view).flatMap((n) => generateNode(matmuls.includes(n.name) ? { ...n, matmul: 'tiled' } : n, metaOf)
      .map((g) => ({ node: n.name, op: n.op, code: g.code, refs: g.refs, out: g.out, numel: g.numel, workgroups: g.workgroups })));
    assert.deepEqual(p.parts.map(({ node, op, code, refs, out, numel, workgroups }) => ({ node, op, code, refs, out, numel, workgroups })), want);

    const pinned = new Set(p.pinned);
    for (const i of ir.inputs) assert.ok(pinned.has(i.name), `input ${i.name} pinned`);
    for (const o of ir.outputs) assert.ok(pinned.has(o.ref), `output ${o.ref} pinned`);
    const bytesOf = (v) => Math.max(4, metaOf(v).shape.reduce((a, b) => a * b, 1) * 4);
    const plan = planBuffers(p.parts.filter((x) => x.numel > 0), bytesOf, pinned, new Map(p.viewOf));
    assert.deepEqual(p.plan, { slotBytes: plan.slotBytes, slotOf: [...plan.slotOf] });
  });
}

test('prepareGraph: reg8 changes only the matmul kernels', () => {
  const ir = graph('gpt_tiny_adamw');
  const a = prepareGraph(ir, { matmul: 'tiled' }), b = prepareGraph(ir, { matmul: 'reg8' });
  assert.equal(a.parts.length, b.parts.length);
  a.parts.forEach((x, k) => {
    if (a.matmulNodes.includes(x.node)) assert.equal(b.parts[k].matmul, 'reg8');
    else assert.equal(b.parts[k].code, x.code);
  });
  assert.ok(a.parts.some((x, k) => x.code !== b.parts[k].code));
});

test('prepareGraph: reg8x4 changes only the matmul kernels', () => {
  const ir = graph('gpt_tiny_adamw');
  const a = prepareGraph(ir, { matmul: 'tiled' }), b = prepareGraph(ir, { matmul: 'reg8x4' });
  assert.equal(a.parts.length, b.parts.length);
  a.parts.forEach((x, k) => {
    if (a.matmulNodes.includes(x.node)) assert.equal(b.parts[k].matmul, 'reg8x4');
    else assert.equal(b.parts[k].code, x.code);
  });
  assert.ok(b.parts.some((x) => x.code.includes('@workgroup_size(16, 8)')));
});

test('prepareGraph refuses what loadGraph refuses', () => {
  const ir = graph('spiral_mlp');
  assert.throws(() => prepareGraph({ ...ir, ops: [...ir.ops, 'aten.fake.default'] }), /^Error: unsupported ops: aten\.fake\.default$/);
  assert.throws(() => prepareGraph({ ...ir, version: 9 }), /graph version 9 is not supported/);
  assert.throws(() => prepareGraph(ir, { matmul: 'fast' }), /matmul must be/);
});
