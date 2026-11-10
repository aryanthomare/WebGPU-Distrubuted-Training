// Graph lowering (performance sub-project): pure logic, no GPU.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { lower } from '../lower.js';
import { fixture } from './helpers.js';

const load = (name) => JSON.parse(fixture(`fixtures/ir/${name}/graph.json`));
const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const MATMUL = ['aten.mm.default', 'aten.addmm.default'];
const valuesOf = (n) => (n.outs ? n.outs.filter(Boolean).map((o) => o.name) : [n.name]);

test('bench_mlp: matmuls read transposed operands in place, and the transposes are gone', () => {
  const ir = load('bench_mlp');
  const nodes = lower(ir, { fuse: false });
  const byName = new Map(nodes.map((n) => [n.name, n]));
  for (const n of nodes.filter((x) => MATMUL.includes(x.op))) {
    for (const a of n.args.filter(isRef)) assert.notEqual(byName.get(a.ref)?.op, 'aten.permute.default', `${n.name} reads permute ${a.ref}`);
  }
  assert.ok(nodes.some((n) => MATMUL.includes(n.op) && n.args.some((a) => a.t)), 'no transposed operand');
  assert.equal(nodes.filter((n) => n.op === 'aten.permute.default').length, 0);
  assert.equal(nodes.length, ir.nodes.length - 24); // the graph has 24 permutes
});

test('every graph output is still produced, and every ref is defined before it is read', () => {
  for (const name of ['spiral_mlp', 'mnist_mlp', 'mnist_cnn', 'cnn_zoo', 'bench_mlp']) {
    const ir = load(name);
    const defined = new Set(ir.inputs.map((i) => i.name));
    const refs = (v) => (Array.isArray(v) ? v.flatMap(refs) : isRef(v) ? [v.ref] : v?.fused ? refs(v.fused.args) : []);
    for (const n of lower(ir)) {
      for (const r of refs(n.args)) assert.ok(defined.has(r), `${name}: ${n.name} reads ${r} before it exists`);
      for (const v of valuesOf(n)) defined.add(v);
    }
    for (const o of ir.outputs) assert.ok(defined.has(o.ref), `${name}: output ${o.ref} is gone`);
  }
});

test('a transposed value that is a graph output keeps its node', () => {
  const m = { dtype: 'float32', shape: [2, 2] };
  const ir = { inputs: [{ name: 'w', ...m }], outputs: [{ ref: 'p2', role: 'loss' }], nodes: [
    { name: 'p1', op: 'aten.permute.default', args: [{ ref: 'w' }, [1, 0]], kwargs: {}, out: m },
    { name: 'p2', op: 'aten.permute.default', args: [{ ref: 'p1' }, [1, 0]], kwargs: {}, out: m }] };
  assert.deepEqual(lower(ir).map((n) => n.name), ['p1', 'p2']);
});

test('a 3-d permute is left alone', () => {
  const ir = { inputs: [{ name: 'x', dtype: 'float32', shape: [2, 3, 4] }, { name: 'w', dtype: 'float32', shape: [3, 5] }],
    outputs: [{ ref: 'mm', role: 'loss' }], nodes: [
      { name: 'p', op: 'aten.permute.default', args: [{ ref: 'x' }, [2, 0, 1]], kwargs: {}, out: { dtype: 'float32', shape: [4, 2, 3] } },
      { name: 'v', op: 'aten.view.default', args: [{ ref: 'p' }, [8, 3]], kwargs: {}, out: { dtype: 'float32', shape: [8, 3] } },
      { name: 'mm', op: 'aten.mm.default', args: [{ ref: 'v' }, { ref: 'w' }], kwargs: {}, out: { dtype: 'float32', shape: [8, 5] } }] };
  assert.deepEqual(lower(ir).map((n) => n.name), ['p', 'v', 'mm']);
});
