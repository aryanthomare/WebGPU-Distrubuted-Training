// Buffer planning (performance sub-project): pure logic, no GPU.
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { test } from 'node:test';

import { generateNode } from '../gpu.js';
import { lower } from '../lower.js';
import { checkSizes, planBuffers } from '../plan.js';
import { fixture } from './helpers.js';

const chain = (names) => names.slice(1).map((out, k) => ({ refs: [names[k]], out }));

/** Walk a plan in execution order: no part may write a slot that holds a value something still reads.
 * `viewOf`: a free view's value -> its source (reading a view reads its source's buffer). */
function assertSafe(parts, plan, pinned, viewOf = new Map()) {
  const root = (r) => { while (viewOf.has(r)) r = viewOf.get(r); return r; };
  const lastUse = new Map();
  parts.forEach((p, k) => p.refs.forEach((r) => lastUse.set(root(r), k)));
  const holder = new Map(); // slot -> value name currently in it
  parts.forEach((p, k) => {
    if (pinned.has(p.out)) { assert.equal(plan.slotOf.has(p.out), false, `${p.out} is pinned`); return; }
    const slot = plan.slotOf.get(p.out);
    assert.notEqual(slot, undefined, `${p.out} has no slot`);
    for (const r of p.refs) assert.notEqual(plan.slotOf.get(root(r)), slot, `${p.out} shares a buffer with its input ${r}`);
    const prev = holder.get(slot);
    if (prev !== undefined && prev !== p.out) assert.ok(!(lastUse.get(prev) >= k), `${p.out} overwrites ${prev}, still read by part ${lastUse.get(prev)}`);
    holder.set(slot, p.out);
  });
}

test('a chain reuses buffers', () => {
  const parts = chain(['x', 'a', 'b', 'c', 'd']);
  const plan = planBuffers(parts, () => 16, new Set(['x', 'd']));
  assert.equal(plan.slotBytes.length, 2);
  assert.notEqual(plan.slotOf.get('a'), plan.slotOf.get('b'));
  assert.equal(plan.slotOf.get('a'), plan.slotOf.get('c'));
  assertSafe(parts, plan, new Set(['x', 'd']));
});

test('a value read later keeps its buffer until its last reader', () => {
  const parts = [{ refs: ['x'], out: 'a' }, { refs: ['a'], out: 'b' }, { refs: ['b'], out: 'c' }, { refs: ['a', 'c'], out: 'd' }];
  const plan = planBuffers(parts, () => 16, new Set(['x', 'd']));
  assert.notEqual(plan.slotOf.get('c'), plan.slotOf.get('a'));
  assertSafe(parts, plan, new Set(['x', 'd']));
});

test('pinned values keep their own buffer, and different sizes do not share', () => {
  const parts = chain(['x', 'a', 'b', 'c']);
  const plan = planBuffers(parts, (n) => ({ a: 16, b: 32, c: 16 })[n], new Set(['x', 'b']));
  assert.equal(plan.slotOf.has('b'), false);
  assert.equal(plan.slotOf.has('x'), false);
  assert.deepEqual(plan.slotBytes, [16]); // a is free once b is written, so c takes its buffer
  const sized = planBuffers(chain(['x', 'a', 'b', 'c', 'd']), (n) => ({ a: 16, b: 32, c: 64, d: 16 })[n], new Set(['x']));
  assert.deepEqual([...sized.slotBytes].sort((p, q) => p - q), [16, 32, 64]);
});

test("a value read through a view keeps its buffer until the view's last reader", () => {
  // v is a free view of a: part 3 reads a's buffer, so c (part 2) must not take it once b stops reading a
  const parts = [{ refs: ['x'], out: 'a' }, { refs: ['a'], out: 'b' }, { refs: ['b'], out: 'c' }, { refs: ['v', 'c'], out: 'd' }];
  const viewOf = new Map([['v', 'a']]);
  const plan = planBuffers(parts, () => 16, new Set(['x', 'd']), viewOf);
  assert.notEqual(plan.slotOf.get('c'), plan.slotOf.get('a'));
  assertSafe(parts, plan, new Set(['x', 'd']), viewOf);
  const chained = new Map([['v', 'w'], ['w', 'a']]); // a view of a view of a
  const plan2 = planBuffers(parts, () => 16, new Set(['x', 'd']), chained);
  assert.notEqual(plan2.slotOf.get('c'), plan2.slotOf.get('a'));
});

test('a scratch value two parts write keeps one buffer, free after its last reader', () => {
  const parts = [{ refs: [], out: 'd#links' }, { refs: ['i'], out: 'd#links' }, { refs: ['x', 'd#links'], out: 'd' }, { refs: ['d'], out: 'e' }];
  const plan = planBuffers(parts, () => 16, new Set(['x', 'i']));
  assert.equal(plan.slotBytes.length, 2); // d#links and e share one
  assert.equal(plan.slotOf.get('e'), plan.slotOf.get('d#links'));
  assertSafe(parts, plan, new Set(['x', 'i']));
});

for (const name of readdirSync(new URL('../../fixtures/ir/', import.meta.url))) {
  test(`${name}: no output overwrites a value that is still needed, and memory shrinks`, () => {
    const ir = JSON.parse(fixture(`fixtures/ir/${name}/graph.json`));
    const metas = new Map(ir.inputs.map((i) => [i.name, i]));
    for (const n of ir.nodes) for (const o of n.outs ? n.outs.filter(Boolean) : [{ name: n.name, ...n.out }]) metas.set(o.name, o);
    const bytesOf = (v) => Math.max(4, 4 * metas.get(v).shape.reduce((a, b) => a * b, 1));
    // the nodes the runtime actually runs: transposes read in place and fused leaves change lifetimes
    // free views run no kernel and read their source's buffer (as the runtime does)
    const nodes = lower(ir);
    for (const n of nodes) if (!n.outs && !metas.has(n.name)) metas.set(n.name, n.out); // made by lower.js, as the runtime does
    const viewOf = new Map(nodes.filter((n) => n.view).map((n) => [n.name, n.args[0].ref]));
    const parts = nodes.filter((n) => !n.view).flatMap((n) => generateNode(n, (r) => metas.get(r))).filter((p) => p.numel > 0);
    for (const p of parts) if (p.scratch) metas.set(p.out, p.scratch);
    const pinned = new Set([...ir.inputs.map((i) => i.name), ...ir.outputs.map((o) => o.ref)]);
    const plan = planBuffers(parts, bytesOf, pinned, viewOf);
    assertSafe(parts, plan, pinned, viewOf);
    const planned = plan.slotBytes.reduce((a, b) => a + b, 0);
    const all = parts.filter((p) => !pinned.has(p.out)).reduce((a, p) => a + bytesOf(p.out), 0);
    if (all === 0) return; // everything pinned: nothing to share
    assert.ok(planned < all, `planned ${planned} of ${all}`);
  });
}

test('checkSizes names the value and the limit', () => {
  const metas = new Map([['ok', { shape: [10] }], ['huge', { shape: [1024, 1024] }]]);
  assert.throws(() => checkSizes(metas, { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 28 }),
    /value huge is 4194304 bytes, more than this GPU's limit \(1048576\)/);
  checkSizes(metas, { maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28 });
});
