// Graph lowering (performance sub-project): pure logic, no GPU.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ELEMENTWISE } from '../kernels/elementwise.js';
import { lower, refsOf } from '../lower.js';
import { fixture } from './helpers.js';

const load = (name) => JSON.parse(fixture(`fixtures/ir/${name}/graph.json`));
const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const MATMUL = ['aten.mm.default', 'aten.addmm.default'];
const valuesOf = (n) => (n.outs ? n.outs.filter(Boolean).map((o) => o.name) : [n.name]);

test('gpt_tiny_dropout: each dropout mask runs as its own kernel (the forward multiply and the gradient read it)', () => {
  assert.ok('wgdt.dropout_mask.default' in ELEMENTWISE);
  const masks = lower(load('gpt_tiny_dropout')).filter((n) => n.op === 'wgdt.dropout_mask.default');
  assert.equal(masks.length, 7);
});

test('the dropout mask WGSL declares no name of a WGSL built-in (WebKit compiles the iPhone shaders)', () => {
  const node = { name: 'm', op: 'wgdt.dropout_mask.default', kwargs: {}, out: { dtype: 'float32', shape: [16] },
    args: [{ ref: 'seed' }, { ref: 'step' }, [16], 0.2, 0, 51, 1.25] };
  const { code } = ELEMENTWISE[node.op](node, () => ({ dtype: 'int32', shape: [] }));
  for (const builtin of ['step', 'select', 'min', 'max', 'sign', 'round']) {
    assert.doesNotMatch(code, new RegExp(String.raw`\b(let|var|fn)\s+${builtin}\b|[(,]\s*${builtin}\s*:`), builtin);
  }
});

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

// ---- fusing element-wise chains ----
const ELEMENTWISE_OPS = new Set(Object.keys(ELEMENTWISE));
const leaves = (n) => new Set(refsOf(n.args));
const fusedOf = (v) => (Array.isArray(v) ? v.flatMap(fusedOf) : v?.fused ? [v.fused, ...fusedOf(v.fused.args)] : []);
const f32 = (shape) => ({ dtype: 'float32', shape });
const ew = (name, op, args, shape = [4]) => ({ name, op, args, kwargs: {}, out: f32(shape) });
const graph = (inputs, nodes, out) => ({ inputs: inputs.map((name) => ({ name, ...f32([4]) })), nodes, outputs: [{ ref: out, role: 'loss' }] });

test('fusion inlines single-reader element-wise chains', () => {
  for (const name of ['bench_mlp', 'cnn_zoo', 'mnist_cnn', 'spiral_mlp']) {
    const ir = load(name);
    const fused = lower(ir), plain = lower(ir, { fuse: false });
    assert.ok(fused.length < plain.length, `${name}: ${fused.length} kernels fused, ${plain.length} unfused`);
    const outputs = new Set(ir.outputs.map((o) => o.ref));
    const inlined = fused.flatMap((n) => fusedOf(n.args));
    assert.equal(fused.length + inlined.length, plain.length, `${name}: nodes were lost or duplicated`);
    const allRefs = fused.flatMap((n) => refsOf(n.args));
    for (const e of inlined) {
      assert.ok(ELEMENTWISE_OPS.has(e.op), `${name}: fused ${e.op}`);
      assert.ok(!outputs.has(e.name), `${name}: fused graph output ${e.name}`);
      assert.ok(!allRefs.includes(e.name), `${name}: ${e.name} is fused but still read`);
    }
    for (const n of fused.filter((x) => fusedOf(x.args).length)) {
      assert.ok(ELEMENTWISE_OPS.has(n.op), `${name}: ${n.op} has fused operands`);
      assert.ok(leaves(n).size <= 7, `${name}: ${n.name} reads ${leaves(n).size} buffers`);
      for (const e of fusedOf(n.args)) {
        const one = e.out.shape.reduce((a, b) => a * b, 1) === 1;
        assert.ok(one || JSON.stringify(e.out.shape) === JSON.stringify(n.out.shape), `${name}: ${e.name} ${JSON.stringify(e.out.shape)} in ${JSON.stringify(n.out.shape)}`);
      }
    }
  }
});

test('a value read twice is not fused', () => {
  const twoReaders = graph(['x'], [ew('a', 'aten.neg.default', [{ ref: 'x' }]), ew('b', 'aten.exp.default', [{ ref: 'a' }]),
    ew('c', 'aten.mul.Tensor', [{ ref: 'a' }, { ref: 'b' }])], 'c');
  assert.deepEqual(lower(twoReaders).map((n) => n.name), ['a', 'c']); // b (one reader) is fused into c; a is not
  const sameReaderTwice = graph(['x'], [ew('a', 'aten.neg.default', [{ ref: 'x' }]), ew('b', 'aten.mul.Tensor', [{ ref: 'a' }, { ref: 'a' }])], 'b');
  assert.deepEqual(lower(sameReaderTwice).map((n) => n.name), ['a', 'b']);
});

test('a broadcast operand and a non-element-wise reader are not fused', () => {
  const broadcast = graph(['x'], [ew('a', 'aten.neg.default', [{ ref: 'x' }]),
    ew('b', 'aten.mul.Tensor', [{ ref: 'a' }, { ref: 'y' }], [3, 4])], 'b');
  broadcast.inputs.push({ name: 'y', ...f32([3, 4]) });
  assert.deepEqual(lower(broadcast).map((n) => n.name), ['a', 'b']);
  const summed = graph(['x'], [ew('a', 'aten.neg.default', [{ ref: 'x' }]),
    { name: 's', op: 'aten.sum.dim_IntList', args: [{ ref: 'a' }, [0]], kwargs: {}, out: f32([]) }], 's');
  assert.deepEqual(lower(summed).map((n) => n.name), ['a', 's']);
});

test('a fused kernel stops growing at 7 input buffers', () => {
  const inputs = Array.from({ length: 10 }, (_, k) => `x${k}`);
  const nodes = [];
  for (let k = 1; k < 10; k++) nodes.push(ew(`s${k}`, 'aten.add.Tensor', [{ ref: k === 1 ? 'x0' : `s${k - 1}` }, { ref: `x${k}` }]));
  const lowered = lower(graph(inputs, nodes, 's9'));
  assert.ok(lowered.length > 1 && lowered.length < nodes.length, `${lowered.length} kernels`);
  for (const n of lowered) assert.ok(leaves(n).size <= 7, `${n.name} reads ${leaves(n).size} buffers`);
});

test('a one-element operand fuses into a reader of any shape', () => {
  for (const shape of [[], [1], [1, 1]]) {
    const g = graph(['x'], [ew('s', 'aten.mul.Scalar', [{ ref: 'lr' }, 0.1], shape),
      ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }], [4])], 'y');
    g.inputs.push({ name: 'lr', ...f32(shape) });
    const lowered = lower(g);
    assert.deepEqual(lowered.map((n) => n.name), ['y'], JSON.stringify(shape));
    assert.deepEqual(fusedOf(lowered[0].args).map((e) => e.name), ['s']);
  }
});

test('a one-element operand read twice or a graph output is not fused', () => {
  const twice = graph(['x'], [ew('s', 'aten.neg.default', [{ ref: 'lr' }], []),
    ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }]), ew('z', 'aten.add.Tensor', [{ ref: 'y' }, { ref: 's' }])], 'z');
  twice.inputs.push({ name: 'lr', ...f32([]) });
  assert.ok(lower(twice).some((n) => n.name === 's'));
  const output = graph(['x'], [ew('s', 'aten.neg.default', [{ ref: 'lr' }], []),
    ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }])], 'y');
  output.inputs.push({ name: 'lr', ...f32([]) });
  output.outputs.push({ ref: 's', role: 'state' });
  assert.ok(lower(output).some((n) => n.name === 's'));
});

test('one-element operands still respect the 7-buffer limit', () => {
  // y = x0 * s1 * ... * s8, each s_k = neg(l_k): every fused scalar adds a leaf
  const nodes = [];
  for (let k = 1; k <= 8; k++) nodes.push(ew(`s${k}`, 'aten.neg.default', [{ ref: `l${k}` }], []));
  for (let k = 1; k <= 8; k++) nodes.push(ew(`y${k}`, 'aten.mul.Tensor', [{ ref: k === 1 ? 'x0' : `y${k - 1}` }, { ref: `s${k}` }]));
  const g = graph(['x0'], nodes, 'y8');
  for (let k = 1; k <= 8; k++) g.inputs.push({ name: `l${k}`, ...f32([]) });
  for (const n of lower(g)) assert.ok(leaves(n).size <= 7, `${n.name} reads ${leaves(n).size} buffers`);
});

test('transformers: clones and aliases are gone, and a bmm reads a transposed operand in place', () => {
  for (const name of ['gpt_tiny', 'gpt_tiny_adamw', 'gpt_tiny_muon', 'transformer_zoo']) {
    const ir = load(name);
    const nodes = lower(ir, { fuse: false });
    const outputs = new Set(ir.outputs.map((o) => o.ref));
    const left = nodes.filter((n) => ['aten.clone.default', 'aten.alias.default'].includes(n.op) && !outputs.has(n.name));
    assert.deepEqual(left.map((n) => n.name), [], name);
    assert.ok(nodes.some((n) => n.op === 'aten.bmm.default' && n.args.some((a) => a.t)), `${name}: no bmm reads in place`);
  }
});

// ---- zero-copy views: view, squeeze and unsqueeze of a packed value are its bytes under a new shape ----
const VIEWS = new Set(['aten.view.default', 'aten.squeeze.dims', 'aten.unsqueeze.default']);

test("views of packed values are marked free (no kernel, the source's buffer), except graph outputs", () => {
  for (const name of ['gpt_tiny_adamw', 'mnist_cnn', 'bench_mlp']) {
    const ir = load(name);
    const outputs = new Set(ir.outputs.map((o) => o.ref));
    const views = lower(ir).filter((n) => VIEWS.has(n.op));
    assert.ok(views.length > 0, `${name} has no views`);
    for (const n of views) assert.equal(n.view, outputs.has(n.name) ? undefined : true, `${name}: ${n.name}`);
  }
});

test('a view that is a graph output keeps its copy; views: false copies every view', () => {
  const ir = { inputs: [{ name: 'x', ...f32([2, 3]) }], outputs: [{ ref: 'v2', role: 'loss' }], nodes: [
    { name: 'v1', op: 'aten.view.default', args: [{ ref: 'x' }, [6]], kwargs: {}, out: f32([6]) },
    { name: 'v2', op: 'aten.unsqueeze.default', args: [{ ref: 'v1' }, 0], kwargs: {}, out: f32([1, 6]) }] };
  assert.deepEqual(lower(ir).map((n) => [n.name, n.view]), [['v1', true], ['v2', undefined]]);
  assert.deepEqual(lower(ir, { views: false }).map((n) => n.view), [undefined, undefined]);
});

// ---- split-K: a matmul with few output tiles and a long K runs as S partial matmuls over K chunks, then a sum ----
/** A graph of one matmul node g (op, operand shapes, out shape), read by the graph output (plus `extra` nodes). */
test('an expand that keeps the shape is an alias; a broadcast or a graph output keeps its node', () => {
  const ex = (name, src, shape) => ({ name, op: 'aten.expand.default', args: [{ ref: src }, shape], kwargs: {}, out: f32(shape) });
  const same = graph(['x'], [ex('e', 'x', [4]), ew('y', 'aten.neg.default', [{ ref: 'e' }])], 'y');
  const lowered = lower(same);
  assert.deepEqual(lowered.map((n) => n.name), ['y']);
  assert.deepEqual(lowered[0].args, [{ ref: 'x' }]);
  const broadcast = graph(['x'], [ex('e', 'x', [3, 4]), ew('y', 'aten.neg.default', [{ ref: 'e' }], [3, 4])], 'y');
  assert.deepEqual(lower(broadcast).map((n) => n.name), ['e', 'y']);
  const output = graph(['x'], [ex('e', 'x', [4]), ew('y', 'aten.neg.default', [{ ref: 'e' }])], 'y');
  output.outputs.push({ ref: 'e', role: 'state' });
  assert.ok(lower(output).some((n) => n.name === 'e'));
});

function matmulGraph(op, shapes, out, extra = []) {
  const names = ['c', 'x', 'y'].slice(3 - shapes.length);
  return { inputs: shapes.map((shape, k) => ({ name: names[k], ...f32(shape) })),
    outputs: [{ ref: 'g', role: 'loss' }, ...extra.map((n) => ({ ref: n.name, role: 'loss' }))],
    nodes: [{ name: 'g', op, args: names.map((ref) => ({ ref })), kwargs: {}, out: f32(out) }, ...extra] };
}
const split = (nodes) => nodes.filter((n) => n.split).map((n) => [n.name, n.split, n.out.shape]);
const gradient = () => matmulGraph('aten.mm.default', [[128, 768], [768, 512]], [128, 512]);

test('splitK: a matmul with few output tiles and a long K becomes S partial matmuls and a sum', () => {
  const ops = lower(gradient()).map((n) => [n.name, n.op, n.split, n.out.shape]);
  // 16 tiles, K 768: S = min(ceil(256 / 16), floor(768 / 128), 16) = 6
  assert.deepEqual(ops, [['g_splitk', 'aten.mm.default', 6, [6, 128, 512]], ['g', 'aten.sum.dim_IntList', undefined, [128, 512]]]);
  assert.deepEqual(lower(gradient())[1].args, [{ ref: 'g_splitk' }, [0], false]);
});

test('splitK leaves alone: addmm, K 255, 256 tiles, splitK: false; K 256 splits in two', () => {
  assert.deepEqual(split(lower(matmulGraph('aten.addmm.default', [[512], [128, 768], [768, 512]], [128, 512]))), []);
  assert.deepEqual(split(lower(matmulGraph('aten.mm.default', [[256, 255], [255, 256]], [256, 256]))), []);
  assert.deepEqual(split(lower(matmulGraph('aten.mm.default', [[1024, 768], [768, 1024]], [1024, 1024]))), []);
  assert.deepEqual(split(lower(gradient(), { splitK: false })), []);
  assert.deepEqual(split(lower(matmulGraph('aten.mm.default', [[128, 256], [256, 128]], [128, 128]))), [['g_splitk', 2, [2, 128, 128]]]);
});

test('splitK: thresholds as an option; a bmm splits per batch', () => {
  // 4 tiles, K 512: S = min(64, 4, 16) = 4
  assert.deepEqual(split(lower(matmulGraph('aten.bmm.default', [[4, 64, 512], [4, 512, 64]], [4, 64, 64]))), [['g_splitk', 4, [4, 4, 64, 64]]]);
  const small = matmulGraph('aten.mm.default', [[8, 64], [64, 8]], [8, 8]);
  assert.deepEqual(split(lower(small)), []);
  assert.deepEqual(split(lower(small, { splitK: { minK: 16, minChunk: 8 } })), [['g_splitk', 8, [8, 8, 8]]]); // min(256, 8, 16)
});

test('splitK: a split value read by two nodes keeps one partial node and its name', () => {
  const h = { name: 'h', op: 'aten.mul.Tensor', args: [{ ref: 'g' }, { ref: 'g' }], kwargs: {}, out: f32([128, 512]) };
  const nodes = lower(matmulGraph('aten.mm.default', [[128, 768], [768, 512]], [128, 512], [h]));
  assert.equal(nodes.filter((n) => n.name === 'g_splitk').length, 1);
  assert.equal(nodes.find((n) => n.name === 'g').op, 'aten.sum.dim_IntList');
  assert.deepEqual(nodes.find((n) => n.name === 'h').args, [{ ref: 'g' }, { ref: 'g' }]);
});

const sumGraph = (shape, dims, out, keepdim = false) => ({ inputs: [{ name: 'x', ...f32(shape) }],
  nodes: [{ name: 's', op: 'aten.sum.dim_IntList', args: [{ ref: 'x' }, dims, keepdim], kwargs: {}, out: f32(out) }],
  outputs: [{ ref: 's', role: 'loss' }] });
const sumSplit = (nodes) => nodes.find((n) => n.name === 's_sumview')?.args[1][0] ?? null; // S, or null if not split

test('splitSum: a bias-gradient sum runs as a view, partial sums and a sum keeping the name', () => {
  const ir = sumGraph([48, 64, 128], [0, 1], [128]);
  const lowered = lower(ir);
  assert.deepEqual(lowered.map((n) => n.name), ['s_sumview', 's_sumparts', 's']);
  assert.deepEqual(lowered[0].args, [{ ref: 'x' }, [128, 24, 128]]);
  assert.equal(lowered[0].view, true);
  assert.deepEqual(lowered[1].out.shape, [128, 128]);
  assert.deepEqual(lowered[1].args, [{ ref: 's_sumview' }, [1], false]);
  assert.deepEqual(lowered[2].args, [{ ref: 's_sumparts' }, [0], false]);
  assert.equal(lowered[2].out, ir.nodes[0].out);
});

test('splitSum: the loss sum over every dim and an R with few divisors', () => {
  assert.equal(sumSplit(lower(sumGraph([3072], [], []))), 192);
  assert.equal(sumSplit(lower(sumGraph([1000, 7], [0], [7]))), 50);
  assert.equal(sumSplit(lower(sumGraph([257, 7], [0], [7]))), null);
});

test('splitSum leaves alone: many outputs, short reductions, trailing dims, keepdim, splitSum: false', () => {
  assert.equal(sumSplit(lower(sumGraph([48, 64, 128], [0], [64, 128]))), null);
  assert.equal(sumSplit(lower(sumGraph([3072, 8192], [0], [8192]))), null);
  assert.equal(sumSplit(lower(sumGraph([128, 3072], [1], [128]))), null);
  assert.equal(sumSplit(lower(sumGraph([3072, 128], [0], [1, 128], true))), null);
  assert.equal(sumSplit(lower(sumGraph([48, 64, 128], [0, 1], [128]), { splitSum: false })), null);
});

test('splitSum with views: false copies the view', () => {
  const view = lower(sumGraph([48, 64, 128], [0, 1], [128]), { views: false }).find((n) => n.name === 's_sumview');
  assert.ok(view && !view.view);
});

test('splitSum leaves alone a sum with kwargs or a non-float32 input (it would mislabel the data)', () => {
  const withDtype = sumGraph([3072, 128], [0], [128]);
  withDtype.nodes[0].kwargs = { dtype: 'float32' };
  assert.equal(sumSplit(lower(withDtype)), null);
  const intInput = sumGraph([3072, 128], [0], [128]);
  intInput.inputs[0].dtype = 'int64';
  assert.equal(sumSplit(lower(intInput)), null);
});
