import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { contentId, decodeTensorSet, encodeTensorSet } from '../encoding.js';
import { requireRealAdapter } from '../gpu.js';
import { closeBrowser, evaluate } from './browser.js';
import { fixture, loadEnv } from './helpers.js';

after(closeBrowser);

test('decodes the probe fixture', () => {
  const probe = decodeTensorSet(fixture('fixtures/ir/spiral_mlp/probe.wgts'));
  assert.deepEqual([...probe.keys()], ['x', 'y']);
  const x = probe.get('x'), y = probe.get('y');
  assert.equal(x.dtype, 'float32');
  assert.deepEqual(x.shape, [8, 2]);
  assert.ok(x.data instanceof Float32Array);
  assert.equal(y.dtype, 'int64');
  assert.ok(y.data instanceof Int32Array);
  const labels = loadEnv().get([...loadEnv().keys()][5]); // 6th graph input is y
  assert.deepEqual([...y.data], [...labels.data]);
});

test('rejects bad magic', () => {
  const bad = new Uint8Array(fixture('fixtures/ir/spiral_mlp/probe.wgts'));
  bad[0] = 0x58;
  assert.throws(() => decodeTensorSet(bad), /magic/);
});

test('requireRealAdapter rejects fallback and missing adapters', () => {
  assert.throws(() => requireRealAdapter({ info: { isFallbackAdapter: true } }), /fallback/);
  assert.throws(() => requireRealAdapter(null), /no WebGPU adapter/);
  // review fix: older Chrome exposes the flag on the adapter itself; SwiftShader is Chrome's software GPU
  assert.throws(() => requireRealAdapter({ isFallbackAdapter: true, info: {} }), /fallback/);
  assert.throws(() => requireRealAdapter({ info: { vendor: 'google', architecture: 'swiftshader' } }), /fallback/);
  assert.ok(requireRealAdapter({ info: { vendor: 'nvidia', architecture: 'blackwell' } }));
});

test('the test page has a real GPU', async () => {
  const info = await evaluate(async () => {
    const { getDevice } = await import('/device/gpu.js');
    await getDevice();
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    return { vendor: a.info.vendor, fallback: a.info.isFallbackAdapter };
  });
  assert.equal(info.fallback, false);
  assert.ok(info.vendor.length > 0);
});

test('compileNode returns a pipeline and reports bad WGSL', async () => {
  const result = await evaluate(async () => {
    const { compileNode, getDevice } = await import('/device/gpu.js');
    const { KERNELS } = await import('/device/kernels/index.js');
    const device = await getDevice();
    const ir = await (await fetch('/fixtures/ir/spiral_mlp/graph.json')).json();
    const metas = new Map([...ir.inputs.map((i) => [i.name, i]), ...ir.nodes.map((n) => [n.name, n.out])]);
    const metaOf = (r) => metas.get(r);
    const tanh = ir.nodes.find((n) => n.op === 'aten.tanh.default');
    const [ok] = await compileNode(device, tanh, metaOf);
    KERNELS['test.bad'] = () => ({ code: 'not wgsl', refs: [], numel: 1 });
    let error = 'no error';
    try {
      await compileNode(device, { name: 'bad', op: 'test.bad', args: [], kwargs: {}, out: { dtype: 'float32', shape: [1] } }, metaOf);
    } catch (e) { error = e.message; } finally { delete KERNELS['test.bad']; }
    return { hasPipeline: !!ok.pipeline, refs: ok.refs, numel: ok.numel, error };
  });
  assert.equal(result.hasPipeline, true);
  assert.deepEqual(result.refs, ['addmm']);
  assert.equal(result.numel, 128);
  assert.match(result.error, /test\.bad/);
});

test('runNode reports a missing kernel', async () => {
  const message = await evaluate(async () => {
    const { getDevice, runNode } = await import('/device/gpu.js');
    const node = { name: 'b', op: 'aten.bogus.default', args: [], kwargs: {}, out: { dtype: 'float32', shape: [1] } };
    try { await runNode(await getDevice(), node, new Map(), () => undefined); return 'no error'; } catch (e) { return e.message; }
  });
  assert.match(message, /no kernel/);
});

test('re-encodes Python-written tensor sets byte for byte', () => {
  for (const f of ['weights.wgts', 'probe.wgts', 'chunk.wgts', 'epoch.wgts']) {
    const bytes = new Uint8Array(fixture(`fixtures/ir/spiral_mlp/${f}`));
    assert.deepEqual(encodeTensorSet(decodeTensorSet(bytes)), bytes, f);
  }
});

test('contentId is the sha256 hex of the bytes', async () => {
  assert.equal(await contentId(new TextEncoder().encode('abc')),
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('decodes a Python-shuffled tensor set to the same tensors', () => {
  const plain = decodeTensorSet(fixture('fixtures/ir/spiral_mlp/weights.wgts'));
  const shuffled = decodeTensorSet(fixture('fixtures/ir/spiral_mlp/weights.shuffled.wgts'));
  assert.deepEqual([...shuffled.keys()], [...plain.keys()]);
  for (const [name, t] of plain) {
    const s = shuffled.get(name);
    assert.deepEqual(s.shape, t.shape);
    assert.deepEqual(new Uint8Array(s.data.buffer), new Uint8Array(t.data.buffer), name); // bit for bit
  }
});

test('refuses a bad shuffle', () => {
  const bytes = new Uint8Array(fixture('fixtures/ir/spiral_mlp/weights.shuffled.wgts'));
  const hlen = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
  const text = new TextDecoder().decode(bytes.subarray(12, 12 + hlen));
  const patched = (from, to) => {
    const out = bytes.slice();
    out.set(new TextEncoder().encode(text.replace(from, to)), 12); // same length: offsets stay
    return out;
  };
  assert.throws(() => decodeTensorSet(patched('"shuffle":4', '"shuffle":2')), /shuffle/);
  assert.throws(() => decodeTensorSet(patched('"wire_dtype":"float32"', '"wire_dtype":"float33"')), /dtype/);
  const probe = new Uint8Array(fixture('fixtures/ir/spiral_mlp/probe.wgts')); // y is int64 on the wire as int32
  const ph = new DataView(probe.buffer, probe.byteOffset).getUint32(8, true);
  const ptext = new TextDecoder().decode(probe.subarray(12, 12 + ph));
  const bad = ptext.replace('"name":"y","nbytes":32,"offset":256,"shape":[8],', '"name":"y","nbytes":32,"offset":256,"shape":[8],"shuffle":4,');
  assert.notEqual(bad, ptext);
  const grown = new Uint8Array(probe.length);
  grown.set(probe);
  grown.set(new TextEncoder().encode(bad), 12); // the header still fits before the data (256-byte padding)
  new DataView(grown.buffer).setUint32(8, new TextEncoder().encode(bad).length, true);
  assert.throws(() => decodeTensorSet(grown), /shuffle/);
});
