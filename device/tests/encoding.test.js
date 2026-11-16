import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import { contentId, decodeTensorSet, encodeTensorSet, float16Bits, gzip } from '../encoding.js';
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

// ---- float16 (encoding version 2) ----
const tx = (name) => new Uint8Array(fixture(`fixtures/transfer/${name}`));
const SETS = JSON.parse(fixture('fixtures/transfer/sets.json'));

/** Rewrite a set's header entries (edit(entries, prefix view)) and re-pack the file with the same data region. */
function rewrite(bytes, edit, version) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hlen = view.getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hlen)));
  edit(header.tensors);
  const h = new TextEncoder().encode(JSON.stringify(header));
  const align = (n) => Math.ceil(n / 256) * 256;
  const oldStart = align(12 + hlen), newStart = align(12 + h.length);
  const out = new Uint8Array(newStart + bytes.length - oldStart);
  out.set(bytes.subarray(0, 12));
  const ov = new DataView(out.buffer);
  ov.setUint32(8, h.length, true);
  if (version !== undefined) ov.setUint32(4, version, true);
  out.set(h, 12);
  out.set(bytes.subarray(oldStart), newStart);
  return out;
}

test('decodes host-written float16 sets to the host bits and scales', () => {
  for (const [file, want] of Object.entries(SETS)) {
    const set = decodeTensorSet(tx(file));
    for (const [name, w] of Object.entries(want)) {
      const t = set.get(name);
      assert.equal(t.dtype, 'float32', `${file} ${name}`);
      assert.equal(t.wire, 'float16', `${file} ${name}`);
      assert.deepEqual(t.shape, w.shape, `${file} ${name}`);
      assert.ok(t.data instanceof Uint16Array, `${file} ${name}`);
      assert.deepEqual([...float16Bits(t)], w.bits, `${file} ${name}`);
      assert.equal(t.shuffle, w.shuffle ?? undefined, `${file} ${name}`);
      assert.equal(t.scaleExp, w.scale_exp ?? 0, `${file} ${name}`);
    }
  }
  const mixed = decodeTensorSet(tx('mixed.wgts')); // version 2 with float32 (shuffled) and int64 next to float16
  assert.equal(mixed.get('full').wire, undefined);
  assert.deepEqual([...mixed.get('full').data], [Math.fround(0.1), 3]);
  assert.deepEqual([...mixed.get('y').data], [3, -1]);
  assert.equal(mixed.get('y').dtype, 'int64');
});

test('re-encodes host change sets byte for byte (version 2, scale_exp always written)', () => {
  for (const f of ['change_small.wgts', 'spiral_change.wgts']) { // change sets (spiral_change: 2 byte planes); weight sets carry no scale_exp
    const bytes = tx(f);
    assert.deepEqual(encodeTensorSet(decodeTensorSet(bytes)), bytes, f);
  }
  const set = new Map([['w', { dtype: 'float32', wire: 'float16', shape: [3], data: Uint16Array.of(1, 2, 3) }]]);
  const bytes = encodeTensorSet(set); // no scaleExp: written as 0
  assert.equal(new DataView(bytes.buffer).getUint32(4, true), 2);
  assert.match(new TextDecoder().decode(bytes.subarray(12, 200)), /"offset":0,"scale_exp":0,"shape":\[3\]/);
  assert.equal(decodeTensorSet(bytes).get('w').scaleExp, 0);
  assert.throws(() => encodeTensorSet(new Map([['w', { ...set.get('w'), data: Float32Array.of(1, 2, 3) }]])), /Uint16Array/);
  assert.throws(() => encodeTensorSet(new Map([['w', { ...set.get('w'), scaleExp: 300 }]])), /scale_exp/);
});

test('float16Values decodes exactly, as the host does', async () => {
  const { float16Values } = await import('../encoding.js');
  const sizes = JSON.parse(fixture('fixtures/transfer/sizes.json'));
  for (const d of sizes.decode) {
    const got = float16Values(Uint16Array.from(d.bits));
    assert.deepEqual([...new Uint32Array(got.buffer)], d.values);
  }
  assert.deepEqual([...float16Values(Uint16Array.of(0x3C00, 0x8001), 3)], [0.125, -(2 ** -27)]);
});

test('refuses bad float16 tensors', () => {
  const small = tx('change_small.wgts');
  const entry = (n, f) => (es) => f(es.find((e) => e.name === n));
  assert.throws(() => decodeTensorSet(rewrite(small, () => {}, 1)), /version/);
  assert.throws(() => decodeTensorSet(rewrite(small, entry('a', (e) => { e.scale_exp = 256; }))), /scale_exp/);
  assert.throws(() => decodeTensorSet(rewrite(small, entry('a', (e) => { e.scale_exp = 1.5; }))), /scale_exp/);
  assert.throws(() => decodeTensorSet(rewrite(small, entry('a', (e) => { e.shuffle = 4; }))), /shuffle/);
  assert.throws(() => decodeTensorSet(rewrite(small, entry('a', (e) => { e.nbytes = 12; }))), /nbytes/);
  assert.throws(() => decodeTensorSet(rewrite(small, entry('c', (e) => { e.scale_exp = -200; }))), /float32/);
  const mixed = tx('mixed.wgts');
  assert.throws(() => decodeTensorSet(rewrite(mixed, entry('full', (e) => { e.scale_exp = 0; }))), /scale_exp/);
  const inf = small.slice(); // 'a' is the first tensor: its first value at the data start
  const hlen = new DataView(inf.buffer).getUint32(8, true);
  new DataView(inf.buffer).setUint16(Math.ceil((12 + hlen) / 256) * 256, 0x7C00, true);
  assert.throws(() => decodeTensorSet(inf), /infinity or NaN/);
});

// ---- float16 as 2 byte planes (spec/encoding.md, "Byte shuffle"; lossless float16 plan, Task 2) ----

test('shuffled and plain float16 sets decode to the same values', () => {
  const planes = decodeTensorSet(tx('mixed.wgts')), plain = decodeTensorSet(tx('mixed_plain.wgts'));
  assert.equal(planes.get('half').shuffle, 2);
  assert.equal(plain.get('half').shuffle, undefined);
  assert.deepEqual([...float16Bits(planes.get('half'))], [...plain.get('half').data]);
  assert.equal(float16Bits(plain.get('half')), plain.get('half').data); // element order: no copy
  for (const k of ['full', 'y']) assert.deepEqual([...planes.get(k).data], [...plain.get(k).data], k);
});

test('refuses shuffle values a wire dtype may not carry', () => {
  const mixed = tx('mixed.wgts');
  const entry = (n, f) => (es) => f(es.find((e) => e.name === n));
  assert.throws(() => decodeTensorSet(rewrite(mixed, entry('full', (e) => { e.shuffle = 2; }))), /shuffle/);
  assert.throws(() => decodeTensorSet(rewrite(mixed, entry('half', (e) => { e.shuffle = 4; }))), /shuffle/);
  assert.throws(() => decodeTensorSet(rewrite(mixed, entry('half', (e) => { e.shuffle = 3; }))), /shuffle/);
  assert.throws(() => decodeTensorSet(rewrite(mixed, entry('y', (e) => { e.shuffle = 2; }))), /shuffle/);
  const int = new Map([['i', { dtype: 'int32', shape: [2], data: Int32Array.of(1, 2), shuffle: 2 }]]);
  assert.throws(() => encodeTensorSet(int), /shuffle/);
  const f16 = { dtype: 'float32', wire: 'float16', shape: [2], data: Uint16Array.of(1, 2) };
  assert.throws(() => encodeTensorSet(new Map([['w', { ...f16, shuffle: 4 }]])), /shuffle/);
});

test('an infinity pattern in the high plane of a shuffled tensor is refused', () => {
  const bytes = tx('spiral_change.wgts').slice(); // '0.weight' first: 32 values, high plane at data start + 32
  const hlen = new DataView(bytes.buffer).getUint32(8, true);
  bytes[Math.ceil((12 + hlen) / 256) * 256 + 32 + 5] = 0x7C;
  bytes[Math.ceil((12 + hlen) / 256) * 256 + 5] = 0x00;
  assert.throws(() => decodeTensorSet(bytes), /infinity or NaN/);
});

test('gzip gives one gzip member of the bytes (an upload with upload_encoding "gzip")', async () => {
  const inflate = async (b) => new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const set = tx('spiral_change.wgts');
  const gz = await gzip(set);
  assert.deepEqual([gz[0], gz[1]], [0x1f, 0x8b]);
  assert.deepEqual(await inflate(gz), new Uint8Array(set));
  assert.deepEqual(await inflate(await gzip(new Uint8Array(0))), new Uint8Array(0));
});
