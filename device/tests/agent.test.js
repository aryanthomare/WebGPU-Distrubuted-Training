// Device agent protocol logic against fake I/O and a fake runtime (no browser, no network).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Agent, cacheBudget } from '../agent/agent.js';
import { contentId, decodeTensorSet, encodeTensorSet } from '../encoding.js';
import { fixture } from './helpers.js';

const fx = (name) => new Uint8Array(fixture(`fixtures/ir/spiral_mlp/${name}`));
const CHUNK_ROWS = decodeTensorSet(fx('chunk.wgts')).get('x').shape[0];

async function setup({ corrupt = 0, loadError, runError, uploadError, badPart = false, cacheBytes = 0, rangeErrors = 0,
  matmulChoice = null, changeError, setErrors = [], uploadFails = 0, onRun = () => {} } = {}) {
  const objs = new Map();
  const add = async (bytes) => { const id = await contentId(bytes); objs.set(id, bytes); return id; };
  const ids = { graph: await add(fx('graph.json')), weights: await add(fx('weights.wgts')),
    probe: await add(fx('probe.wgts')), chunk: await add(fx('chunk.wgts')) };
  ids.parts = [await add(rows(fx('chunk.wgts'), 0, 16)), await add(rows(fx('chunk.wgts'), 16, CHUNK_ROWS))];
  ids.merge = await add(rows(fx('chunk.wgts'), 0, 8)); // any tensor set: the fake runtime only logs the merge
  ids.badMerge = 'f'.repeat(64); // not served: fails its download every time
  const sent = [], fetched = [], uploads = [], uploadOpts = [], log = [];
  const weights = decodeTensorSet(fx('after_chunk.wgts'));
  const changes = decodeTensorSet(fixture('fixtures/transfer/spiral_change.wgts'));
  const reads = { weights: 0, changes: 0 }, named = { weights: [], changes: [] }; // named: the names each read asked for
  let uploadFailsLeft = uploadFails, runs = 0;
  let loads = 0, corruptLeft = corrupt, rangeLeft = rangeErrors;
  const setLeft = [...setErrors]; // errors the next setWeights calls reject with, in order (the GPU's, async)
  const runtime = {
    matmulChoice,
    async setWeights() {
      log.push('set');
      await new Promise((r) => setTimeout(r, 1)); // the GPU's error scopes answer later
      const e = setLeft.shift();
      if (e) throw e;
    },
    async runChunk(chunk) {
      if (runError) throw new Error(runError);
      const n = chunk.get('x').shape[0], steps = n / 8;
      log.push(`run-start ${n}`);
      onRun(++runs); // the test can deliver a message while this part trains
      await new Promise((r) => setTimeout(r, 5));
      log.push(`run-end ${n}`);
      return { losses: Array.from({ length: steps }, (_, i) => 1 - i / 100), steps, gpuMs: 2 };
    },
    async readWeights(names) { reads.weights++; named.weights.push(names ?? null); return weights; },
    async merge(tensors, alpha) { log.push(`merge ${alpha}`); },
    async readChanges(names) {
      reads.changes++;
      named.changes.push(names ?? null);
      if (changeError) throw Object.assign(new Error(changeError), { code: 'non_finite' });
      return changes;
    },
    destroy() {},
  };
  const agent = new Agent({
    send: (m) => { sent.push(m); log.push(`send ${m.type}`); },
    getObject: async (id) => {
      fetched.push(id);
      log.push(`fetch ${id}`);
      if (id === ids.weights && rangeLeft-- > 0) throw new RangeError('Array buffer allocation failed');
      if (badPart && id === ids.parts[1]) return new Uint8Array([1, 2, 3]); // always fails its hash check
      const bytes = objs.get(id);
      if (!bytes) throw new Error(`GET /obj/${id}: 404`);
      if (corruptLeft-- > 0) { const bad = new Uint8Array(bytes); bad[bad.length - 1] ^= 1; return bad; }
      return bytes;
    },
    upload: async (round, bytes, opts) => {
      if (uploadError) throw new Error(uploadError);
      if (uploadFailsLeft-- > 0) throw new Error(`upload for round ${round}: 409 not the current round`);
      uploads.push(bytes);
      uploadOpts.push(opts);
      return `w${round}`;
    },
    loadRuntime: async () => { loads++; if (loadError) throw new Error(loadError); return runtime; },
    cacheBytes,
  });
  return { agent, ids, sent, fetched, uploads, uploadOpts, weights, log, reads, named, loads: () => loads };
}

const probe = (ids, round) => ({ type: 'probe', round, graph_id: ids.graph, weights_id: ids.weights,
  batch_id: ids.probe, hyper: { lr: 0.1 } });
const job = (ids, round, chunkIds = [ids.chunk]) => ({ type: 'job', round, chunk_ids: chunkIds, steps: CHUNK_ROWS / 8,
  hyper: { lr: 0.1 } });

/** Rows [a, b) of an encoded tensor set, re-encoded (a chunk part). */
function rows(bytes, a, b) {
  const out = new Map();
  for (const [name, t] of decodeTensorSet(bytes)) {
    const per = t.shape.slice(1).reduce((x, y) => x * y, 1);
    out.set(name, { dtype: t.dtype, shape: [b - a, ...t.shape.slice(1)], data: t.data.slice(a * per, b * per) });
  }
  return encodeTensorSet(out);
}

test('probe then job sends probe_result and result', async () => {
  const { agent, ids, sent, uploads, weights } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(job(ids, 1));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'result']);
  assert.deepEqual(sent[0], { type: 'probe_result', round: 1, gpu_ms: 2, loss: 1 });
  const r = sent[1];
  assert.equal(r.round, 1);
  assert.equal(r.samples, 8 + CHUNK_ROWS);
  assert.equal(r.weights_id, 'w1');
  assert.equal(r.losses.length, CHUNK_ROWS / 8);
  assert.deepEqual(decodeTensorSet(uploads[0]), weights);
});

// ---- float16 runs (protocol 4) ----
test('a job with result_kind "change" uploads the runtime\'s change set, not its weights', async () => {
  const { agent, ids, sent, uploads, reads } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle({ ...job(ids, 1), result_kind: 'change' });
  assert.deepEqual(reads, { weights: 0, changes: 1 });
  assert.deepEqual(uploads[0], new Uint8Array(fixture('fixtures/transfer/spiral_change.wgts'))); // the host's bytes
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'result']);
  assert.equal(sent[1].weights_id, 'w1');
  const plain = await setup(); // a float32 run's job: weights, as before
  await plain.agent.handle(probe(plain.ids, 1));
  await plain.agent.handle(job(plain.ids, 1));
  assert.deepEqual(plain.reads, { weights: 1, changes: 0 });
});

const inflate = async (bytes) => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());

test('a job with upload_encoding "gzip" uploads the change set gzipped, as application/gzip (protocol 5)', async () => {
  const { agent, ids, sent, uploads, uploadOpts } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle({ ...job(ids, 1), result_kind: 'change', upload_encoding: 'gzip' });
  assert.deepEqual(uploadOpts[0], { contentType: 'application/gzip' });
  assert.deepEqual(await inflate(uploads[0]), new Uint8Array(fixture('fixtures/transfer/spiral_change.wgts')));
  assert.ok(uploads[0].length < fixture('fixtures/transfer/spiral_change.wgts').length);
  assert.equal(sent.at(-1).type, 'result');
});

test('an unknown upload_encoding, or none, uploads the set as it is', async () => {
  for (const extra of [{ upload_encoding: 'zstd' }, {}]) {
    const { agent, ids, uploads, uploadOpts } = await setup();
    await agent.handle(probe(ids, 1));
    await agent.handle({ ...job(ids, 1), result_kind: 'change', ...extra });
    assert.deepEqual(uploads[0], new Uint8Array(fixture('fixtures/transfer/spiral_change.wgts')));
    assert.deepEqual(uploadOpts[0], {}, JSON.stringify(extra));
  }
});

test('a non-finite change is reported as non_finite, uploads nothing and keeps the runtime', async () => {
  const { agent, ids, sent, uploads, loads } = await setup({ changeError: 'non-finite change in 0.weight' });
  await agent.handle(probe(ids, 1));
  await agent.handle({ ...job(ids, 1), result_kind: 'change' });
  assert.deepEqual(uploads, []);
  assert.deepEqual(sent.at(-1), { type: 'error', code: 'non_finite', round: 1, message: 'non-finite change in 0.weight' });
  await agent.handle(probe(ids, 2));
  assert.equal(loads(), 1);
  assert.equal(sent.at(-1).type, 'probe_result');
});

test("probe_result carries the runtime's matmul choice", async () => {
  const choice = { kernel: 'reg8x4', ms: { tiled: 44, reg8: 40, reg8x4: 34 }, pairs: 10, remembered: false };
  const { agent, ids, sent } = await setup({ matmulChoice: choice });
  await agent.handle(probe(ids, 1));
  assert.deepEqual(sent[0].matmul, { kernel: 'reg8x4', tiled_ms: 44, reg8_ms: 40, reg8x4_ms: 34, remembered: false });
  const remembered = await setup({ matmulChoice: { kernel: 'tiled', ms: null, remembered: true } });
  await remembered.agent.handle(probe(remembered.ids, 1));
  assert.deepEqual(remembered.sent[0].matmul, { kernel: 'tiled', tiled_ms: null, reg8_ms: null, reg8x4_ms: null, remembered: true });
});

test('graph is fetched and loaded once across rounds', async () => {
  const { agent, ids, sent, fetched, loads } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(probe(ids, 2));
  assert.equal(fetched.filter((id) => id === ids.graph).length, 1);
  assert.equal(loads(), 1);
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'probe_result']);
});

test('hash mismatch is retried once, then reported', async () => {
  const twice = await setup({ corrupt: 2 });
  await twice.agent.handle(probe(twice.ids, 1));
  assert.deepEqual(twice.sent.map((m) => [m.type, m.code, m.round]), [['error', 'hash_mismatch', 1]]);
  const once = await setup({ corrupt: 1 });
  await once.agent.handle(probe(once.ids, 1));
  assert.deepEqual(once.sent.map((m) => m.type), ['probe_result']);
});

test('unsupported ops and gpu errors are mapped', async () => {
  const ops = await setup({ loadError: 'unsupported ops: aten.foo.default, aten.bar.default' });
  await ops.agent.handle(probe(ops.ids, 1));
  assert.equal(ops.sent[0].code, 'unsupported_ops');
  assert.deepEqual(ops.sent[0].detail.ops, ['aten.foo.default', 'aten.bar.default']);
  const lost = await setup({ runError: 'GPU device lost (destroyed); load the graph again on a new device' });
  await lost.agent.handle(probe(lost.ids, 1));
  assert.deepEqual([lost.sent[0].type, lost.sent[0].code, lost.sent[0].round], ['error', 'gpu_error', 1]);
  await lost.agent.handle(probe(lost.ids, 2));
  assert.equal(lost.loads(), 2); // the runtime is rebuilt after a GPU error
  const big = await setup({ runError: 'chunk has 70000 steps: too many steps (max 65536)' });
  await big.agent.handle(probe(big.ids, 1));
  assert.equal(big.sent[0].code, 'limit_exceeded');
});

test('stale job is ignored', async () => {
  const { agent, ids, sent } = await setup();
  await agent.handle(probe(ids, 2));
  await agent.handle(job(ids, 1));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result']);
});

test('a rejected upload is not reported as a GPU error and keeps the runtime', async () => {
  const { agent, ids, sent, loads } = await setup({ uploadError: 'upload for round 1: 409 not the current round' });
  await agent.handle(probe(ids, 1));
  await agent.handle(job(ids, 1));               // the host already dropped us this round: nothing to send
  await agent.handle(probe(ids, 2));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'probe_result']);
  assert.equal(loads(), 1);
});

// chunks in parts (protocol 2)
test('job prefetches the next part while training the current one', async () => {
  const { agent, ids, sent, log } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(job(ids, 1, ids.parts));
  assert.ok(log.indexOf(`fetch ${ids.parts[1]}`) < log.indexOf('run-end 16'), log.join(' | '));
  const r = sent.at(-1);
  assert.equal(r.type, 'result');
  assert.equal(r.losses.length, CHUNK_ROWS / 8); // 2 + 3 steps
  assert.equal(r.gpu_ms, 4);
  assert.equal(r.samples, 8 + CHUNK_ROWS);
});

test('a failing part fetch reports one error and leaves no unhandled rejection', async () => {
  let unhandled = 0;
  const count = () => { unhandled++; };
  process.on('unhandledRejection', count);
  try {
    const { agent, ids, sent } = await setup({ badPart: true });
    await agent.handle(probe(ids, 1));
    await agent.handle(job(ids, 1, ids.parts));
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(sent.map((m) => [m.type, m.code]), [['probe_result', undefined], ['error', 'hash_mismatch']]);
    const gpu = await setup({ runError: 'GPU device lost (destroyed)' }); // fails before the prefetched part is used
    gpu.agent.probedRound = 1;
    gpu.agent.runtime = { runChunk: async () => { throw new Error('GPU device lost (destroyed)'); }, destroy() {} };
    await gpu.agent.handle(job(gpu.ids, 1, gpu.ids.parts));
    await new Promise((r) => setTimeout(r, 20));
    assert.deepEqual(gpu.sent.map((m) => m.code), ['gpu_error']);
    assert.equal(unhandled, 0);
  } finally {
    process.off('unhandledRejection', count);
  }
});

// ---- weights cache and memory (protocol 3) ----
test('the same weights_id is not fetched again', async () => {
  const { agent, ids, sent, fetched } = await setup({ cacheBytes: 1e9 });
  await agent.handle(probe(ids, 1));
  await agent.handle(probe(ids, 2));
  assert.equal(fetched.filter((id) => id === ids.weights).length, 1);
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'probe_result']);
});

test('weights larger than cacheBytes are fetched every time', async () => {
  const { agent, ids, fetched } = await setup({ cacheBytes: 100 });
  await agent.handle(probe(ids, 1));
  await agent.handle(probe(ids, 2));
  assert.equal(fetched.filter((id) => id === ids.weights).length, 2);
});

test('welcome empties the cache', async () => {
  const { agent, ids, fetched } = await setup({ cacheBytes: 1e9 });
  await agent.handle(probe(ids, 1));
  await agent.handle({ type: 'welcome', accepted: true });
  await agent.handle(probe(ids, 2));
  assert.equal(fetched.filter((id) => id === ids.weights).length, 2);
});

test('a RangeError on probe drops the cache and retries once', async () => {
  const { agent, ids, sent, fetched } = await setup({ cacheBytes: 1e9, rangeErrors: 1 });
  await agent.handle(probe(ids, 1));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result']);
  assert.equal(fetched.filter((id) => id === ids.weights).length, 2);
});

test('a second RangeError reports limit_exceeded', async () => {
  const { agent, ids, sent } = await setup({ rangeErrors: 2 });
  await agent.handle(probe(ids, 1));
  assert.deepEqual(sent.map((m) => [m.type, m.code, m.round]), [['error', 'limit_exceeded', 1]]);
});

test('an out-of-memory error setting the weights drops the cache and retries the probe', async () => {  // final review, Imp. 2
  const oom = () => new RangeError('GPU out-of-memory error (setting weights): injected');
  const { agent, ids, sent, fetched, log } = await setup({ cacheBytes: 1e9, setErrors: [oom()] });
  await agent.handle(probe(ids, 1));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result']);
  assert.equal(fetched.filter((id) => id === ids.weights).length, 2); // the cache was dropped before the retry
  assert.equal(log.filter((l) => l === 'set').length, 2);
  assert.ok(log.indexOf('run-start 8') > log.lastIndexOf('set')); // nothing trains on weights that failed to set
  const twice = await setup({ setErrors: [oom(), oom()] });
  await twice.agent.handle(probe(twice.ids, 1));
  assert.deepEqual(twice.sent.map((m) => [m.type, m.code, m.round]), [['error', 'limit_exceeded', 1]]);
  assert.ok(!twice.log.some((l) => l.startsWith('run-start')));
});

test('a GPU validation error setting the weights is a gpu_error: no probe_result, the runtime is rebuilt', async () => {
  const { agent, ids, sent, log, loads } = await setup({ setErrors: [new Error('GPU validation error: injected')] });
  await agent.handle(probe(ids, 1));
  assert.deepEqual(sent.map((m) => [m.type, m.code, m.round]), [['error', 'gpu_error', 1]]);
  assert.ok(!log.some((l) => l.startsWith('run-start')));
  await agent.handle(probe(ids, 2));
  assert.equal(sent.at(-1).type, 'probe_result');
  assert.equal(loads(), 2);
});

test('cacheBudget: heap limit / 4, else device memory / 8, else 256 MB', () => {
  assert.equal(cacheBudget({ heapLimit: 4 * 2 ** 30, deviceMemory: 8 }), 2 ** 30);
  assert.equal(cacheBudget({ deviceMemory: 8 }), 2 ** 30);
  assert.equal(cacheBudget({}), 268435456);
  assert.equal(cacheBudget(), 268435456);
});

// ---- prefetch (protocol 3, async mode) ----
const tick = () => new Promise((r) => setTimeout(r, 20));

test('a prefetched batch and first part are used without another fetch', async () => {
  const { agent, ids, sent, fetched } = await setup();
  agent.prefetch({ type: 'prefetch', round: 1, batch_id: ids.probe, chunk_ids: ids.parts });
  await tick();
  assert.deepEqual(fetched, [ids.probe, ids.parts[0]]); // only the batch and the first part, before any probe
  await agent.handle(probe(ids, 1));
  await agent.handle(job(ids, 1, ids.parts));
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'result']);
  for (const id of [ids.probe, ...ids.parts]) assert.equal(fetched.filter((f) => f === id).length, 1, id);
});

test('a second prefetch replaces the first, but not the running job\'s data', async () => {
  const a = await setup();
  a.agent.prefetch({ type: 'prefetch', round: 1, batch_id: a.ids.probe, chunk_ids: a.ids.parts });
  a.agent.prefetch({ type: 'prefetch', round: 2, batch_id: a.ids.chunk, chunk_ids: [a.ids.parts[1]] });
  await tick();
  await a.agent.handle(probe(a.ids, 1)); // round 1's data was replaced: fetched again
  assert.equal(a.fetched.filter((f) => f === a.ids.probe).length, 2);

  const b = await setup();
  b.agent.prefetch({ type: 'prefetch', round: 1, batch_id: b.ids.probe, chunk_ids: b.ids.parts });
  await b.agent.handle(probe(b.ids, 1)); // job 1 is now the running job
  b.agent.prefetch({ type: 'prefetch', round: 2, batch_id: b.ids.chunk, chunk_ids: [b.ids.parts[1]] });
  await b.agent.handle(job(b.ids, 1, [b.ids.parts[0]]));
  assert.equal(b.fetched.filter((f) => f === b.ids.parts[0]).length, 1);
});

test('a failed prefetch falls back to a fresh fetch', async () => {
  const rejections = [];
  const onReject = (e) => rejections.push(e);
  process.on('unhandledRejection', onReject);
  const { agent, ids, sent } = await setup({ corrupt: 4 }); // the batch and the first part each fail twice
  agent.prefetch({ type: 'prefetch', round: 1, batch_id: ids.probe, chunk_ids: ids.parts });
  await tick();
  await agent.handle(probe(ids, 1));
  await agent.handle(job(ids, 1, ids.parts));
  await tick();
  process.off('unhandledRejection', onReject);
  assert.deepEqual(sent.map((m) => m.type), ['probe_result', 'result']);
  assert.deepEqual(rejections, []);
});

test('welcome drops held prefetches', async () => {
  const { agent, ids, fetched } = await setup();
  agent.prefetch({ type: 'prefetch', round: 1, batch_id: ids.probe, chunk_ids: ids.parts });
  await tick();
  await agent.handle({ type: 'welcome', accepted: true });
  await agent.handle(probe(ids, 1));
  assert.equal(fetched.filter((f) => f === ids.probe).length, 2);
});

// ---- streaming mode (protocol 6) ----
const sjob = (ids, round, chunkIds = [ids.chunk], extra = {}) => ({ ...job(ids, round, chunkIds), stream: true,
  group: ['0.weight'], ...extra });
const merge = (ids, round, alpha, id = ids.merge) => ({ type: 'merge', round, weights_id: id, alpha });

test('a streaming job trains from the current weights and uploads only its group', async () => {
  const { agent, ids, sent, named } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 3)); // not the probe's round: it needs no probe of its own
  await agent.handle(sjob(ids, 4));
  assert.deepEqual(sent.map((m) => [m.type, m.round]), [['probe_result', 1], ['result', 3], ['result', 4]]);
  assert.deepEqual(named.weights, [['0.weight'], ['0.weight']]);
  assert.deepEqual(sent.slice(1).map((m) => m.samples), [8 + CHUNK_ROWS, CHUNK_ROWS]); // the probe's rows count once
});

test('a merge is applied before the next part, mid-job, and acknowledged', async () => {
  let agent, ids;
  // runs: 1 probe, 2 the first job, 3-4 the two-part job; a merge lands while part 1 trains
  const box = await setup({ onRun: (n) => n === 3 && agent.arrived(merge(ids, 3, 0.6)) });
  ({ agent, ids } = box);
  const { sent, log } = box;
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 2));
  assert.equal(agent.arrived(merge(ids, 2, 0.4)), true); // not queued behind the jobs
  await agent.handle(sjob(ids, 3, ids.parts));
  const starts = log.flatMap((x, i) => (x.startsWith('run-start') ? [i] : []));
  const at = (x) => log.indexOf(x);
  assert.ok(at('merge 0.4') < starts[2] && at('merge 0.6') > starts[2] && at('merge 0.6') < starts[3], log.join(' | '));
  const merged = sent.filter((m) => m.type === 'merged');
  assert.deepEqual(merged, [{ type: 'merged', round: 2, step: 0 }, { type: 'merged', round: 3, step: 2 }]);
  assert.ok(sent.indexOf(merged[1]) < sent.findIndex((m) => m.type === 'result' && m.round === 3));
});

test('merges wait for the first job after a probe', async () => {
  let agent, ids;
  const box = await setup({ onRun: (n) => n === 2 && agent.arrived(merge(ids, 1, 0.4)) }); // during job 2's part 1
  ({ agent, ids } = box);
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 2, ids.parts));
  assert.equal(box.log.indexOf('merge 0.4'), -1);
  await agent.handle(sjob(ids, 3));
  assert.deepEqual(box.sent.filter((m) => m.type === 'merged'), [{ type: 'merged', round: 1, step: 0 }]);
});

test('a merge that arrives after a probe message is kept, one before it is dropped', async () => {  // Review Focus 1
  const { agent, ids, log } = await setup();
  assert.equal(agent.arrived(merge(ids, 1, 0.1)), true);
  assert.equal(agent.arrived(probe(ids, 2)), false); // queued as before
  agent.arrived(merge(ids, 2, 0.2));
  await agent.handle(probe(ids, 2));
  await agent.handle(sjob(ids, 3));
  await agent.handle(sjob(ids, 4));
  assert.equal(log.indexOf('merge 0.1'), -1);
  assert.ok(log.indexOf('merge 0.2') >= 0, log.join(' | '));
});

test('a streaming job with nothing to stream from is answered no_weights', async () => {
  const fresh = await setup();
  await fresh.agent.handle(sjob(fresh.ids, 1));
  assert.deepEqual(fresh.sent.map((m) => [m.type, m.code, m.round]), [['error', 'no_weights', 1]]);
  const broken = await setup({ runError: 'GPU device lost (destroyed)' });
  await broken.agent.handle(probe(broken.ids, 1)); // gpu_error
  await broken.agent.handle(sjob(broken.ids, 2));
  assert.deepEqual(broken.sent.map((m) => m.code), ['gpu_error', 'no_weights']);
});

test('a failed merge download stops streaming until the next probe', async () => {  // Review Focus 3
  const { agent, ids, sent, uploads } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 2));
  agent.arrived(merge(ids, 2, 0.4, ids.badMerge));
  await agent.handle(sjob(ids, 3));
  await agent.handle(sjob(ids, 4));
  assert.deepEqual(sent.slice(1).map((m) => [m.type, m.round, m.code]),
    [['result', 2, undefined], ['error', 3, 'hash_mismatch'], ['error', 4, 'no_weights']]);
  assert.equal(uploads.length, 1);
  await agent.handle(probe(ids, 5));
  await agent.handle(sjob(ids, 6));
  assert.deepEqual(sent.at(-1).type, 'result');
});

test('a refused streaming upload is not an error, and streaming goes on', async () => {  // Review Focus 2
  const { agent, ids, sent } = await setup({ uploadFails: 1 });
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 2)); // cut off by the host: 409
  await agent.handle(sjob(ids, 3));
  assert.deepEqual(sent.map((m) => [m.type, m.round]), [['probe_result', 1], ['result', 3]]);
});

test('float16 streaming jobs upload the change of the group', async () => {
  const { agent, ids, reads, named } = await setup();
  await agent.handle(probe(ids, 1));
  await agent.handle(sjob(ids, 2, [ids.chunk], { result_kind: 'change' }));
  assert.deepEqual(named.changes, [['0.weight']]);
  assert.equal(reads.weights, 0);
});
