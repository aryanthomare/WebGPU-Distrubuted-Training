// Device agent protocol logic against fake I/O and a fake runtime (no browser, no network).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Agent } from '../agent/agent.js';
import { contentId, decodeTensorSet } from '../encoding.js';
import { fixture } from './helpers.js';

const fx = (name) => new Uint8Array(fixture(`fixtures/ir/spiral_mlp/${name}`));
const CHUNK_ROWS = decodeTensorSet(fx('chunk.wgts')).get('x').shape[0];

async function setup({ corrupt = 0, loadError, runError, uploadError } = {}) {
  const objs = new Map();
  const add = async (bytes) => { const id = await contentId(bytes); objs.set(id, bytes); return id; };
  const ids = { graph: await add(fx('graph.json')), weights: await add(fx('weights.wgts')),
    probe: await add(fx('probe.wgts')), chunk: await add(fx('chunk.wgts')) };
  const sent = [], fetched = [], uploads = [];
  const weights = decodeTensorSet(fx('after_chunk.wgts'));
  let loads = 0, corruptLeft = corrupt;
  const runtime = {
    setWeights() {},
    async runChunk(chunk) {
      if (runError) throw new Error(runError);
      const steps = chunk.get('x').shape[0] / 8;
      return { losses: Array.from({ length: steps }, (_, i) => 1 - i / 100), steps, gpuMs: 2 };
    },
    async readWeights() { return weights; },
    destroy() {},
  };
  const agent = new Agent({
    send: (m) => sent.push(m),
    getObject: async (id) => {
      fetched.push(id);
      const bytes = objs.get(id);
      if (corruptLeft-- > 0) { const bad = new Uint8Array(bytes); bad[bad.length - 1] ^= 1; return bad; }
      return bytes;
    },
    upload: async (round, bytes) => {
      if (uploadError) throw new Error(uploadError);
      uploads.push(bytes);
      return `w${round}`;
    },
    loadRuntime: async () => { loads++; if (loadError) throw new Error(loadError); return runtime; },
  });
  return { agent, ids, sent, fetched, uploads, weights, loads: () => loads };
}

const probe = (ids, round) => ({ type: 'probe', round, graph_id: ids.graph, weights_id: ids.weights,
  batch_id: ids.probe, hyper: { lr: 0.1 } });
const job = (ids, round) => ({ type: 'job', round, chunk_id: ids.chunk, steps: CHUNK_ROWS / 8, hyper: { lr: 0.1 } });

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
