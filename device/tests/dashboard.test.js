// Dashboard state reducer (dashboard/state.js): events in, view state out. No browser needed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { hostLabel } from '../../dashboard/live.js';
import { applyEvent, applyRunState, deviceLabel, FEED_MAX, initialState } from '../../dashboard/state.js';

const RUN = { name: 'r', state: 'waiting', round: 0, join_url: null, batch_size: 8, min_devices: 2, max_rounds: 10,
  target_seconds: 2, view: 'boundary' };

let t = 1000;
const ev = (event, fields = {}) => ({ event, t: (t += 1), ...fields });

function oneRound(r, ids = ['a', 'b']) {
  return [
    ev('round_start', { round: r, epoch: 0, devices: ids }),
    ...ids.map((d) => ev('probe', { device: d, n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 })),
    ...ids.map((d, k) => ev('job', { device: d, n_samples: 8 * (10 + k), steps: 10 + k })),
    ...ids.map((d) => ev('uploaded', { device: d, round: r, bytes: 512 })),
    ...ids.map((d) => ev('result', { device: d, samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 })),
    ev('eval', { round: r, accuracy: 0.5 + r / 100, loss: 1 / r }),
  ];
}

const history = () => [
  ev('run_start', { round: 0, devices: [] }),
  ev('joined', { device: 'a', round: 0, name: 'Mac', gpu: { vendor: 'apple', description: 'Apple M4' } }),
  ev('joined', { device: 'b', round: 0, name: 'PC', gpu: { vendor: 'nvidia', description: '' } }),
  ...oneRound(1),
  ev('verify', { round: 1, device: 'a', level: 'quick', steps: 2, error: 3e-5, ok: true }),
  ev('verify', { round: 1, device: 'b', level: 'join', steps: 12, error: 2e-4, ok: false }),
  ...oneRound(2),
];

test('replaying history equals applying events live', () => { // Review Focus 1
  const events = history();
  const connected = [{ device_id: 'a', name: 'Mac', gpu: { vendor: 'apple', description: 'Apple M4' } },
    { device_id: 'b', name: 'PC', gpu: { vendor: 'nvidia', description: '' } }];
  const replayed = initialState({ run: RUN, devices: connected, history: events });
  const live = initialState({ run: RUN, devices: [], history: [] });
  for (const e of events) applyEvent(live, e);
  assert.deepEqual(replayed, live);
});

test('device status follows the round', () => {
  const s = initialState({ run: RUN, devices: [], history: history().slice(0, 3) });
  const statuses = [];
  for (const e of oneRound(1)) {
    applyEvent(s, e);
    statuses.push(`${e.event}:${s.devices.get('a').status}`);
  }
  assert.deepEqual(statuses.filter((x, i, a) => a.indexOf(x) === i),
    ['round_start:probing', 'probe:probing', 'job:training', 'uploaded:uploading', 'result:idle', 'eval:idle']);
  const a = s.devices.get('a');
  assert.equal(a.steps, 10);
  assert.equal(a.rows, 80);
  assert.ok(Math.abs(a.roundS - 2.0) < 1e-9);
  assert.ok(Math.abs(a.gpuS - 1.55) < 1e-9);
  assert.ok(Math.abs(a.netS - 0.45) < 1e-9);
  applyEvent(s, ev('round_start', { round: 2, epoch: 0, devices: ['a', 'b'] }));
  applyEvent(s, ev('dropped', { device: 'b', reason: 'deadline', phase: 'probe' }));
  assert.equal(s.devices.get('b').status, 'dropped');
});

test('rejoin with a new id adds a row; same id reuses it', () => { // Review Focus 4
  const s = initialState({ run: RUN, devices: [], history: history() });
  applyEvent(s, ev('left', { device: 'b', round: 2 }));
  assert.equal(s.devices.get('b').connected, false);
  applyEvent(s, ev('joined', { device: 'c', round: 2, name: 'PC', gpu: {} }));
  assert.deepEqual([...s.devices.keys()], ['a', 'b', 'c']);
  applyEvent(s, ev('joined', { device: 'b', round: 2, name: 'PC again', gpu: {} }));
  assert.equal(s.devices.size, 3);
  assert.equal(s.devices.get('b').connected, true);
  assert.equal(s.devices.get('b').name, 'PC again');
});

test('feed keeps the newest 200 relevant events', () => { // Review Focus 2
  const s = initialState({ run: RUN, devices: [], history: history() });
  for (let r = 1; r <= 500; r++) applyEvent(s, ev('checkpoint', { round: r }));
  applyEvent(s, ev('probe', { device: 'a', n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  assert.equal(FEED_MAX, 200);
  assert.equal(s.feed.length, 200);
  assert.equal(s.feed[0].kind, 'checkpoint');
  assert.match(s.feed[0].text, /500/);
  assert.ok(!s.feed.some((f) => f.kind === 'probe'));
});

test('rounds collect accuracy, loss and per-device time and steps for the charts', () => {
  const h = history();
  const s = initialState({ run: RUN, devices: [], history: h });
  assert.deepEqual(s.rounds.map((r) => r.round), [1, 2]);
  assert.equal(s.rounds[1].accuracy, 0.52);
  assert.equal(s.rounds[1].loss, 0.5);
  assert.equal(s.rounds[1].perDevice.b.steps, 11);
  assert.ok(Math.abs(s.rounds[1].perDevice.b.seconds - 2.0) < 1e-9);
  assert.equal(s.run.round, 2);
  assert.equal(s.run.epoch, 0);
  assert.equal(s.run.startedT, h[0].t);
  applyRunState(s, { type: 'run_state', state: 'done', round: 2 });
  assert.equal(s.run.state, 'done');
});

test('a resumed run replays without duplicate rounds or ghost devices', () => { // review Important 2
  const events = [...history(), ev('round_start', { round: 3, epoch: 0, devices: ['a', 'b'] }),
    ev('run_resumed', { round: 2, devices: [] }), ev('run_start', { round: 2, devices: [] }),
    ev('joined', { device: 'c', round: 2, name: 'Mac', gpu: {} }), ev('joined', { device: 'd', round: 2, name: 'PC', gpu: {} }),
    ...oneRound(3, ['c', 'd'])];
  const s = initialState({ run: RUN, history: events,
    devices: [{ device_id: 'c', name: 'Mac', gpu: {} }, { device_id: 'd', name: 'PC', gpu: {} }] });
  assert.deepEqual(s.rounds.map((r) => r.round), [1, 2, 3]);
  assert.deepEqual([...s.devices.keys()], ['a', 'b', 'c', 'd']); // same order (and colours) as a dashboard open throughout
  assert.deepEqual([...s.devices.values()].map((d) => d.connected), [false, false, true, true]);
});

test('only the event feed is a live region (the device table re-renders constantly)', () => { // review: accessibility
  const html = readFileSync(new URL('../../dashboard/index.html', import.meta.url), 'utf8');
  assert.doesNotMatch(html, /<section id="devices"[^>]*aria-live/);
  assert.match(html, /<section id="feed"[^>]*aria-live="polite"/);
});

test('verify events set the latest check and count failures', () => {
  const s = initialState({ run: RUN, devices: [], history: history().slice(0, 3) });
  for (const e of oneRound(1)) applyEvent(s, e);
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'quick', steps: 2, error: 3e-5, ok: true }));
  const a = s.devices.get('a');
  assert.deepEqual(a.verify, { error: 3e-5, ok: true, level: 'quick', round: 1 });
  assert.equal(a.failures, 0);
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'join', steps: 11, error: 5e-3, ok: false }));
  applyEvent(s, ev('verify', { round: 2, device: 'a', level: 'quick', steps: 2, error: 1e-5, ok: true }));
  assert.equal(a.verify.ok, true);
  assert.equal(a.failures, 1); // a failure stays visible after later passing checks
  assert.equal(s.devices.get('b').verify, null);
});

test('feed shows join checks and failures, not passing quick checks', () => {
  const s = initialState({ run: RUN, devices: [], history: history().slice(0, 3) });
  const n = s.feed.length;
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'quick', steps: 2, error: 3e-5, ok: true }));
  assert.equal(s.feed.length, n);
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'join', steps: 11, error: 3e-5, ok: true }));
  assert.equal(s.feed[0].kind, 'verify');
  assert.equal(s.feed[0].ok, true);
  assert.match(s.feed[0].text, /Mac join check round 1 passed/);
  applyEvent(s, ev('verify', { round: 2, device: 'b', level: 'quick', steps: 2, error: null, ok: false }));
  assert.equal(s.feed[0].ok, false);
  assert.match(s.feed[0].text, /failed/);
  assert.match(s.feed[0].text, /not a number/);
});

test('checkpoint events update run.checkpoint', () => {
  const s = initialState({ run: { ...RUN, checkpoint: null }, devices: [], history: [] });
  assert.equal(s.run.checkpoint, null);
  applyEvent(s, ev('checkpoint', { round: 2 }));
  assert.equal(s.run.checkpoint, 2);
});

// ---- build step 5d: live map state ----
const fresh = () => initialState({ run: { ...RUN, state: 'running' }, devices: [], history: [] });
const back = (s) => s.host.of - s.host.waiting.size;

test('host phase follows the round', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  assert.deepEqual([s.host.phase, s.host.of, back(s)], ['probing', 2, 0]);
  applyEvent(s, ev('probe', { device: 'a', n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  assert.equal(back(s), 1);
  applyEvent(s, ev('probe', { device: 'b', n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  applyEvent(s, ev('job', { device: 'a', n_samples: 80, steps: 10 }));
  applyEvent(s, ev('job', { device: 'b', n_samples: 80, steps: 10 }));
  assert.deepEqual([s.host.phase, s.host.of, back(s)], ['training', 2, 0]);
  applyEvent(s, ev('result', { device: 'a', samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 }));
  assert.equal(back(s), 1);
  applyEvent(s, ev('result', { device: 'b', samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 }));
  assert.equal(s.host.phase, 'averaging');
  applyEvent(s, ev('eval', { round: 1, accuracy: 0.5, loss: 1 }));
  assert.equal(s.host.phase, 'idle');
});

test('an eval that arrives during the next round goes to its own round', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  applyEvent(s, ev('round_start', { round: 2, epoch: 0, devices: ['a', 'b'] }));
  applyEvent(s, ev('eval', { round: 1, accuracy: 0.5, loss: 1 }));
  assert.deepEqual(s.rounds.map((r) => [r.round, r.accuracy, r.loss]), [[1, 0.5, 1], [2, null, null]]);
  assert.equal(s.host.phase, 'probing'); // round 2 goes on
  assert.equal(s.run.accuracy, 0.5);
});

test('a drop counts as back and can end the phase', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  for (const d of ['a', 'b']) applyEvent(s, ev('probe', { device: d, n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  for (const d of ['a', 'b']) applyEvent(s, ev('job', { device: d, n_samples: 80, steps: 10 }));
  applyEvent(s, ev('result', { device: 'a', samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 }));
  applyEvent(s, ev('dropped', { device: 'b', reason: 'deadline', phase: 'train' }));
  assert.equal(s.host.phase, 'averaging');
  assert.equal(s.devices.get('b').status, 'dropped');
});

test('a device joining mid-round is not counted', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  applyEvent(s, ev('joined', { device: 'c', round: 1, name: 'late' }));
  assert.equal(s.host.of, 2);
  assert.equal(s.host.waiting.has('c'), false);
  assert.equal(s.devices.get('c').status, 'idle');
});

test('bytes totals', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a'] }));
  applyEvent(s, ev('sent', { round: 1, device: 'a', what: 'probe', bytes: 100, parts: { weights: 40, batch: 60 } }));
  applyEvent(s, ev('sent', { round: 1, device: 'a', what: 'job', bytes: 50, parts: { chunk: 50 } }));
  applyEvent(s, ev('uploaded', { device: 'a', round: 1, bytes: 30 }));
  assert.deepEqual(s.bytes, { roundDown: 150, roundUp: 30, runDown: 150, runUp: 30 });
  applyEvent(s, ev('round_start', { round: 2, epoch: 0, devices: ['a'] }));
  assert.deepEqual(s.bytes, { roundDown: 0, roundUp: 0, runDown: 150, runUp: 30 });
  assert.equal(s.feed.length, 0); // sent is not a feed line
});

test('bytes totals count what went over the network (wire_bytes) when the host logs it', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a'] }));
  applyEvent(s, ev('sent', { round: 1, device: 'a', what: 'job', bytes: 1000, wire_bytes: 100, parts: { chunk: 1000 } }));
  applyEvent(s, ev('sent', { round: 1, device: 'a', what: 'probe', bytes: 40, parts: { weights: 40 } })); // older log
  assert.equal(s.bytes.roundDown, 140);
  assert.equal(s.bytes.runDown, 140);
});

test('upload totals count the gzip upload as sent (wire_bytes), not its inflated size', () => { // lossless float16, final review
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  applyEvent(s, ev('uploaded', { device: 'a', round: 1, bytes: 1000, wire_bytes: 850 }));
  applyEvent(s, ev('uploaded', { device: 'b', round: 1, bytes: 30 })); // older log
  assert.equal(s.bytes.roundUp, 880);
  assert.equal(s.bytes.runUp, 880);
});

test('device phase timing', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a'] }));
  const job = ev('job', { device: 'a', n_samples: 80, steps: 10 });
  applyEvent(s, job);
  const d = s.devices.get('a');
  assert.equal(d.phaseT, job.t);
  assert.equal(d.secPerStep, null);
  applyEvent(s, ev('uploaded', { device: 'a', round: 1, bytes: 30 }));
  assert.equal(d.uploadedRound, 1);
  applyEvent(s, ev('result', { device: 'a', samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 2, gpu_ms: 1500 }));
  assert.equal(d.secPerStep, 0.2);
});

test('an upload counts as back from training (results arrive as one burst after everyone is done)', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b'] }));
  for (const d of ['a', 'b']) applyEvent(s, ev('probe', { device: d, n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  for (const d of ['a', 'b']) applyEvent(s, ev('job', { device: d, n_samples: 80, steps: 10 }));
  applyEvent(s, ev('uploaded', { device: 'a', round: 1, bytes: 30 }));
  assert.deepEqual([s.host.phase, back(s)], ['training', 1]);
  applyEvent(s, ev('uploaded', { device: 'b', round: 1, bytes: 30 }));
  assert.equal(s.host.phase, 'averaging');
  for (const d of ['a', 'b']) applyEvent(s, ev('result', { device: d, samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 }));
  assert.deepEqual([s.host.phase, s.host.of, back(s)], ['averaging', 2, 2]);
});

test('training counts every device whose probe came back from the first job on (Mac LAN test)', () => {
  const s = fresh();
  applyEvent(s, ev('round_start', { round: 1, epoch: 0, devices: ['a', 'b', 'c'] }));
  for (const d of ['a', 'b', 'c']) applyEvent(s, ev('probe', { device: d, n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }));
  applyEvent(s, ev('dropped', { device: 'c', reason: 'deadline', phase: 'probe' }));
  applyEvent(s, ev('job', { device: 'a', n_samples: 80, steps: 10 }));
  assert.deepEqual([s.host.phase, s.host.of, back(s)], ['training', 2, 0]); // not "0 of 1" between the job messages
  applyEvent(s, ev('job', { device: 'b', n_samples: 80, steps: 10 }));
  assert.deepEqual([s.host.of, back(s)], [2, 0]);
});

function asyncRun() { // two devices, buffer 2: jobs 1-4, updates after jobs 2 and 4
  const job = (j, d, v) => [
    ev('job_start', { job: j, device: d, round: v }),
    ev('probe', { job: j, device: d, n_samples: 8, loss: 1, seconds: 0.1, gpu_ms: 50 }),
    ev('job', { job: j, device: d, n_samples: 80, steps: 10 }),
  ];
  const result = (j, d) => ev('result', { job: j, device: d, samples_trained: 88, n_losses: 10, last_loss: 0.5, seconds: 1.9, gpu_ms: 1500 });
  return [
    ev('run_start', { round: 0, devices: ['a', 'b'], mode: 'async', buffer: 2 }),
    ...job(1, 'a', 0), ...job(2, 'b', 0),
    result(1, 'a'), ...job(3, 'a', 0), result(2, 'b'),
    ev('apply', { round: 1, jobs: [{ job: 1, device: 'a', version: 0, staleness: 0, weight: 1 },
      { job: 2, device: 'b', version: 0, staleness: 0, weight: 1 }] }),
    ev('eval', { round: 1, accuracy: 0.6, loss: 0.9 }),
    ...job(4, 'b', 1), result(3, 'a'),
  ];
}

test('async events build versions, not rounds', () => {
  const s = initialState({ run: RUN, devices: [], history: asyncRun() });
  assert.equal(s.run.mode, 'async');
  assert.deepEqual(s.rounds.map((r) => [r.round, r.loss]), [[1, 0.9]]);
  assert.equal(s.run.round, 1);
  assert.equal(s.devices.get('a').status, 'idle'); // its job 3 came back
  assert.equal(s.devices.get('b').status, 'training'); // job 4 is out
  const steps = [];
  const live = initialState({ run: RUN, devices: [], history: [] });
  for (const e of asyncRun().slice(0, 4)) { applyEvent(live, e); steps.push(live.devices.get('a')?.status); }
  assert.deepEqual(steps, [undefined, 'probing', 'probing', 'training']);
});

// two devices, 2 groups: jobs of different rounds overlap; only a device's first job has a probe; b skips round 3,
// so round 4 starts first; round 2 closes during round 1's evaluation and gets none; round 5's job outlives the run
function streamingRun() {
  const job = (r, d, steps) => ev('job', { round: r, device: d, n_samples: 8 * steps, steps });
  const result = (r, d, seconds, gpu_ms) => [ev('uploaded', { round: r, device: d, bytes: 100, wire_bytes: 80 }),
    ev('result', { round: r, device: d, group: r % 2, samples_trained: 80, n_losses: 10, last_loss: 0.5, seconds, gpu_ms })];
  const start = (r) => ev('round_start', { round: r, epoch: 0, lr: 0.1 });
  const probe = (d) => [ev('sent', { round: 1, device: d, what: 'probe', bytes: 1000, wire_bytes: 500 }),
    ev('probe', { round: 1, device: d, n_samples: 8, loss: 1, seconds: 0.5, gpu_ms: 100 })];
  return [
    ev('run_start', { round: 0, devices: [], mode: 'streaming', fragments: 2, merge_alpha: 0 }),
    ev('joined', { device: 'a', round: 0, name: 'Mac', gpu: null }), ev('joined', { device: 'b', round: 0, name: 'PC', gpu: null }),
    ...probe('a'), start(1), job(1, 'a', 10), ...probe('b'), job(1, 'b', 20),
    ...result(1, 'a', 1.5, 1400), start(2), job(2, 'a', 30), ...result(1, 'b', 1.8, 1700), job(2, 'b', 40),
    ev('sent', { round: 1, device: 'a', what: 'merge', bytes: 100, wire_bytes: 90 }),
    ...result(2, 'a', 1.9, 1800), ...result(2, 'b', 2.9, 2000), start(4), job(4, 'b', 50),
    ev('eval', { round: 1, accuracy: 0.3, loss: 2 }), start(3), job(3, 'a', 35),
    ...result(3, 'a', 1.7, 1600), ev('dropped', { round: 4, device: 'b', reason: 'deadline', phase: 'train' }), start(5), job(5, 'a', 36),
    ev('eval', { round: 4, accuracy: 0.6, loss: 1 }), ev('run_end', { round: 4, stopped_by: 'max_rounds', loss: 1, accuracy: 0.6 }),
  ];
}

test('streaming: every event goes to its own round, in order', () => {
  const events = streamingRun();
  const s = initialState({ run: RUN, devices: [], history: events });
  assert.deepEqual([s.run.mode, s.run.fragments, s.run.epoch], ['streaming', 2, 0]);
  assert.deepEqual(s.rounds.map((r) => [r.round, r.loss]), [[1, 2], [2, null], [3, null], [4, 1], [5, null]]);
  const per = (d) => s.rounds.map((r) => r.perDevice[d] && [r.perDevice[d].steps, r.perDevice[d].seconds]);
  assert.deepEqual(per('a'), [[10, 2], [30, 1.9], [35, 1.7], undefined, [36, null]]); // the first counts its probe
  assert.deepEqual(per('b'), [[20, 2.3], [40, 2.9], undefined, [50, null], undefined]);
  assert.deepEqual([s.run.round, s.run.accuracy, s.run.loss], [4, 0.6, 1]); // round 5 never closed
  assert.match(s.feed.find((f) => f.kind === 'dropped').text, /^PC dropped from round 4 /);
  const a = s.devices.get('a'); // a job without a probe still splits into GPU and other time
  assert.deepEqual([a.roundS, a.gpuS, a.netS.toFixed(1)], [1.7, 1.6, '0.1']);
});

test('streaming: device status and the host box follow the jobs', () => {
  const s = initialState({ run: { ...RUN, state: 'running' }, devices: [], history: [] });
  const seen = [], hosts = [];
  for (const e of streamingRun()) {
    applyEvent(s, e);
    seen.push(s.devices.get('a')?.status);
    if (e.event === 'job' || e.event === 'eval') hosts.push([hostLabel(s), s.run.round]);
  }
  assert.deepEqual(seen.filter((x, i) => i && x !== seen[i - 1]),
    ['idle', 'probing', 'training', 'uploading', 'idle', 'training', 'uploading', 'idle', 'training', 'uploading', 'idle', 'training', 'idle']);
  assert.deepEqual(hosts[0], ['streaming · 1 of 2 training', 1]);
  assert.deepEqual(hosts[1], ['streaming · 2 of 2 training', 1]);
  assert.deepEqual(hosts[4], ['streaming · 1 of 2 training', 4]); // round 4's job
  assert.deepEqual(hosts[6], ['streaming · 2 of 2 training', 4]); // round 3 starts after 4: the newest stays
  assert.deepEqual([s.bytes.runDown, s.bytes.runUp], [1090, 400]);
  assert.equal(s.devices.get('b').status, 'dropped');
});

test('devices needed set from the dashboard updates the run and shows in the feed', () => {
  const s = initialState({ run: RUN, devices: [], history: [] });
  applyEvent(s, ev('paused', { round: 0, devices: ['a'], need: 2 }));
  applyEvent(s, ev('min_devices', { round: 0, value: 1, was: 2 }));
  assert.equal(s.run.min_devices, 1);
  assert.deepEqual(s.feed.map((f) => f.text), ['devices needed: 1 (was 2)', 'waiting for devices (1 active, need 2)']);
});

test('the dashboard has a devices-needed control that sends min_devices', () => {
  const html = readFileSync(new URL('../../dashboard/index.html', import.meta.url), 'utf8');
  const app = readFileSync(new URL('../../dashboard/app.js', import.meta.url), 'utf8');
  assert.match(html, /<label[^>]*>[^<]*Devices needed[^<]*<input id="min-devices" type="number" min="1"/);
  assert.match(html, /<button id="set-min-devices" type="button">Set<\/button>/);
  assert.match(app, /type: 'min_devices', value/);
});

test('eval events carry validation metrics and best events mark the best round', () => {
  const round1 = oneRound(1);
  round1[round1.length - 1] = ev('eval', { round: 1, accuracy: 0.5, loss: 1, val_loss: 1.2, val_accuracy: 0.4 });
  const h = [ev('run_start', { round: 0, devices: [] }), ev('best', { round: 0, loss: 2, accuracy: 0.1, val_loss: 2.1 }),
    ...round1, ev('best', { round: 1, loss: 1, accuracy: 0.5, val_loss: 1.2 })];
  const s = initialState({ run: RUN, devices: [], history: h });
  assert.equal(s.rounds.at(-1).valLoss, 1.2);
  assert.equal(s.rounds.at(-1).valAccuracy, 0.4);
  assert.deepEqual(s.run.best, { round: 1, loss: 1, valLoss: 1.2 });
});

test('events from a host without validation leave the new fields empty', () => { // Review Focus 4
  const s = initialState({ run: RUN, devices: [], history: history() });
  assert.equal(s.rounds.at(-1).valLoss, null);
  assert.equal(s.run.best, null);
});

test('the iPhone app and its bfloat16 matmuls show in the device label; a browser device is unchanged', () => {
  const s = initialState(RUN);
  applyEvent(s, ev('joined', { device: 'p', round: 0, name: 'iPhone', gpu: { vendor: 'apple', description: 'Apple A20 Pro GPU' },
    platform: 'iOS', matmul_inputs: 'bfloat16' }));
  applyEvent(s, ev('joined', { device: 'c', round: 0, name: 'PC', gpu: { vendor: 'nvidia', description: 'RTX 5080' },
    platform: 'Win32', matmul_inputs: 'float32' }));
  assert.equal(deviceLabel(s.devices.get('p')), 'Apple A20 Pro GPU · iPhone app · bf16');
  assert.equal(deviceLabel(s.devices.get('c')), 'RTX 5080');
});
