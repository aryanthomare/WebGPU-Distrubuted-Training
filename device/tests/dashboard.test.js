// Dashboard state reducer (dashboard/state.js): events in, view state out. No browser needed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { applyEvent, applyRunState, FEED_MAX, initialState } from '../../dashboard/state.js';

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

test('feed shows full checks and failures, not passing quick checks', () => {
  const s = initialState({ run: RUN, devices: [], history: history().slice(0, 3) });
  const n = s.feed.length;
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'quick', steps: 2, error: 3e-5, ok: true }));
  assert.equal(s.feed.length, n);
  applyEvent(s, ev('verify', { round: 1, device: 'a', level: 'join', steps: 11, error: 3e-5, ok: true }));
  assert.equal(s.feed[0].kind, 'verify');
  assert.equal(s.feed[0].ok, true);
  assert.match(s.feed[0].text, /Mac full check .*passed/);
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
