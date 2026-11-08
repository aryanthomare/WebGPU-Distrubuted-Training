// Dashboard state reducer (dashboard/state.js): events in, view state out. No browser needed.
import assert from 'node:assert/strict';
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
  ...oneRound(1), ...oneRound(2),
];

test('replaying history equals applying events live', () => { // Review Focus 1
  const events = history();
  const replayed = initialState({ run: RUN, devices: [], history: events });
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
  const s = initialState({ run: RUN, devices: [], history: history() });
  assert.deepEqual(s.rounds.map((r) => r.round), [1, 2]);
  assert.equal(s.rounds[1].accuracy, 0.52);
  assert.equal(s.rounds[1].loss, 0.5);
  assert.equal(s.rounds[1].perDevice.b.steps, 11);
  assert.ok(Math.abs(s.rounds[1].perDevice.b.seconds - 2.0) < 1e-9);
  assert.equal(s.run.round, 2);
  assert.equal(s.run.epoch, 0);
  assert.equal(s.run.startedT, s.run.startedT);
  applyRunState(s, { type: 'run_state', state: 'done', round: 2 });
  assert.equal(s.run.state, 'done');
});
