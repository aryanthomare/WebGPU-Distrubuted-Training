// Live map helpers (dashboard/live.js): pure functions, no browser needed.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { fmtBytes, gpuShort, health, hostLabel, layout, packetFor, ring, summary } from '../../dashboard/live.js';
import { applyEvent, initialState } from '../../dashboard/state.js';

const near = (a, b) => Math.abs(a - b) < 1e-9;
const dev = (fields = {}) => ({ id: 'a', name: 'Mac', status: 'idle', connected: true, steps: null, roundS: null,
  verify: null, phaseT: null, secPerStep: null, uploadedRound: null, ...fields });
const st = (run, host = { phase: 'idle', of: 0, waiting: new Set() }, devices = []) =>
  ({ run: { state: 'running', round: 1, ...run }, host, devices: new Map(devices.map((d) => [d.id, d])) });

test('layout puts devices on an ellipse around the host, the first straight above', () => {
  const p = layout(4, 900, 380);
  const want = [[450, 190 - 129.2], [450 + 324, 190], [450, 190 + 129.2], [450 - 324, 190]];
  p.forEach(({ x, y }, i) => assert.ok(near(x, want[i][0]) && near(y, want[i][1]), `${i}: ${x},${y}`));
  const twelve = layout(12, 900, 380);
  assert.equal(new Set(twelve.map(({ x, y }) => `${x.toFixed(6)},${y.toFixed(6)}`)).size, 12);
  for (const { x, y } of twelve) assert.ok(near(((x - 450) / 324) ** 2 + ((y - 190) / 129.2) ** 2, 1));
  assert.deepEqual(layout(0, 900, 380), []);
});

test('health: grey, red, amber, green in that order', () => {
  assert.equal(health(dev({ connected: false, verify: { ok: false } }), 2), 'grey');
  assert.equal(health(dev({ status: 'dropped' }), 2), 'red');
  assert.equal(health(dev({ verify: { ok: false } }), 2), 'red');
  assert.equal(health(dev({ roundS: 3.1 }), 2), 'amber');
  assert.equal(health(dev({ roundS: 2.9 }), 2), 'green');
  assert.equal(health(dev(), 2), 'green');
});

test('ring: phase and training progress on the host clock', () => {
  const t = dev({ status: 'training', phaseT: 100, steps: 10, secPerStep: 0.2 });
  assert.deepEqual(ring(t, 1, 101), { kind: 'training', progress: 0.5 });
  assert.equal(ring(t, 1, 99).progress, 0);
  assert.equal(ring(t, 1, 200).progress, 1);
  assert.deepEqual(ring({ ...t, secPerStep: null }, 1, 101), { kind: 'training', progress: null });
  assert.equal(ring(dev({ status: 'probing' }), 1, 0).kind, 'probing');
  assert.equal(ring(dev({ status: 'uploading', uploadedRound: 1 }), 1, 0).kind, 'uploaded');
  assert.equal(ring(dev({ status: 'idle', uploadedRound: 1 }), 2, 0).kind, 'none');
});

test('fmtBytes', () => {
  assert.equal(fmtBytes(512), '512 B');
  assert.equal(fmtBytes(9620), '9.6 KB');
  assert.equal(fmtBytes(4_200_000), '4.2 MB');
});

test('packetFor', () => {
  assert.equal(packetFor({ event: 'uploaded', device: 'a', bytes: 61000, wire_bytes: 9620 }).label, '↑ weights · 9.6 KB');
  assert.equal(packetFor({ event: 'sent', device: 'a', what: 'job', bytes: 61000, wire_bytes: 9620 }).label, '↓ chunk · 9.6 KB');
  assert.deepEqual(packetFor({ event: 'sent', device: 'a', what: 'job', bytes: 61000 }),
    { device: 'a', dir: 'down', label: '↓ chunk · 61.0 KB', small: false });
  assert.deepEqual(packetFor({ event: 'sent', device: 'a', what: 'probe', bytes: 9620 }),
    { device: 'a', dir: 'down', label: '↓ probe · 9.6 KB', small: false });
  assert.deepEqual(packetFor({ event: 'uploaded', device: 'a', round: 1, bytes: 3100 }),
    { device: 'a', dir: 'up', label: '↑ weights · 3.1 KB', small: false });
  assert.deepEqual(packetFor({ event: 'probe', device: 'a', loss: 1 }),
    { device: 'a', dir: 'up', label: '↑ probe result', small: true });
  assert.equal(packetFor({ event: 'eval', round: 1 }), null);
});

test('hostLabel: the run state wins over a stale phase', () => {
  assert.equal(hostLabel(st({}, { phase: 'probing', of: 2, waiting: new Set(['b']) })), 'probing · 1 of 2 back');
  assert.equal(hostLabel(st({}, { phase: 'training', of: 2, waiting: new Set() })), 'training · 2 of 2 back');
  assert.equal(hostLabel(st({ state: 'paused' }, { phase: 'probing', of: 2, waiting: new Set() })), 'waiting for devices');
  assert.equal(hostLabel(st({ state: 'waiting' })), 'waiting for devices');
  assert.equal(hostLabel(st({ state: 'stopping' }, { phase: 'training', of: 1, waiting: new Set(['a']) })), 'stopping');
  assert.equal(hostLabel(st({ state: 'done' })), 'done');
  assert.equal(hostLabel(st({}, { phase: 'averaging', of: 2, waiting: new Set() })), 'averaging and evaluating');
  assert.equal(hostLabel(st({})), 'between rounds');
});

test('summary names the host phase and every device', () => {
  const s = st({}, { phase: 'probing', of: 2, waiting: new Set(['b']) },
    [dev({ id: 'a', name: 'Mac', status: 'training' }), dev({ id: 'b', name: 'PC', status: 'probing' })]);
  assert.equal(summary(s), 'Host probing · 1 of 2 back. 2 devices: Mac training, PC probing.');
});

test('gpuShort: the GPU without its vendor prefix, for inside the circle', () => {
  assert.equal(gpuShort({ name: 'PC', gpu: { vendor: 'nvidia', description: 'NVIDIA GeForce RTX 5080' } }), 'RTX 5080');
  assert.equal(gpuShort({ name: 'Mac', gpu: { vendor: 'apple', description: 'Apple M4' } }), 'M4');
  assert.equal(gpuShort({ name: 'PC', gpu: { vendor: 'nvidia', description: '' } }), 'nvidia');
  assert.equal(gpuShort({ name: 'headless', gpu: null }), 'headless');
  assert.equal(gpuShort({ name: 'x', gpu: { vendor: 'amd', description: 'AMD Radeon RX 7900 XTX Extreme' } }), 'RX 7900 X…');
});

test('the live map shows the buffer in async mode', () => {
  const s = initialState({ run: { name: 'r', state: 'running', round: 0, batch_size: 8, min_devices: 2 }, devices: [], history: [] });
  applyEvent(s, { event: 'run_start', t: 1, round: 0, devices: ['a', 'b'], mode: 'async', buffer: 2 });
  applyEvent(s, { event: 'job_start', t: 2, job: 1, device: 'a', round: 0 });
  applyEvent(s, { event: 'result', t: 3, job: 1, device: 'a', samples_trained: 8, seconds: 1, gpu_ms: 900 });
  assert.match(hostLabel(s), /buffer 1 of 2/);
  applyEvent(s, { event: 'apply', t: 4, round: 1, jobs: [{ job: 1 }, { job: 2 }] });
  assert.match(hostLabel(s), /buffer 0 of 2/);
});

test('packetFor labels a prefetch', () => {
  const p = packetFor({ event: 'sent', device: 'a', what: 'prefetch', bytes: 2048, wire_bytes: 1024 });
  assert.equal(p.dir, 'down');
  assert.match(p.label, /prefetch/);
});

test('packetFor labels a merge', () => {
  assert.equal(packetFor({ event: 'sent', device: 'a', what: 'merge', bytes: 2048, wire_bytes: 1024 }).label, '↓ merge · 1.0 KB');
});
