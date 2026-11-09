// Keeping the screen on (device/agent/awake.js) against a fake Wake Lock API and a fake document.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { keepAwake } from '../agent/awake.js';

const tick = () => new Promise((r) => setTimeout(r, 0));

function fakes({ refuse = null } = {}) {
  const listeners = {};
  const doc = { visibilityState: 'visible', addEventListener: (k, f) => { listeners[k] = f; } };
  const locks = [];
  const wakeLock = {
    requests: 0,
    refuse,
    async request(type) {
      assert.equal(type, 'screen');
      wakeLock.requests += 1;
      if (wakeLock.refuse) throw Object.assign(new Error('refused'), { name: wakeLock.refuse });
      const lock = { released: false, onrelease: null,
        release() { lock.released = true; lock.onrelease?.(); } };
      locks.push(lock);
      return lock;
    },
  };
  const states = [];
  const setVisible = async (v) => { doc.visibilityState = v ? 'visible' : 'hidden'; listeners.visibilitychange?.(); await tick(); };
  return { doc, wakeLock, locks, states, onChange: (s) => states.push(s), setVisible };
}

test('asks for the lock when the page opens', async () => {
  const f = fakes();
  keepAwake(f);
  await tick();
  assert.equal(f.wakeLock.requests, 1);
  assert.equal(f.states.at(-1), 'on');
});

test('the browser releases the lock when the page is hidden; it is asked for again on return', async () => {
  const f = fakes();
  keepAwake(f);
  await tick();
  await f.setVisible(false);
  f.locks[0].release();                      // what the browser does to a hidden page
  assert.equal(f.states.at(-1), 'released');
  await f.setVisible(true);
  assert.equal(f.wakeLock.requests, 2);
  assert.equal(f.states.at(-1), 'on');
});

test('no Wake Lock API: reported as unsupported', async () => {
  const f = fakes();
  keepAwake({ ...f, wakeLock: undefined });
  await tick();
  assert.equal(f.states.at(-1), 'unsupported');
});

test('refused until the user taps: needs-tap, then the tap gets the lock', async () => {
  const f = fakes({ refuse: 'NotAllowedError' });
  const awake = keepAwake(f);
  await tick();
  assert.equal(f.states.at(-1), 'needs-tap');
  f.wakeLock.refuse = null;
  await awake.tap();
  assert.equal(f.states.at(-1), 'on');
});

test('any other failure is reported, not thrown', async () => {
  const f = fakes({ refuse: 'NotSupportedError' });
  keepAwake(f);
  await tick();
  assert.equal(f.states.at(-1), 'unsupported');
});

test('a hidden page does not ask (the browser would refuse)', async () => {
  const f = fakes();
  f.doc.visibilityState = 'hidden';
  keepAwake(f);
  await tick();
  assert.equal(f.wakeLock.requests, 0);
  await f.setVisible(true);
  assert.equal(f.wakeLock.requests, 1);
});
