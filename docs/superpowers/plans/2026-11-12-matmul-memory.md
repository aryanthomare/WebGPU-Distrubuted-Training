# Matmul Report and Remembered Choice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Devices report their matmul kernel in `probe_result`, and the host logs it. A device also remembers its
`auto` choice per graph and GPU, so a later load skips the ~2 s of timing on a phone.

**Architecture:**
- **Spec and host:** `spec/protocol.md` gains an optional `probe_result.matmul`. The host (`netdevice.py`) checks it
  into `ProbeResult.matmul`, and both engines put it on the `probe` event.
- **Runtime:** `device/runtime.js` takes a `matmulCache` option (`get`/`set`, async), keyed by
  `matmulKey(adapter info, matmul shader texts)` (`autotune.js`).
- **Device agent:** the agent adds `matmul` to `probe_result`; `worker.js` passes an IndexedDB-backed cache
  (`device/agent/store.js`).

**Tech Stack:** JavaScript (ES modules), Python 3.14 (aiohttp host), node:test + headless Chrome, pytest.

**Spec:** the in-chat design approved 2026-11-12, including this `spec/protocol.md` text (Task 1 writes it):

> `matmul` (optional): the matmul kernel this device runs the graph with. `tiled_ms` / `reg8_ms` are the median step
> times it timed, both `null` when the kernel was forced, reg8 failed to compile, or the choice was remembered from an
> earlier load (`remembered: true`). Absent for a graph with no matmuls. The host only records it.

## Global Constraints

- **Branch and commits:**
  - Branch `matmul-memory` from `main` after `matmul-choice` is merged.
  - Commit after each task; every commit message ends with
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Don't push except `git push mac:WebGPU-Distrubuted-Inference matmul-memory` for Task 4. Don't merge.
- **Wire form:** `"matmul": {"kernel": "tiled" | "reg8", "tiled_ms": number | null, "reg8_ms": number | null,
  "remembered": boolean}`. Protocol stays 3: an added field (`spec/protocol.md`, "Versioning").
- **Host validation, at the trust boundary:**
  - `kernel` must be one of `tiled` or `reg8`;
  - each `*_ms` must be a finite number ≥ 0 or `null`;
  - `remembered` must be a boolean.

  Otherwise the host keeps no `matmul` and the probe still counts. The host never acts on it; it only records it.
- **Cache key:** `matmulKey(info, codes)` is the SHA-256 (`crypto.subtle`) hex of
  `JSON.stringify([info.vendor ?? '', info.architecture ?? '', info.description ?? '', codes])`.
  - `info` is `device.adapterInfo ?? {}`.
  - `codes` is every matmul node's generated WGSL for `tiled` and then `reg8`, in node order.
- **What's cached:** the value is `{ kernel }`.
  - **A hit** compiles only that kernel (no timing, no second compile), and
    `matmulChoice = { kernel, ms: null, remembered: true }`.
  - **A miss** times as today, then stores `{ kernel }`.
  - **A cache that throws** on `get` or `set` counts as a miss / is ignored.
  - The bench (`bench.js`, `bench/page.js`, `bench/job-worker.js`) passes no cache.
- **Stores:** IndexedDB database `wgdt`, object store `matmul`. Blocked or unavailable storage gives a store whose
  `get` returns `null` and whose `set` does nothing.

## Review Focus

1. **A malformed `matmul` from a device** (wrong types, unknown kernel, a string for an object) must not drop the
   device or break the run: Task 1 test with a misbehaving client.
2. **A stale cached choice after a kernel change** must never be reused: the key covers the shader text (Task 2 Node
   test changes one code string).
3. **A remembered `reg8` on a device where reg8 now fails to compile** (driver update, same text): the load must
   fail loudly, as a forced `reg8` would today, not silently run something else. Task 2 GPU test forces a hit for a
   kernel name the runtime can't compile (`'nope'`) and expects a thrown error naming it.
4. **IndexedDB blocked** (private mode, Safari ITP): the agent still loads and trains, with no cache. Task 3 test
   with a store whose `indexedDB` is missing.
5. **The dashboard and run-log readers given a `probe` event carrying `matmul`** must not break. Task 1 runs a full
   run with it, and the e2e (Task 3) checks the dashboard still renders.

---

### Task 1: The protocol field and the host records it

**Files:**
- Modify:
  - `spec/protocol.md` (`probe_result`: example and the paragraph from the Spec above);
  - `host/coordinator/sim.py` (`ProbeResult.matmul: dict | None = None`);
  - `host/coordinator/netdevice.py` (new `_matmul(reply) -> dict | None`, used in `probe`);
  - `host/coordinator/engine.py` and `host/coordinator/async_engine.py` (the `probe` event gets `matmul` when
    present).
- Test: `tests/host/netclient.py` (new `matmul: dict | None = None` constructor parameter, sent in `probe_result`
  when not `None`), `tests/host/test_server.py`

**Interfaces:**
- Produces: a `probe` event line `{"event": "probe", ..., "matmul": {...}}` when the device sent a valid one.

- [ ] **Step 1: Write the failing test** in `tests/host/test_server.py`. It uses the file's `run_with` and `CFG`.

```python
def test_probe_result_matmul_is_recorded_and_bad_ones_dropped(tmp_path):    # Review Focus 1
    good = {"kernel": "reg8", "tiled_ms": 44.0, "reg8_ms": 34.0, "remembered": False}
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a", matmul=good),
                                                NetClient("", "dev-b", matmul={"kernel": "fast", "tiled_ms": "x"})]))
    probes = [e for e in events(s) if e["event"] == "probe"]
    assert probes and all(e["matmul"] == good for e in probes if e["device"] == "dev-a")
    assert all("matmul" not in e for e in probes if e["device"] == "dev-b")
    assert not any(e["event"] == "dropped" for e in events(s))
```

  Use the `events` helper the file already has, or the same pattern as `test_engine.py`'s `events(summary)`.

- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_server.py -k matmul`. Expected: FAIL
  (`NetClient` has no `matmul` parameter).

- [ ] **Step 3: Implement.**
  - Add the `NetClient` parameter.
  - In `netdevice.py`, `_matmul` checks the reply per Global Constraints (a `dict` with exactly those keys and
    types), and `ProbeResult(..., matmul=_matmul(reply))` uses it.
  - Both engines add `**({"matmul": p.matmul} if p.matmul else {})` to `self.log.event("probe", ...)`.
  - Write the `spec/protocol.md` text: the example line and the paragraph.

- [ ] **Step 4: Run** `python -m pytest -q -p no:logging`. Expected: all pass (323 + 1).

- [ ] **Step 5: Commit:** `protocol: probe_result carries the device's matmul kernel; the host logs it`.

### Task 2: The runtime remembers its choice

**Files:**
- Modify: `device/autotune.js` (new `matmulKey`), `device/runtime.js` (option `matmulCache`, `#build`, the
  `loadGraph` doc comment)
- Test: `device/tests/matmul.test.js` (Node), `device/tests/cases.js` (new `rememberCase`),
  `device/tests/runtime.test.js`

**Interfaces:**
- Produces:
  - `matmulKey(info: { vendor?, architecture?, description? }, codes: string[]): Promise<string>` (64 hex chars);
  - `loadGraph(device, ir, { matmulCache })`, where
    `matmulCache: { get(key): Promise<{ kernel } | null>, set(key, value): Promise<void> }`;
  - `rt.matmulChoice` is `{ kernel, ms: null, remembered: true }` on a hit, and
    `{ kernel, ms, pairs, remembered: false }` on a timed choice.

- [ ] **Step 1: Write the failing Node test** in `device/tests/matmul.test.js`.

```js
test('matmulKey: the same adapter and shaders give the same key; a changed shader or adapter does not', async () => {
  const info = { vendor: 'apple', architecture: 'common-3', description: '' };
  const k = await matmulKey(info, ['a', 'b']);
  assert.match(k, /^[0-9a-f]{64}$/);
  assert.equal(await matmulKey({ ...info }, ['a', 'b']), k);
  assert.notEqual(await matmulKey(info, ['a', 'c']), k);          // Review Focus 2: kernel code changed
  assert.notEqual(await matmulKey({ ...info, vendor: 'nvidia' }, ['a', 'b']), k);
  assert.notEqual(await matmulKey(info, ['ab']), k);              // codes are not just concatenated
});
```

- [ ] **Step 2: Run** `node --test tests/matmul.test.js` (in `device/`). Expected: FAIL (`matmulKey` is not
  exported).

- [ ] **Step 3: Implement** `matmulKey` in `autotune.js`. Then in `runtime.js`:
  - with `matmul: 'auto'` and a `matmulCache`, compute the key before compiling: `generateNode` each matmul node
    with `matmul: 'tiled'` and `'reg8'` and collect the code;
  - `get` it, inside try/catch;
  - on a hit, compile every matmul with the remembered kernel as if forced, and set `matmulChoice` as in Interfaces;
  - on a miss, run today's auto path, then `set` the chosen `{ kernel }` (ignore errors);
  - timed choices gain `remembered: false`.

- [ ] **Step 4: Run** `node --test tests/matmul.test.js`. Expected: PASS.

- [ ] **Step 5: GPU tests.**
  - `cases.js`: add `rememberCase(fixture, other)`. It loads `fixture` twice and `other` once, all with one
    `Map`-backed cache. It returns:
    - each load's `matmulChoice`;
    - the cache size;
    - the error message when a cache whose every `get` returns `{ kernel: 'nope' }` is used for `fixture`.
  - `runtime.test.js`:
    `test('matmul auto remembers its choice per graph and GPU, and a remembered kernel that fails is an error')`
    with `rememberCase('transformer_zoo', 'gpt_tiny')`. Assert:
    - load 1 has `remembered: false` and `pairs >= 6`;
    - load 2 has `remembered: true`, `ms: null` and the same kernel;
    - `other` has `remembered: false`;
    - the cache size is 2;
    - the error matches `/unknown matmul kernel "nope"/` (Review Focus 3).

- [ ] **Step 6: Run** `npm test` in `device/`. Expected: all pass.

- [ ] **Step 7: Commit:** `perf(device): the runtime remembers its matmul choice per graph and GPU`.

### Task 3: The device agent reports and remembers

**Files:**
- Create: `device/agent/store.js` (`idbStore(dbName, storeName, idb = globalThis.indexedDB)`, returning `{ get, set }`)
- Modify:
  - `device/agent/agent.js` (`#probe`: add `matmul` from `this.runtime.matmulChoice`);
  - `device/agent/worker.js` (`loadRuntime` passes `{ matmulCache: idbStore('wgdt', 'matmul') }`).
- Test: `device/tests/agent.test.js` (Node), `device/tests/cases.js` (new `idbStoreCase`),
  `device/tests/kernels.test.js` or a fitting browser test file, `device/tests/e2e.test.js`

**Interfaces:**
- Consumes:
  - Task 1's wire form;
  - Task 2's `matmulChoice` and `matmulCache`.
- Produces: `probe_result.matmul` per Global Constraints:
  - `kernel`;
  - `tiled_ms: ms?.tiled ?? null`;
  - `reg8_ms: ms?.reg8 ?? null`;
  - `remembered: Boolean(remembered)`.

  It is absent when `matmulChoice` is `null`.

- [ ] **Step 1: Write the failing tests.**
  - `agent.test.js`:
    `test('probe_result carries the runtime\'s matmul choice')`. The fake runtime has
    `matmulChoice: { kernel: 'reg8', ms: { tiled: 44, reg8: 34 }, pairs: 10, remembered: false }`, so the
    `setup()` helper needs a `matmulChoice` option. Expect
    `sent[0].matmul` to equal `{ kernel: 'reg8', tiled_ms: 44, reg8_ms: 34, remembered: false }`.
    The existing first test (no `matmulChoice`) still expects no `matmul` key.
  - `cases.js` `idbStoreCase()`, run in the browser test page. It returns:
    - the `get` of a missing key (`null`);
    - a `set` then `get` round trip (`{ kernel: 'reg8' }`);
    - the result from a store built with `idb` = `undefined` (`get` gives `null`, `set` doesn't throw;
      Review Focus 4).

    A browser test asserts all three.

- [ ] **Step 2: Run** `node --test tests/agent.test.js` (in `device/`). Expected: the new agent test FAILS (no
  `matmul`).

- [ ] **Step 3: Implement** `store.js`, the agent change and the worker change.

- [ ] **Step 4: e2e.** In `device/tests/e2e.test.js`, after the run, assert every `probe` event has
  `matmul.kernel` in `['tiled', 'reg8']`.

- [ ] **Step 5: Run** `npm test` in `device/` and `python -m pytest -q -p no:logging`. Expected: all pass.

- [ ] **Step 6: Commit:** `device agent: report the matmul kernel and remember the choice in IndexedDB`.

### Task 4: LAN check and docs

**Files:**
- Modify:
  - `docs/issues.md` (close "Matmul kernel not in run logs": both halves done; or narrow it to what's left);
  - `docs/plans.md` (checklist);
  - `docs/benchmarks.md` (a short "Matmul kernel in run logs" note with the LAN result);
  - `CLAUDE.md` (the matmul line: kernel reported to the host, remembered per device).

**Interfaces:**
- Consumes: Tasks 1-3. The host must serve the branch's device pages, so restart the bench host if it is still the
  old one.

- [ ] **Step 1: LAN run.**
  - Start `python -m host.serve configs/nanogpt-baby-lan.toml`. Join the Mac (Chrome over `ssh mac`, or the
    printed URL opened by the user) and the iPhone.
  - Run 3 rounds, then **New run** from the dashboard so each device loads the graph again.
  - Expected:
    - run 1's `probe` events show iPhone `reg8` (`remembered: false`, timed ms) and Mac `tiled`;
    - run 2's first probe shows `remembered: true` for both.

- [ ] **Step 2: Record.** Write the matmul fields from both runs' `events.jsonl` into `docs/benchmarks.md`, then
  update `docs/issues.md`, `docs/plans.md` and `CLAUDE.md`.

- [ ] **Step 3: Commit:** `docs: matmul kernel in run logs and remembered choices, checked over the LAN`.
