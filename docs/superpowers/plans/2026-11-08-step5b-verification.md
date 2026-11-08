# Build Step 5b: Live Verification Against M3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** While a run trains, the host checks every device's GPU results against M3 (the PyTorch reference interpreter), logs the error as a `verify` event, and shows it in the dashboard's Verification column, so a broken kernel or driver is caught in the run instead of afterwards with `replay`.

**Architecture:**
- **Host:** a new pure module `host/coordinator/verify.py` holds the two checks. The engine runs the cheap check inline after each `result`. It queues the full checks on a single worker thread, so a multi-second M3 replay never blocks the event loop and its 5 s heartbeats. A full check logs its `verify` event when it finishes, possibly during a later round, and the run waits for queued checks before `run_end`.
- **Nothing changes on the wire:** verification uses only what the host already has (the round-start weights, the sample indices, and the device's probe loss, `losses` and final weights). No protocol change and no device change.
- **Dashboard:** `dashboard/state.js` handles `verify` events; `app.js` fills the existing Verification column.

**Tech Stack:** Python 3.14, PyTorch (M3), `concurrent.futures.ThreadPoolExecutor`, plain ES modules, Node 20 `node:test`, playwright-core 1.64.1 with installed Chrome.

**Spec:**
- [docs/assumptions.md](../../assumptions.md), "Live verification (M3)" (Decided), "Dashboard content (M9)" items 2 and 4.
- The M3 row and build-order item 5 in [docs/plans.md](../../plans.md).

## Global Constraints

- **Three levels (decided):**
  1. **Quick check, every device, every round:** M3 redoes the probe step and the first chunk step (2 steps) from the round-start weights, and compares the probe loss and `losses[0]` from `result`.
  2. **Full check when a device first joins:** M3 replays that device's whole first round (probe + all N steps) and compares the final weights.
  3. **Occasional full check:** one device, rotating, every **K = 10** rounds (run config; can be turned off).
- **Tolerance (decided):** relative, `max |gpu − ref| / (1 + |ref|) ≤ 1e-4`. The actual error is logged every time.
- **On failure (decided):** flag it in the log and on the dashboard, keep training, drop nothing. The device's update is still averaged.
- **Config (this plan's choice):** two fields in `[rounds]`: `verify_every = 10` (K; `0` turns level 3 off) and `verify_tolerance = 1e-4`. Levels 1 and 2 are always on.
- **Event (this plan's choice):** `{"event": "verify", "round": r, "device": id, "level": "quick" | "join" | "periodic", "steps": n, "error": e, "ok": bool}`.
  - `round` is the round whose work was checked, not the round in which the event was logged.
  - `error` is `null` when it isn't a finite number, and `ok` is then `false`.
- **"First joins" means the first round a device ID trains in this run** (a `result` is logged). A resumed run checks every device again. A rejoin with a new ID counts as a new device.
- **Level 3 rotation:** in round r with `r % K == 0`, pick device `sorted(result ids)[(r // K) % n]`. If that device already gets a join check this round, the join check counts.
- **Cost (measured):** M3 takes 0.26 ms per spiral step on the PC, so a full check of a 24k-step chunk takes about 6 s, three times the 2 s round. Full checks therefore run off the event loop, one at a time.
- **No change to `spec/protocol.md`:** the dashboard already gets every event.

## Review Focus

1. **A full check slower than a round:** it must not delay rounds, heartbeats or the dashboard. Queued checks run one at a time, and their events arrive late but carry the round they checked. Task 2 tests this with a slowed-down check (the run's rounds finish while it is still pending).
2. **Stop while full checks are queued:** a normal stop waits for them, so `events.jsonl` ends with every `verify` before `run_end`. Force stop cancels the waiting and must not crash or write after the log is closed. Task 2 tests both.
3. **A wrong GPU result:** it gets `ok: false`, the run continues, and the device's update is still averaged. The dashboard must keep the failure visible after later passing checks; a "N failed" count does that. Tasks 2 and 3.
4. **Non-finite numbers:** a NaN error must not write invalid JSON (`NaN`) that breaks the dashboard's `JSON.parse`. Task 1 (`error` becomes `null`, `ok` false).
5. **A dashboard opened mid-run:** the Verification column must match one open from the start (the reducer replays `verify` events from the history). Task 3.

---

## File structure

- Create `host/coordinator/verify.py`: `rel_err`, `quick_check`, `full_check` (pure functions over M3).
- Modify `host/experiments/replay.py`: use `verify.rel_err` in place of its own `_rel_err`.
- Modify `host/experiments/config.py`: `verify_every`, `verify_tolerance` in `RunConfig` and `[rounds]`.
- Modify `host/coordinator/engine.py`: run the checks, queue the full checks, wait for them before `run_end`.
- Modify `dashboard/state.js`, `dashboard/app.js`: the `verify` event, the Verification column, feed lines.
- Modify `configs/spiral-lan.toml`, `configs/spiral-e2e.toml`: the two new keys, with comments.
- Tests: create `tests/host/test_verify.py`; modify `tests/host/test_engine.py` (event counts), `device/tests/dashboard.test.js`, `device/tests/e2e.test.js`.
- Docs: `docs/plans.md`, `docs/assumptions.md`, `docs/issues.md`, `CLAUDE.md`.

---

### Task 1: The checks (pure) and their config

**Files:**
- Create: `host/coordinator/verify.py`
- Modify: `host/experiments/replay.py`, `host/experiments/config.py`
- Test: `tests/host/test_verify.py`

**Interfaces:**
- Produces:
  - `rel_err(got: dict[str, Tensor], ref: dict[str, Tensor]) -> float`: max over keys of `((got - ref).abs() / (1 + ref.abs())).max()`.
  - `quick_check(ir, weights, probe_batch, first_batch, hyper, probe_loss: float, first_loss: float) -> float`: M3 runs the probe step from `weights`, then one step on `first_batch` (the chunk's first `batch_size` rows). Returns `rel_err` over `{"probe": probe_loss, "step1": first_loss}` against the two M3 losses, as 0-d float32 tensors.
  - `full_check(ir, weights, probe_batch, chunk_batch, hyper, final_weights) -> float`: M3 runs probe then the whole chunk with `run_chunk`, and returns `rel_err(final_weights, ref)`.
  - `verdict(error: float, tolerance: float) -> tuple[float | None, bool]`: `(error, error <= tolerance)` if `error` is finite, else `(None, False)`.
  - `RunConfig.verify_every: int = 10`, `RunConfig.verify_tolerance: float = 1e-4`, both loadable from `[rounds]`.

- [ ] **Step 1: Write the failing tests** in `tests/host/test_verify.py`, using `build_run(RunConfig())` for the IR, weights and data:
  - `test_quick_check_matches_m3`: feed the losses from `run_chunk` on the same batches. The error is `0.0`.
  - `test_quick_check_catches_wrong_loss`: `probe_loss + 0.01` with loss ≈ 1.1 gives an error > 1e-3, and `first_loss` off by 1e-3 is also caught.
  - `test_full_check_matches_and_catches`: final weights from `run_chunk` over probe + a 3-batch chunk give `0.0`. Adding `1e-3` to one element of one weight gives an error ≥ 1e-3 / (1 + |w|) and > 1e-4.
  - `test_verdict_nan`: `verdict(float("nan"), 1e-4) == (None, False)`, `verdict(5e-5, 1e-4) == (5e-5, True)`, and `verdict(2e-4, 1e-4)[1] is False`.
  - `test_config_verify_keys`: a TOML with `[rounds] verify_every = 0` and `verify_tolerance = 2e-4` loads. `RunConfig()` defaults are `10` and `1e-4`.

- [ ] **Step 2: Run them to verify they fail**
  Run: `python -m pytest -q -p no:logging tests/host/test_verify.py`
  Expected: FAIL (`ModuleNotFoundError: host.coordinator.verify`).

- [ ] **Step 3: Implement `verify.py`, the config fields (`"verify_every", "verify_tolerance"` added to `SECTIONS["rounds"]`), and switch `replay.py` to `from host.coordinator.verify import rel_err`** (delete `_rel_err`). `verify.py` imports only `torch` and `host.interp` (not the engine, so the engine can import it).

- [ ] **Step 4: Run the new tests and the replay tests**
  Run: `python -m pytest -q -p no:logging tests/host/test_verify.py tests/host/test_engine.py`
  Expected: all pass.

- [ ] **Step 5: Commit**
  `git commit -m "feat(verify): quick and full M3 checks, verify config"`

---

### Task 2: The engine runs the three levels

**Files:**
- Modify: `host/coordinator/engine.py`, `configs/spiral-lan.toml`, `configs/spiral-e2e.toml`
- Test: `tests/host/test_verify.py`, `tests/host/test_engine.py` (`test_runs_rounds_and_logs` counts)

**Interfaces:**
- Consumes: Task 1's `quick_check`, `full_check`, `verdict`, `cfg.verify_every`, `cfg.verify_tolerance`.
- Produces: `verify` events (Global Constraints shape). `Coordinator._checked: set[str]` holds the device IDs that have had their join check scheduled.

- [ ] **Step 1: Write the failing tests** (sim devices train with M3, so their errors are exactly 0):
  - `test_every_result_gets_a_quick_check` (`BASE`, 3 rounds, 2 devices): 6 `quick` events, each `steps == 2`, `error == 0.0`, `ok`. Each quick event's `(round, device)` equals a `result`'s.
  - `test_join_check_once_per_device`: exactly one `join` per device, for round 1, with `steps == 1 + job.steps`, `ok`. A device that joins in round 2 (via `Coordinator.join` between rounds, the `test_waits_for_devices_then_runs` pattern) gets its `join` for round 2.
  - `test_periodic_rotates` (`verify_every=2`, `max_rounds=4`, devices `a`, `b`): `periodic` events for (round 2, `b`) and (round 4, `a`). With `verify_every=0`: no `periodic` events.
  - `test_wrong_gpu_is_flagged_not_dropped`: a `SimDevice` subclass whose `train` adds `1e-2` to `losses[0]` and `1e-2` to one weight element. Its `quick` and `join` events have `ok: false`. There is no `dropped` event, `summary.rounds == 3`, and the round-1 checkpoint equals fedavg of both devices' weights (the bad update was still averaged).
  - `test_slow_full_check_does_not_hold_rounds`: monkeypatch `engine.full_check` with a wrapper that sleeps 1.0 s, then calls the real one. With `BASE` (3 rounds of simulated time, near-instant in wall time), every `eval` event's `t` is earlier than the first `join` event's `t`, and all `verify` events come before `run_end` in `events.jsonl`.
  - `test_force_stop_with_pending_check`: the same slow patch. Cancel the run task after round 1's `eval` (the `on_state`/`asyncio` pattern in `test_stop_while_waiting`). The task ends with `CancelledError` and no exception is logged after the log closes (`caplog`/`recwarn` clean). `events.jsonl` parses line by line.
  - Update `test_runs_rounds_and_logs`: its exact `Counter` gains `"verify": 8` (6 quick + 2 join).

- [ ] **Step 2: Run them to verify they fail**
  Run: `python -m pytest -q -p no:logging tests/host/test_verify.py tests/host/test_engine.py::test_runs_rounds_and_logs`
  Expected: FAIL (no `verify` events).

- [ ] **Step 3: Implement in `engine.py`.** One way that fits the existing code:
  - In `_round`, keep `start = self.weights` (the round-start weights; `strategy.combine` returns a new dict).
  - Right after each `result` event, run `quick_check` inline (two M3 steps, under 1 ms). Pass the chunk's first `cfg.batch_size` rows as `first_batch`, then log `verify`.
  - After the train loop, pick the full checks: `join` for each result device not in `self._checked` (add it now, not when the check finishes), plus the level-3 pick. For each, `self._checks.add(asyncio.create_task(self._full(...)))`, with a done-callback that discards the task. `_full` awaits `loop.run_in_executor(self._verifier, full_check, ...)` and logs the event on the loop. `RunLog` is not thread-safe, and the dashboard listeners need the loop.
  - `self._verifier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")`, created in `run_async`. Its `finally` calls `self._verifier.shutdown(wait=False, cancel_futures=True)` before `self.log.close()`.
  - In `_run`, before `run_end`: `await asyncio.gather(*self._checks)`.
  - Comment on the executor: `# shortcut: one worker, so full checks queue if they take longer than K rounds; parallelize or sample when models grow (issues.md)`.
  - Add `verify_every = 10` and `verify_tolerance = 1e-4` with one-line comments under `[rounds]` in both TOML configs.

- [ ] **Step 4: Run all Python tests**
  Run: `python -m pytest -q -p no:logging`
  Expected: all pass (125 + new).

- [ ] **Step 5: Commit**
  `git commit -m "feat(coordinator): live verification against M3 (quick every round, full on join and every K rounds)"`

---

### Task 3: The dashboard shows verification

**Files:**
- Modify: `dashboard/state.js`, `dashboard/app.js`
- Test: `device/tests/dashboard.test.js`, `device/tests/e2e.test.js`

**Interfaces:**
- Consumes: `verify` events.
- Produces: each device in the state gains `verify: {error, ok, level, round} | null` (the latest check) and `failures: number`. The feed gains `verify` lines: every `join`/`periodic` check, and failed `quick` checks.

- [ ] **Step 1: Write the failing tests** in `dashboard.test.js`:
  - `test('verify events set the latest check and count failures')`: after `oneRound(1)` plus `verify` quick (ok, 3e-5) for `a`, `a.verify` is `{error: 3e-5, ok: true, level: 'quick', round: 1}` and `failures` is 0. After a failed `join` and then a passing quick, `a.verify.ok === true` and `a.failures === 1`.
  - `test('feed shows full checks and failures, not passing quick checks')`: a passing quick adds nothing to the feed. A passing join adds a line matching `/full check .*passed/`. A failed quick adds a `verify` line matching `/failed/`. A `null` error renders as `not a number`.
  - Extend `'replaying history equals applying events live'`: add `verify` events to `history()`, so replay equality covers them (Review Focus 5).
  - In `e2e.test.js`, first test: after the run, every `verify` event has `ok === true` and `error < 1e-4`. There is one `quick` per `result` and one `join` per device. While the dashboard is open, the Verification cell of each `tr[data-device]` shows a number (matches `/\d\.\de-\d|0/`).

- [ ] **Step 2: Run them to verify they fail**
  Run: `cd device && npm test`
  Expected: the new dashboard tests and the e2e assertions FAIL.

- [ ] **Step 3: Implement.**
  - **`state.js`:**
    - Handle `verify` in `applyEvent`.
    - Add `verify: null, failures: 0` to the device defaults.
    - Feed text: `` `${name} ${level === 'quick' ? 'quick check' : 'full check'} round ${round} ${ok ? 'passed' : 'failed'} (${steps} steps, error ${fmt})` ``, where `fmt` is `error.toExponential(1)` or `not a number`.
    - The feed's red styling covers `li[data-kind="verify"][data-ok="false"]`. Add `ok` to feed items so `app.js` can set `data-ok`.
  - **`app.js`:** the fifth column shows `–` before the first check, otherwise `error.toExponential(1)` with the level in `<small>`. When `failures > 0`, add `<small class="fail">N failed</small>` in `var(--danger)`; when the latest check failed, the error itself also turns `var(--danger)`. Add the matching CSS to `index.html`.

- [ ] **Step 4: Run the JS tests**
  Run: `cd device && npm test`
  Expected: all pass (51 + new).

- [ ] **Step 5: Commit**
  `git commit -m "feat(dashboard): verification column and feed lines"`

---

### Task 4: Docs, the Mac, and a LAN run

**Files:**
- Modify: `docs/plans.md` (status: build step 5b), `docs/assumptions.md`, `docs/issues.md`, `CLAUDE.md`

- [ ] **Step 1: Docs.**
  - **assumptions.md, Assumed:**
    - the `verify` event shape;
    - the two config keys in `[rounds]`;
    - "first joins" = first round with a result for that ID;
    - the level-3 rotation rule;
    - full checks off the event loop on one worker;
    - a normal stop waits for queued checks.
  - **issues.md, M7:** "Full checks cost 0.26 ms per spiral step on the CPU (about 6 s for a 24k-step chunk). They run on one worker thread, so with bigger models (MNIST CNN) or many devices they can fall behind. Options then: parallel workers, checking a sample of steps, or a lower K." Also record the measured GPU errors from the LAN run (Step 3) as research data.
  - **plans.md:** tick 5b in the status list. **CLAUDE.md:** phase line ("Next: the MNIST CNN").

- [ ] **Step 2: Full suites on the PC; commit; push; the Mac runs both suites** (its Apple M4 is the second GPU the e2e checks verify on).
  Run: `python -m pytest -q -p no:logging` and `cd device && npm test`
  Expected: all pass on both machines.

- [ ] **Step 3: LAN run, PC host + Mac client:** `python -m host.serve configs/spiral-lan.toml` with the dashboard open.
  Expected: every `verify` event is `ok`. The Verification column shows errors for both devices, around 1e-5. A periodic check appears at round 10 if the run lasts that long (it may stop earlier at 95% accuracy; run with `target_accuracy = 0` via a copy of the config to see one). Record the error per GPU and level in issues.md (Step 1).

- [ ] **Step 4: Commit**
  `git commit -m "docs: build step 5b (live verification) complete"`
