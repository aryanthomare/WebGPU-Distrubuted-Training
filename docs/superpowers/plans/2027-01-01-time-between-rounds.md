# Time between sync rounds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut about 3.2 of the 5.2 s per `nanogpt-char` round in which the PC's GPU has nothing to do.

**Architecture:** Two changes to the sync round loop (`host/coordinator/engine.py`). The previous round's evaluation starts when the
first device's probe is over, so it no longer competes with packing the weights. Each device gets its chunk as soon as its own probe
is over, instead of after the slowest one. No protocol change.

**Tech Stack:** Python (asyncio, PyTorch), pytest.

**Spec:** approved in chat on 2027-01-01. Measured on a timed LAN run of `nanogpt-char` (15 s rounds, PC + Mac), per 19.4 s round:
packing the weights 2.1 s (0.7 s alone, 1.3 s next to an evaluation in a side-by-side test), the PC waiting for the Mac's probe 1.8 s,
the PC's upload and delays while training 0.7 s, its own download and probe 0.3 s, packing chunks and averaging 0.3 s.

Approaches considered for the wait: (1, chosen) hand out chunks as probes finish; (2) skip probes after the first round and size from
the previous chunk: saves the same wait but loses the two-point timing fit; (3) fetch the next round's data early: doesn't touch the wait.

## Global Constraints

- With `timing_override` (deterministic mode) chunks are still sized and taken in device-ID order once every probe is over.
- Simulated runs in virtual time still evaluate at the end of each round and stop at the round that met the target.
- Results are averaged in device-ID order; `replay` still reproduces a run exactly from its log.
- The evaluations stay one at a time, in round order, and a target still stops a run one round late.

## Review Focus

- A device whose probe times out while another is already training: its samples are served next, none twice (Task 2).
- Nobody's probe succeeds: the previous round is still evaluated (Task 1).
- The run ends or pauses right after a round: that round is still evaluated (existing tests, Task 1 runs them).
- Force stop before the evaluation has started: no error, nothing logged late (existing test, Task 1 runs it).
- A run whose jobs went out in another order than the device IDs replays exactly (Task 2).

---

### Task 1: Evaluate once the next round's weights are out

**Files:** Modify `host/coordinator/engine.py` (`_round`, `_settle`, `_run`, `__init__`); Test `tests/host/test_engine.py`

**Interfaces:** Produces `Coordinator._start_scoring() -> None`: starts evaluating the newest unscored round
(`self._unscored: tuple[int, dict] | None`), once; does nothing when there is none.

- [ ] **Step 1: Write the failing tests**
  - `test_evaluation_waits_for_the_next_rounds_first_probe`: 2 rounds with `TrackingDevice`s (0.05 s probes) and an `engine.evaluate`
    that appends `("eval", None)` to the same trace. The second evaluation (round 1's) comes after the third `"end"` (round 2's first).
  - `test_evaluated_when_every_probe_of_the_next_round_fails`: both devices drop in round 2's probe: `eval` events for rounds 1 and 2.
- [ ] **Step 2: Run them.** `python -m pytest -q -p no:logging -n 0 tests/host/test_engine.py -k "evaluation_waits or every_probe"`.
  Expected: the first fails, the second passes (it guards the change).
- [ ] **Step 3: Implement.** `_run` stores `_unscored` after each round; `_round` calls `_start_scoring` when a probe is over (answered or
  not); `_settle` calls it first, so a round with no next round is evaluated there. In virtual time `_run` settles at once.
- [ ] **Step 4: Run** `tests/host/test_engine.py`, `test_simclock.py`, `test_streaming.py`, `test_async.py`. Expected: all pass.
- [ ] **Step 5: Commit**

### Task 2: A device's job follows its own probe

**Files:** Modify `host/coordinator/engine.py` (`_round`); Test `tests/host/test_engine.py`

- [ ] **Step 1: Write the failing tests** (virtual time, `SimDevice(wait=True)`, device `a` slow and `b` fast)
  - `test_a_fast_devices_job_does_not_wait_for_a_slow_probe`: in every round `b`'s `job` event comes before `a`'s `probe` event;
    `replay(run_dir)` equals the last checkpoint bit for bit.
  - `test_fixed_timing_hands_out_chunks_in_device_order`: with `timing_override`, each round's two `job` events follow both `probe`
    events, `a` first.
  - `test_a_slow_probe_dropped_while_another_trains`: `a` stalls past the deadline in round 1: `b` has a result, `a`'s probe samples
    are the first ones served in round 2, and no sample is served twice among the trained ones.
- [ ] **Step 2: Run them.** Expected: the first fails, the other two pass (they guard the change).
- [ ] **Step 3: Implement.** One coroutine per device: probe, then (fixed timing: once all probes are over) size, take, log `job`, train.
- [ ] **Step 4: Run** the files of Task 1 plus `test_net.py`, `test_verify.py`, `test_dashboard.py`, `test_gpt_run.py`, `test_batchnorm.py`. Expected: all pass.
- [ ] **Step 5: Commit**

### Task 3: Measure, document

- [ ] One timed LAN run of `nanogpt-char` (4 rounds of 15 s, PC + Mac) and one of Baby GPT. Expected: the `nanogpt-char` round about 3 s
  shorter for the same PC steps, every check passes.
- [ ] `docs/benchmarks.md` (new section), `docs/assumptions.md` ("Chunks are handed out after every probe is in" replaced; the evaluation
  note), `docs/issues.md` (the idle-time question), `docs/plans.md`, `CLAUDE.md` (one line).
- [ ] Full host suite, then `npm run test:all` in `device/`. Commit.
