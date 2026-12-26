# Background Host Work Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Devices stop waiting for the host's checks and evaluation: a sync round ends when its results are averaged.

**Architecture:** One loss-based `check` replaces `quick_check` and `full_check`; three rules (join, periodic, every
round) pick which results to check, and every check runs on the existing single verify worker. In sync mode the
evaluation of round r runs in a background task while round r + 1 trains; its stop decision is read at the end of r + 1.

**Tech Stack:** Python 3.14 (asyncio, torch), pytest; dashboard JS with node:test; headless Chrome for the e2e tests.

**Spec:** docs/superpowers/specs/2026-11-16-verification-on-join-design.md (checks) and
docs/superpowers/specs/2026-12-25-background-evaluation-design.md (evaluation)

## Global Constraints

- Devices and the protocol stay as they are (protocol 5). Training, averaging and replay results are unchanged.
- A failed or crashed check never ends a run. A normal stop waits for queued checks before `run_end`; a force stop drops them.
- `[rounds]`: `verify_steps` int >= 2, default 16; `quick_checks` bool, default false; `verify_every` int >= 0, default 0.
  `verify_tolerance` stays 1e-4 and `round_tolerance` 0.05. All five may differ on resume.
- `verify` event: `{round, device, level, steps, error, ok}` (async: plus `job`); `weights_error` only when weights were
  compared (null when not finite); `first_bad_step` (0 = the probe) only when a loss failed.
- One `eval` event per finished round, in round order.
- Work on a branch from `main` that already holds the uncommitted Continue and crash-safety fixes as their own commit.
- Tests: `python -m pytest -q -p no:logging` at the root, `npm test` in `device/`; `npm run test:all` once, before merge.
- Commit trailer: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. A run that met its target and then has too few devices: it ends instead of waiting for devices → Task 3
   `test_target_met_before_a_pause_ends_the_run`.
2. A force stop during an evaluation: no `best` files or events appear afterwards → Task 3
   `test_force_stop_drops_the_running_evaluation`.
3. Evaluation slower than a round: never two at once, `eval` events in round order → Task 3 `test_slow_evaluations_stay_in_order`.
4. The target is met by the very last round: `stopped_by` is the target, not `max_rounds` → Task 3
   `test_target_met_on_the_last_round`.
5. Continuing or resuming an old run whose `config.json` has `verify_every = 10` with a config that now has 0 → Task 2
   `test_check_settings_may_change_on_resume`.

---

### Task 1: One check that compares losses

**Files:**
- Modify: `host/coordinator/verify.py`
- Test: `tests/host/test_verify.py`

**Interfaces:**
- Produces: `check(ir, weights, probe_batch, chunk_batch, hyper, probe_loss, losses, steps, tolerance, round_tolerance,
  final_weights=None, change=False) -> dict`, the event fields `{"steps", "error", "ok"}` plus `weights_error` and
  `first_bad_step` as in Global Constraints. `losses` holds every job step's loss; `chunk_batch` holds at least the rows
  of the steps replayed. `final_weights` is compared only when the whole round (1 + len(losses) steps) fits in `steps`.
- Keeps: `_round`, `rel_err`, `round_err`, `verdict` (replay uses the first three). `quick_check` and `full_check` stay
  until Task 2 removes their callers.

- [ ] **Step 1: Write the failing tests.** Helper `_trained(setup, rows)` returns `(probe, chunk, probe_loss, losses,
  final)` from M3's `_round` (batch 8, `HYPER`); `_check(setup, t, steps, **kw)` calls `check` with tolerances 1e-4, 0.05.

```python
def test_check_passes_correct_losses(setup):
    t = _trained(setup, 64)                                       # 8 job steps
    assert _check(setup, t, steps=4) == {"steps": 4, "error": 0.0, "ok": True}

@pytest.mark.parametrize("bad", [0, 3])                           # the probe, and a later step
def test_check_names_the_first_bad_step(setup, bad):
    ...  # add 0.01 to that step's loss and to the one after it
    assert r["ok"] is False and r["first_bad_step"] == bad and r["error"] > 1e-3

def test_check_ignores_steps_past_the_limit(setup):               # losses[3] is step 4: not replayed at steps=4
    ...
    assert r["ok"] is True

def test_check_compares_weights_when_the_round_fits(setup):
    t = _trained(setup, 24)                                       # probe + 3 steps
    ok = _check(setup, t, steps=16)
    assert ok["steps"] == 4 and ok["weights_error"] == 0.0 and ok["ok"] is True
    ...  # final 10% too far from the start
    assert bad["ok"] is False and bad["weights_error"] == pytest.approx(0.1, rel=1e-3) and "first_bad_step" not in bad
    assert "weights_error" not in _check(setup, t, steps=3)

def test_check_fails_a_loss_that_is_not_finite(setup):            # losses[1] = nan
    ...
    assert (r["error"], r["ok"], r["first_bad_step"]) == (None, False, 2)
```
  Also port `test_full_check_of_a_float16_change` to `check(..., change=True)`: `weights_error == 0.0`.

- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_verify.py -k check_`. Expected: the new tests fail
  on importing `check`.
- [ ] **Step 3: Implement `check`.** Replay `chunk_batch[: (n - 1) * batch]` with `n = min(steps, 1 + len(losses))`. Compare
  float32 against float32, as `quick_check` does. A step is bad unless its error is finite and `<= tolerance`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** "verify: one check that compares losses step by step".

### Task 2: Rules, config and the worker queue

**Files:**
- Modify: `host/experiments/config.py`, `host/coordinator/engine.py`, `host/coordinator/async_engine.py`,
  `host/coordinator/verify.py` (delete `quick_check`, `full_check`), every `configs/*.toml` that sets `verify_every`
- Test: `tests/host/test_verify.py`, `test_engine.py`, `test_async.py`, `test_gpt_run.py`

**Interfaces:**
- Consumes: `check` from Task 1.
- Produces, in `engine.py`:
  - `@dataclass class Work`: `job: int` (the round in sync mode), `device: str`, `start: dict`, `probe: Tensor`,
    `chunk: Tensor`, `probe_loss: float`, `losses: list`, `weights: dict`. `async_engine._Done` extends it with
    `version`, `samples` and `change`.
  - `Coordinator._request_checks(n: int, works: list[Work]) -> None`: applies the rules (n = round or version) and queues
    one task per picked device in device-ID order.
  - `Coordinator._log_verify(job: int, did: str, level: str, fields: dict) -> None`; async adds `job` and logs its version.
- Rules: join (device not in `self._checked`, `verify_steps`), periodic (`n % verify_every == 0`,
  `sorted(ids)[(n // verify_every) % len(ids)]`, `verify_steps`), quick (`quick_checks`, 2 steps). A device picked more than
  once is checked once: the first level in that order, at the most steps.
- Async calls `_request_checks` in `_apply`, on the results just applied. So a job discarded at the end of a run isn't
  checked: its result was never used. (The spec says "every job"; this is what keeps it one check per job.)

- [ ] **Step 1: Write the failing tests.**
  - `test_config_verify_keys`: defaults `(verify_every, verify_steps, quick_checks) == (0, 16, False)`; `ValueError` naming
    the key for `verify_steps` 1, `true` and 2.5, `quick_checks` 1, `verify_every` -1.
  - `test_check_settings_may_change_on_resume`: run 2 rounds with `verify_every=10`, resume with all five changed: it runs.
  - `test_defaults_check_each_device_once`: 3 rounds, 2 devices: the `verify` events are exactly 2, both `join`, ok,
    `steps <= 16`; a device that joins in round 2 gets its own.
  - `test_quick_checks_every_round`: `quick_checks=True`: round 1 gives 2 `join`, rounds 2 and 3 give 2 `quick` each, `steps == 2`.
  - `test_periodic_rotates` (now with `verify_every=2` set explicitly): `[(2, "b"), (4, "a")]`; and with
    `quick_checks=True` too, each device still has one `verify` per round.
  - `test_slow_check_does_not_hold_rounds`: `engine.check` slowed by 1 s, `quick_checks=True`: every `round_start` is
    logged before the first `verify`, and all checks are in before `run_end`.
  - `test_crashing_check_is_logged_not_fatal`: `error` null, `ok` false, the run finishes.
  - `test_wrong_gpu_is_flagged_not_dropped`: device b's join fails with `first_bad_step == 1`; its result is still averaged.
  - Async `test_verification_per_job`: with `quick_checks=True, verify_every=2`, one `verify` per applied job, and each
    device's first applied job is `join`.
- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_verify.py tests/host/test_async.py`. Expected: the new
  tests fail (unknown config keys, `quick` events by default).
- [ ] **Step 3: Implement.** `RESUME_FREE` gains the five fields. A `_check_verify(cfg)` joins `check_config`. The task calls
  `offload(self._verifier, check, ...)` with `hyper_for(job, did, lr_at(cfg, job))`; pass `final_weights` only when the round
  fits in the steps, so a queued check of a long round doesn't hold the device's weights. Mark the queue:
  `shortcut: one worker, unbounded queue; quick_checks slower than a round pile up, add workers or skip then`.
  Delete the inline checks in `_round` and `_one_job`, `_full_check`, `_schedule_full_checks`, `_full`, `quick_check`,
  `full_check` and their tests.
- [ ] **Step 4: Configs.** Drop every `verify_every` line with its comment; `verify_tolerance` and `round_tolerance` comments
  say "checked losses" and "weights, when the whole round fits in verify_steps".
- [ ] **Step 5: Update tests that relied on the old policy:** the `verify` count in `test_runs_rounds_and_logs` is 2; tests
  that expect `quick` or `periodic` set `quick_checks=True` or `verify_every` themselves.
- [ ] **Step 6: Run** `python -m pytest -q -p no:logging`. Expected: all pass.
- [ ] **Step 7: Commit** "verify: check each device once when it joins, off the round".

### Task 3: Evaluate while the next round trains

**Files:**
- Modify: `host/coordinator/engine.py`; `host/coordinator/async_engine.py` (new signatures only)
- Test: `tests/host/test_engine.py`, `tests/host/test_restart.py`

**Interfaces:**
- `_evaluate(weights: dict) -> dict`; `_note(rnd: int, weights: dict, metrics: dict)`; `_target_reached(rnd: int, metrics: dict)
  -> str | None` (patience is `rnd - best round`). Async passes `self.round` and `self.weights`.
- `_round() -> None`: ends after averaging and the due checkpoint.
- `_score(rnd: int, weights: dict) -> dict`: evaluate, log `eval`, `_note`. Runs as the task `self._scoring`.
- `_settle() -> str | None`: waits for `self._scoring` if there is one, keeps its metrics for `run_end`, and returns
  `_target_reached` for its round.

- [ ] **Step 1: Write the failing tests.** (`evaluate` is patched as `engine.evaluate`; slow means `time.sleep` in it.)
  - `test_next_round_does_not_wait_for_evaluation`: evaluation takes 0.3 s, 3 rounds: `round_start` 2 comes before `eval` 1,
    there are 3 `eval` events, and `run_end` carries round 3's loss.
  - `test_slow_evaluations_stay_in_order`: 5 rounds: the most evaluations running at once is 1; `eval` rounds are `[1, 2, 3, 4, 5]`.
  - `test_target_stops_one_round_later`: `target_accuracy=0.01`: `stopped_by == "target_accuracy"`, `rounds == 2`,
    checkpoint 2 exists, `run_end.round == 2`.
  - `test_target_met_on_the_last_round`: the same with `max_rounds=1`: `("target_accuracy", 1)`.
  - `test_target_met_before_a_pause_ends_the_run`: one of two devices leaves during round 1, `wait_for_devices=True`, the
    target is met in round 1: the run ends by itself (under a 10 s timeout) with `("target_accuracy", 1)`.
  - `test_force_stop_drops_the_running_evaluation`: cancel while round 1's evaluation runs, then wait for its thread:
    `best.json` is unchanged, no `eval` 1, and no asyncio error is reported.
  - `test_failed_evaluation_ends_the_run`: evaluation raises for round 1: `run()` raises that error.
  - `test_virtual_time_stops_at_once`: `run_virtual` with `target_accuracy=0.01`: `rounds == 1`.
  - `test_best_weights_are_the_evaluated_round's`: the existing `test_best_tracks_the_lowest_validation_loss` covers this; keep it
    and slow evaluation down in it so rounds overlap.
- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_engine.py`. Expected: the new tests fail, except
  `test_target_met_on_the_last_round` and `test_virtual_time_stops_at_once`, which pin today's behaviour.
- [ ] **Step 3: Implement the loop.**

```python
await self._round()
stopped_by = await self._settle()  # the round before's evaluation: its targets stop the run one round late
self._scoring = asyncio.create_task(self._score(self.round, self.weights))
await asyncio.sleep(0)  # in virtual time the evaluation has now run, so simulated runs stop where they always did
if self._scoring.done():
    stopped_by = stopped_by or await self._settle()
if stopped_by or self._stop: ...
```
  Before pausing for devices, `_settle()` and end the run if it returns a reason. After the loop, `_settle()` once more: its
  reason replaces `max_rounds`, `stop` and `no_devices`, not an earlier target. `run_async`'s `finally` cancels
  `self._scoring` before the log closes.
- [ ] **Step 4: Update tests for the later stop:** `test_target_accuracy_and_stop`, `test_targets_read_the_validation_set`
  (2 rounds), `test_patience_stops_after_rounds_without_improvement` (3), `test_resume_may_change_patience` (4),
  `test_resume_from_a_checkpoint_older_than_the_best` (6), and `test_continue_runs_n_more_rounds_in_the_same_folder` (first
  run 2 rounds, two more after Continue). Any other test that changes is a finding: understand it before editing it.
- [ ] **Step 5: Run** `python -m pytest -q -p no:logging`. Expected: all pass.
- [ ] **Step 6: Commit** "engine: evaluate a round while the next one trains".

### Task 4: Dashboard and browser tests

**Files:**
- Modify: `dashboard/state.js` (`eval` case, `feedText`), `device/e2e/e2e.test.js`
- Test: `device/tests/dashboard.test.js`

- [ ] **Step 1: Write the failing tests.**
  - `an eval that arrives during the next round goes to its own round`: `round_start` 1, `round_start` 2, `eval` 1: round 1 has
    the loss, round 2 has none, `host.phase` is still `probing`; the header's accuracy is updated.
  - The feed calls checks by their level: `/Mac join check round 1 passed/`.
- [ ] **Step 2: Run** `node --test tests/dashboard.test.js` in `device/`. Expected: both fail.
- [ ] **Step 3: Implement.** `eval` looks its round up in `state.rounds` by number and sets the phase to `idle` only when it is
  `state.run.round`. The feed text uses `${e.level} check`.
- [ ] **Step 4: Update the e2e tests:** the spiral run has no `quick` checks and one `join` per device; the GPT and float16
  runs have exactly 2 checks. Every check still has to pass.
- [ ] **Step 5: Run** `npm run test:all` in `device/`. Expected: all pass. The GPT test is known to miss its first-probe
  deadline sometimes (docs/issues.md): if it does, run that test alone once and report both results.
- [ ] **Step 6: Commit** "dashboard: evaluations that arrive during the next round".

### Task 5: Docs

**Files:** `spec/protocol.md` (example round: the host averages, then evaluates while round 13 runs), `docs/assumptions.md`
("Evaluation", "Live verification", the 5b build choices, best round and patience), `docs/issues.md` (M7 items on check cost,
join checks on big models and host work after uploads; the full-check entries), `docs/plans.md` (checklist), `CLAUDE.md` (the
new options, one line).

- [ ] **Step 1: Update them.** Record under Decided: checks once on join by default (2026-11-16) and stopping one round late
  (2026-12-25). Leave the LAN figures open in `docs/issues.md` until Task 6.
- [ ] **Step 2: Check** `grep -rn "quick check\|full check" CLAUDE.md docs/assumptions.md spec configs`: every hit left describes
  the new policy or a dated past result.
- [ ] **Step 3: Commit** "docs: checks and evaluation off the round".

### Task 6: Measure on the LAN (needs the user's devices)

- [ ] **Step 1: Ask the user** to have the PC and the Mac ready with the join page open.
- [ ] **Step 2: Run** `configs/nanogpt-char-lan.toml` for 6 rounds, then `configs/nanogpt-baby-lan.toml` for 6.
- [ ] **Step 3: Report**, from `events.jsonl`: the median `round_start` to `round_start` time against 55 s and 17 s; each join
  check's result and duration; evaluation time while devices train; and whether the host PC's own probe and step times got
  worse, since its CPU now works during training.
- [ ] **Step 4: Record** the results in `docs/benchmarks.md`, close or update the `docs/issues.md` items, and commit.
