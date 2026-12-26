# Verification on Join Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** By default, each device is checked once when it joins (M3 replays its first 16 steps and compares the
losses), more checks are opt-in, and no check ever holds up a round.

**Architecture:** `host/coordinator/verify.py` gets one check, `check(...) -> Check`, which replaces `quick_check` and
`full_check`, and one rule function, `pick_checks(...)`, which says which devices to check and for how many steps.
Both engines queue every check on the one verify worker thread through a shared `Coordinator._queue_check` and never
await it before the round ends. Config gains `verify_steps` and `quick_checks`, and `verify_every` defaults to 0.

**Tech Stack:** Python 3.14 (torch, asyncio), pytest; node:test + headless Chrome for the end-to-end tests.

**Spec:** docs/superpowers/specs/2026-11-16-verification-on-join-design.md

## Global Constraints

- Devices and the protocol are unchanged (protocol 5): nothing under `device/` changes except `device/e2e/e2e.test.js`
  assertions; `spec/protocol.md` is untouched.
- Training, combining, replay and run results are unchanged; checks only read. Checkpoints of a run are bit-identical
  to what the same run wrote before this change.
- A failed or crashed check never ends a run: a crash logs `error: null, ok: false`.
- Defaults, `[rounds]`: `verify_steps = 16` (int >= 2), `quick_checks = false`, `verify_every = 0`,
  `verify_tolerance = 1e-4`, `round_tolerance = 0.05`.
- Loss error: `max over the replayed steps of |gpu - ref| / (1 + |ref|)`, passing at `verify_tolerance`. Weights
  error (only when the whole round has `<= steps` steps): `||gpu - ref|| / ||ref - start||` (`round_err`), float16
  runs through `sim_change`, passing at `round_tolerance`.
- Rule levels in table order: `join` (H = `verify_steps`), `periodic` (H), `quick` (2 steps). A device picked by
  several rules in a round is checked once, at the most steps, with the first level in that order.
- `verify` event: `{round, device, level, steps, error, ok}` (async: plus `job`); `weights_error` only when weights
  were compared (null when not finite); `first_bad_step` (0 = the probe step) only when a loss comparison failed.
- `verify_steps`, `quick_checks`, `verify_every`, `verify_tolerance`, `round_tolerance` may differ on resume.
- Tests: `.venv/bin/python -m pytest -q -p no:logging` (root); `npm test` and `npm run test:all` in `device/`.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; no model IDs in commits.

## Review Focus

1. A device whose `losses` list is shorter than its chunk's steps (a buggy or hostile client): the check fails at the
   first missing step, it doesn't raise → Task 1 `test_check_short_losses_fail_at_the_missing_step`.
2. A resumed run: every device gets a `join` check again in its first round after the resume → Task 3
   `test_resume_checks_every_device_again`.
3. A device that drops in its first round (no result) gets its join check in the first round it has a result →
   Task 3 `test_join_check_waits_for_a_result`.
4. Float16 runs whose round fits in `verify_steps`: weights are compared through `sim_change` and pass exactly →
   Task 1 `test_check_compares_float16_weights_through_the_change`.
5. In async mode, the periodic pick landing on a job that already got its join check: no second check of that job,
   and the pick doesn't move to another device → Task 4 `test_async_periodic_skips_a_join_checked_job`.

---

### Task 1: One check: `check()` in verify.py

**Files:**
- Modify: `host/coordinator/verify.py` (add `Check`, `check`; keep `rel_err`, `round_err`, `verdict`; `quick_check`,
  `full_check` and `_round` stay until Task 3 removes them)
- Test: `tests/host/test_verify.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class Check:
      steps: int                    # steps replayed, the probe step included
      error: float                  # loss error, max over the replayed steps (NaN if any is not finite)
      first_bad_step: int | None    # first step (0 = probe) whose loss error is above tolerance or not finite
      weights_error: float | None   # None when weights weren't compared; NaN when compared and not finite

  def check(ir: dict, weights: dict, probe_batch: dict, chunk_batch: dict, hyper: dict, probe_loss: float,
            losses: list[float], steps: int, tolerance: float, final_weights: dict | None = None,
            change: bool = False) -> Check
  ```
  `weights` holds the start params and the graph's consts (as `full_check` takes them). The batch size is the probe
  batch's row count; the round has `1 + n` steps with `n = chunk rows // batch`. M3 replays the probe, then the first
  `k = min(steps - 1, n)` chunk steps, continuing the probe's params and optimizer state (state starts empty, as
  `_round` does). The device's losses are `[probe_loss] + losses[:k]`; a missing one counts as NaN. Weights are
  compared only when `1 + n <= steps` and `final_weights` is given.

- [ ] **Step 1: Write the failing tests** in `tests/host/test_verify.py` (reuse its `setup` fixture, `_batch`, and
  `HYPER`; `dev(...)` below means: run M3 over probe 8 rows + chunk `rows` rows and return `(probe_loss, losses,
  final)`, a small helper in the test file):
  - `test_check_correct_losses_pass`: chunk 24 rows (3 steps), `steps=16` → `Check(steps=4, error=0.0,
    first_bad_step=None, weights_error=0.0)` with `final_weights=final`; with `final_weights=None`, `weights_error is
    None`.
  - `test_check_loss_off_at_step_k` parametrized `k in (0, 2)`: add `1e-3` to the device loss at step k (0 = the
    probe loss) → `first_bad_step == k` and `error > 1e-4`.
  - `test_check_weights_only_when_the_round_fits`: chunk 160 rows (20 steps), `steps=16` → `steps == 16`,
    `weights_error is None`; `steps=21` → `steps == 21`, `weights_error == 0.0`; `steps=21` with one final weight
    `+= 1.0` → `weights_error > 0.05` and `first_bad_step is None` (losses still match).
  - `test_check_steps_larger_than_the_round`: chunk 24 rows, `steps=100` → `steps == 4` (the whole round).
  - `test_check_non_finite_device_loss`: device `losses[1] = nan` → `verdict(c.error, 1e-4) == (None, False)` and
    `first_bad_step == 2`.
  - `test_check_short_losses_fail_at_the_missing_step` (Review Focus 1): chunk 24 rows, device `losses[:1]` →
    `first_bad_step == 2`, `verdict(c.error, 1e-4)[1] is False`, no exception.
  - `test_check_compares_float16_weights_through_the_change` (Review Focus 4): as
    `test_full_check_of_a_float16_change` (start = `start_weights(...)`, sent = start + `sim_change(trained, start)`),
    chunk 24 rows, `steps=16`, `change=True` → `weights_error == 0.0`; `change=False` → `0 < weights_error < 1e-3`.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -q -p no:logging tests/host/test_verify.py -k check_ -n 0`
Expected: FAIL, `ImportError: cannot import name 'check'`

- [ ] **Step 3: Implement `Check` and `check` in `host/coordinator/verify.py`**

Per-step loss errors in Python floats: `abs(g - r) / (1 + abs(r))`, NaN when either is not finite;
`first_bad_step` is the first index where `not err <= tolerance`. Weights: `round_err(final_weights, ref, weights)`
with `ref = {k: weights[k] + c for k, c in sim_change(ref, weights).items()}` when `change` (as `full_check` does).
Update the module docstring to describe the one check (losses always, weights when the round fits).

- [ ] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest -q -p no:logging tests/host/test_verify.py -n 0`
Expected: PASS (old and new tests)

- [ ] **Step 5: Commit**

```bash
git add host/coordinator/verify.py tests/host/test_verify.py
git commit -m "verify: one check, losses over the first steps, weights when the round fits"
```

### Task 2: Config: `verify_steps`, `quick_checks`, `verify_every` off by default

**Files:**
- Modify: `host/experiments/config.py` (`RunConfig`, `SECTIONS["rounds"]`, a `_check_verify` called from
  `check_config`)
- Modify: `host/coordinator/engine.py` (`RESUME_FREE`)
- Modify: every `configs/*.toml` that sets `verify_every` (12 files: `gpt-e2e`, `lenet5-lan`, `lenet5-lan-async`,
  `mnist-cnn-lan`, `mnist-lan`, `nanogpt-baby-lan`, `nanogpt-baby-lan-async`, `nanogpt-char-lan` (its comment runs
  over several lines), `spiral-e2e`, `spiral-e2e-async`, `spiral-e2e-f16`, `spiral-lan`)
- Test: `tests/host/test_verify.py`

**Interfaces:**
- Produces: `RunConfig.verify_steps: int = 16`, `RunConfig.quick_checks: bool = False`, `RunConfig.verify_every: int =
  0`; `RESUME_FREE = STOP_FIELDS | {"port", "verify_steps", "quick_checks", "verify_every", "verify_tolerance",
  "round_tolerance"}`.

- [ ] **Step 1: Write the failing tests**
  - `test_config_verify_keys` (rewrite): a TOML with `verify_steps = 8`, `quick_checks = true`, `verify_every = 0`,
    `verify_tolerance = 2e-4`, `round_tolerance = 0.1` loads those values; `RunConfig()` gives
    `(16, False, 0, 1e-4, 0.05)`.
  - `test_config_verify_values_refused`, parametrized over TOML lines, each a `ValueError` from `load_config`:
    `verify_steps = 1`, `verify_steps = 2.5`, `verify_steps = true`, `quick_checks = 1`, `verify_every = -1`,
    `verify_every = 1.5`.
  - `test_verify_settings_may_change_on_resume`: run 2 rounds (`checkpoint_every=1`), resume with all five changed
    (e.g. `verify_steps=4, quick_checks=True, verify_every=1, verify_tolerance=1e-3, round_tolerance=0.1`) → no
    error and the run continues to round 3.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -q -p no:logging tests/host -k "verify_keys or verify_values or change_on_resume" -n 0`
Expected: FAIL (unknown key `[rounds] verify_steps`; resume refused for the changed fields)

- [ ] **Step 3: Implement**

Fields and comments in `RunConfig` (`verify_every`: "M3 check of one device, rotating, every K rounds; 0 = off";
`verify_steps`: "steps each check replays (the probe, then the first job steps)"; `quick_checks`: "a 2-step check of
every device every round"). Type checks reject `bool` for `verify_steps` and `verify_every` (`type(v) is int`), and
anything but `bool` for `quick_checks`. In the 12 configs, delete the `verify_every` line and its comment, and reword
the two remaining comments to the new meaning:
`verify_tolerance = 1e-4 # each check: max |gpu - ref| / (1 + |ref|) over the replayed steps' losses` and
`round_tolerance = 0.05  # a check that replays a whole round also compares its weights: ||gpu - ref|| / ||ref - start||`.

- [ ] **Step 4: Run them, then the whole suite**

Run: `.venv/bin/python -m pytest -q -p no:logging`
Expected: PASS. If a test relied on the old default `verify_every = 10`, give that test `verify_every=10` explicitly.

- [ ] **Step 5: Commit**

```bash
git add host/experiments/config.py host/coordinator/engine.py configs tests/host
git commit -m "config: verify_steps, quick_checks; verify_every off by default; the five may change on resume"
```

### Task 3: The rules, and the sync engine queues every check

**Files:**
- Modify: `host/coordinator/verify.py` (add `pick_checks`)
- Modify: `host/coordinator/engine.py` (add `_queue_check`, `_log_check`; delete `_schedule_full_checks` and the
  inline quick check in `_round`; `_full_check`, `_log_verify` and the `quick_check`/`full_check` imports stay: the
  async engine still uses them until Task 4)
- Test: `tests/host/test_verify.py`, `tests/host/test_engine.py` (line 38's counts, `COSINE` and `DROP` tests),
  `tests/host/test_gpt_run.py`

**Interfaces:**
- Consumes: `check`, `Check` (Task 1); `cfg.verify_steps`, `cfg.quick_checks`, `cfg.verify_every` (Task 2).
- Produces:
  ```python
  def pick_checks(r: int, ids: list[str], new: set[str], every: int, quick: bool, steps: int) -> dict[str, tuple[str, int]]
  ```
  device -> `(level, steps)`. `ids`: the devices with a result this round; `new`: those of them not yet
  join-checked. Join: each of `new`. Periodic: when `every and r % every == 0`, `sorted(ids)[(r // every) % len(ids)]`,
  unless it is in `new` (then no periodic check that round). Quick: every device in `ids` when `quick`. Merged per
  device as Global Constraints say.
  ```python
  # on Coordinator
  def _queue_check(self, r: int, did: str, level: str, steps: int, hyper: dict, start: dict, probe: torch.Tensor,
                   chunk: torch.Tensor, probe_loss: float, losses: list[float], final: dict,
                   job: int | None = None) -> None
  ```
  Creates a task (added to `self._checks`, discarded when done) that runs `check(...)` through
  `offload(self._verifier, ...)` with `tolerance=cfg.verify_tolerance`, `change=self.half`, then logs the event
  (`job` included when not None). On an exception: `steps = min(steps, 1 + len(chunk) // batch)`, `error: null`,
  `ok: false`. `ok` is the loss verdict and, when weights were compared, the weights verdict too.

- [ ] **Step 1: Write the failing tests**
  - In `tests/host/test_verify.py`, `test_pick_checks` (pure; `ids=["a", "b"]`, `steps=16`):
    `pick_checks(1, ids, {"a", "b"}, 0, False, 16) == {"a": ("join", 16), "b": ("join", 16)}`;
    `pick_checks(2, ids, set(), 0, False, 16) == {}`;
    `pick_checks(2, ids, set(), 2, False, 16) == {"b": ("periodic", 16)}`;
    `pick_checks(4, ids, set(), 2, False, 16) == {"a": ("periodic", 16)}`;
    `pick_checks(2, ids, {"b"}, 2, False, 16) == {"b": ("join", 16)}` (the pick is new: no periodic);
    `pick_checks(3, ids, set(), 0, True, 16) == {"a": ("quick", 2), "b": ("quick", 2)}`;
    `pick_checks(2, ids, {"a"}, 2, True, 16) == {"a": ("join", 16), "b": ("periodic", 16)}`.
  - Engine tests in `tests/host/test_verify.py` (sim devices train with M3, so errors are exactly 0), rewriting the
    existing ones:
    - `test_defaults_check_each_device_once_on_join` (replaces `test_every_result_gets_a_quick_check`): `BASE` run →
      exactly two `verify` events, both `level == "join"`, round 1, `steps == min(16, 1 + job steps)`, `ok`.
    - `test_quick_checks_every_round`: `quick_checks=True` → per round, devices without a join check get `quick` with
      `steps == 2`; round 1 has only the two `join` checks.
    - `test_periodic_rotates`: as today with `verify_every=2, max_rounds=4` → `[(2, "b"), (4, "a")]`; off by default.
    - `test_join_check_once_per_device`: as today (device `c` joins in round 2), with `steps == min(16, 1 + job steps)`.
    - `test_wrong_gpu_is_flagged_not_dropped`: as today with only `join` events in round 1 (`{("join", "a", True),
      ("join", "b", False)}`); the bad device's event has `first_bad_step == 1` (its `losses[0]` is off). Rename the
      monkeypatch targets in the other tests from `full_check`/`quick_check` to `check` (`engine.check`).
    - `test_slow_check_does_not_hold_rounds`: `engine.check` sleeps 1 s → round 2's `round_start` and every `eval`
      come before the first `verify` event; `run_end` is last and both join events are logged.
    - `test_full_checks_use_the_round_tolerance` → `test_weights_use_the_round_tolerance`: `verify_steps=1000` (the
      round fits) and `engine.check` returning `Check(steps, 0.0, None, 0.03)` → `ok` with `round_tolerance` 0.05,
      not ok with 0.02, `weights_error == 0.03` in the event.
    - `test_crashing_check_is_logged_not_fatal`: `engine.check` raises → run completes, join events `(None, False)`.
    - `test_host_cpu_work_does_not_block_the_event_loop`: as today, slowing `engine.check` (with `quick_checks=True`)
      and `engine.evaluate`.
    - `test_force_stop_with_pending_check`: as today with `engine.check` slowed.
    - `test_join_check_waits_for_a_result` (Review Focus 3): device `b` drops in round 1's train phase
      (`drop_rounds={1}, drop_phase="train"`, on a `SimDevice` subclass with `alive = True` so it stays active, as
      `LiveSim` in `tests/host/test_async.py`) → `b`'s only `join` check is round 2.
    - `test_resume_checks_every_device_again` (Review Focus 2): run 2 rounds with `checkpoint_every=1`, resume to
      `max_rounds=3` → the resumed part logs one `join` per device, round 3.
  - `tests/host/test_engine.py` line 38: `"verify": 2` with the comment `# verify: 2 join`. The `COSINE` test asserts
    `{"join", "periodic"}`; the `DROP` config gains `quick_checks=True`. `tests/host/test_gpt_run.py`: its config gains
    `quick_checks=True` (it asserts all three levels).

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -q -p no:logging tests/host/test_verify.py tests/host/test_engine.py tests/host/test_gpt_run.py`
Expected: FAIL (`pick_checks` missing; quick checks still logged every round)

- [ ] **Step 3: Implement `pick_checks` and the engine changes**

In `_round`, after the results loop: `new = {d for d in final if d not in self._checked}`, `self._checked |= new`,
then for each pick, `_queue_check(r, did, level, steps, hyper[did], start, probe_idx[did], chunk_idx[did],
probes[did].loss, t.losses, final[did])` (keep each device's `t.losses` from the loop). The check's `hyper` is the
round's (`hyper[did]`, which already has the lr from `lr_at(cfg, r)` and the seed).

- [ ] **Step 4: Run them, then the whole suite**

Run: `.venv/bin/python -m pytest -q -p no:logging`
Expected: PASS (the async engine is untouched and still runs its old checks)

- [ ] **Step 5: Commit**

```bash
git add host/coordinator/verify.py host/coordinator/engine.py tests/host
git commit -m "engine: checks by rule (join, periodic, quick), all queued off the round"
```

### Task 4: The async engine uses the same rules per job

**Files:**
- Modify: `host/coordinator/async_engine.py` (`_Done` gains `probe_loss: float` and `joined: bool = False`; delete
  `_log_verify` and `_full`; the inline quick check in `_one_job`; the periodic pick in `_apply`)
- Modify: `host/coordinator/engine.py` (delete `_full_check`, `_log_verify` and the old imports) and
  `host/coordinator/verify.py` (delete `quick_check`, `full_check`, `_round`; their tests in `test_verify.py` go:
  `test_quick_check_*`, `test_full_check_*`; `check` covers them)
- Test: `tests/host/test_async.py`

**Interfaces:**
- Consumes: `pick_checks`, `Coordinator._queue_check` (Task 3).

- [ ] **Step 1: Write the failing tests** in `tests/host/test_async.py`:
  - `test_verification_per_job` (rewrite): with `A` (`verify_every=2`) and `max_rounds=4` → one `join` per device
    (each on that device's first job), 2 `periodic` (versions 2 and 4) unless a pick lands on a join-checked job, no
    `quick`; with `quick_checks=True` as well → a `quick` (2 steps) on every job that has no join check; every event
    has `job` and `ok`.
  - `test_async_periodic_skips_a_join_checked_job` (Review Focus 5): `buffer=2`, `verify_every=1`, `max_rounds=1` →
    the version-1 update holds both devices' first jobs, so the periodic pick is a join-checked job: `verify` events
    are exactly the two `join` ones.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -q -p no:logging tests/host/test_async.py`
Expected: FAIL

- [ ] **Step 3: Implement**

In `_one_job`, after the `result` event: `picks = pick_checks(j, [did], {did} - self._checked, 0,
cfg.quick_checks, cfg.verify_steps)`; mark `did` checked; queue the pick with `job=j`, `r=self.round` and the job's
`hyper`; set `d.joined` when the level is `join`. In `_apply`, after `_note`: `pick_checks(self.round, ids, {d.device
for d in done if d.joined}, kv, False, cfg.verify_steps)` with `ids = sorted({d.device for d in done})`; queue a
`periodic` pick on that device's first job in `done`. Quick and periodic are decided at different times in async mode
(result vs apply), so one job can get both; that is expected.

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/python -m pytest -q -p no:logging`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add host/coordinator/async_engine.py tests/host/test_async.py
git commit -m "async: the same check rules per job"
```

### Task 5: End-to-end tests and docs

**Files:**
- Modify: `device/e2e/e2e.test.js` (the four `verifies` blocks: lines ~120-124, ~203-206, ~228-230, ~255-257)
- Modify: `docs/assumptions.md` ("Live verification (M3)" ~130, "Live verification, build choices (5b)" ~476),
  `docs/issues.md` ("Live verification (M3 on the LAN)" ~100, the M7 entries on check cost ~75-90 and ~187),
  `docs/plans.md` (status checklist and the line at ~240)
- Test: `npm run test:all` in `device/`

- [ ] **Step 1: Update the e2e assertions** to the new defaults (the configs no longer set `verify_every`): spiral
  sync → no `quick` events, one `join` per device, all `ok` with `error < 1e-4`; GPT → `verifies.length === 2` and
  all ok; async → one `join` per device, all ok; float16 → `verifies.length === 2`, all ok. Keep the log lines.

- [ ] **Step 2: Run the device suites**

Run: `cd device && npm test && npm run test:all`
Expected: PASS (headless Chrome on this Mac)

- [ ] **Step 3: Docs**

`assumptions.md`: rewrite the three levels as the rules table (join always on with `verify_steps`, periodic opt-in,
quick opt-in), the loss-based check over the first H steps and why (the 2026-11-16 chaos finding), the event's new
fields, and "every check runs on the verify worker; none holds up a round". Mark it as decided by the user on
2026-11-16. `issues.md`: under "Live verification", the long-job failures are answered by checking only the first H
steps (keep the history in two lines, link the spec); in M7, the quick checks no longer run inline. `plans.md`: a
status line for verification on join.

- [ ] **Step 4: Commit**

```bash
git add device/e2e/e2e.test.js docs
git commit -m "verify on join: end-to-end tests and docs"
```

### Task 6: Measurement on the LAN (needs the PC)

**Files:**
- Modify: `docs/benchmarks.md` (a new section, "Verification on join (2026-11-..)")

- [ ] **Step 1: Run the series**, host on the Mac, the Mac training as a client with `node device/join.js <url>`, the
  PC joining from Chrome (ask the user to open the printed join URL on the PC; this step waits for them):

```bash
.venv/bin/python -m scripts.lan_series configs/nanogpt-baby-lan.toml --devices 2 --repeat 1 --seconds 180 \
  --variants sync "sync,model=nanogpt-char,batch_size=64,target_seconds=30,test_fraction=0.1,val_fraction=0.0,window_stride=0"
```

Expected: both runs end on time; every `verify` event is a `join` with `ok: true`.

- [ ] **Step 2: Read the numbers** from the run logs: every check's level, steps, error and `ok`; the join check's time
  (its `verify` event's `t` minus the device's round-1 `result` `t`); `nanogpt-char`'s median round time against
  55.1 s on 2026-11-16 (docs/benchmarks.md, "LAN A/B, Windows RTX 5080 + Mac M4").

- [ ] **Step 3: Write the section** in `docs/benchmarks.md` (command, table, what it shows) and commit:

```bash
git add docs/benchmarks.md
git commit -m "docs: verification on join on the LAN"
```
