# Streaming DiLoCo, stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A third engine, `mode = "streaming"`, on simulated devices, and the experiment that says whether the RTX 5080
and the M4 together, streaming, beat the RTX 5080 alone.

**Architecture:** `StreamingCoordinator(Coordinator)` runs one loop per device (job after job, as async mode does) and
closes rounds in order on a fixed clock: round r averages only weight group `r mod F` and sends it back to every device,
which blends it into its own weights (α) without stopping. Simulated devices gain a step-by-step job that keeps weights
and AdamW state between jobs and applies merges as they arrive on the virtual clock. `compare` gets the mode and a
time-to-loss reading.

**Tech Stack:** Python 3.14, torch, asyncio (virtual clock: `host/coordinator/simclock.py`), pytest + pytest-xdist.

**Spec:** `docs/superpowers/specs/2026-11-17-streaming-diloco-design.md` (bar changed 2026-12-25: beat the RTX alone).

## Global Constraints

- `spec/protocol.md`, `device/` and real-device runs are unchanged. `host.serve` and `scripts.lan_series` refuse
  `mode = "streaming"` with a message that it runs on simulated devices only for now; `replay` refuses it too.
- Sync and async runs are unchanged, bit for bit: every existing test passes unchanged.
- Nothing below float16: float16 runs send the group as float16 and the change as scaled float16, as today.
- A streaming run on the virtual clock is repeatable: the same seed gives the same event log (apart from each event's
  wall-clock `t`).
- Work on branch `streaming-diloco`, never on `main`. Commit messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Nothing is pushed.
- Tests: `python -m pytest -q -p no:logging` at the root. The new tests live in `tests/host/test_streaming.py`.

## Decisions this plan makes (the spec leaves them open)

- **Round numbers start at 1**, as in sync mode. With `r0` the round the run starts from (0, or the checkpoint's round
  on resume) and `T0` the virtual time of the first job: round r runs from `T0 + (r - r0 - 1) × target_seconds`
  (its start) to `T0 + (r - r0) × target_seconds` (its due end). The spec's 0-based formulas say the same.
- **Every job, not only a join, goes to the earliest round after the device's last one whose due end is at least
  half of `target_seconds` away** (and no later than `max_rounds`). A device that falls behind skips a round instead of
  getting jobs too short to measure.
- **Stop** (dashboard or `stop()`) ends the run after the next round closes. **Below `min_devices`** the run ends with
  `no_devices`, as in-process sync runs do; waiting for devices needs real ones (stage 2), so the engine refuses
  `wait_for_devices=True`.
- `round_start` is logged when the first job of that round is issued. `merge` is a plain (not awaited) call on the
  simulated device. `compare` reads simulated times through a run-log listener, so no log format changes.

## Review Focus

1. **A merge that arrives while a job is cut off** must still be applied, at the device's next step. Expected: the
   inbox survives the cancellation (Task 3 test `test_merge_survives_a_cut_off_job`).
2. **A job that overruns its round by more than half a target** must not get a zero or negative time budget. Expected:
   the device skips to a later round and its next job ends within a step of that round's due end (Task 5
   `test_late_device_skips_a_round`).
3. **The run ends while jobs run and merges are in flight.** Expected: the cancelled jobs' samples are back in the pool
   before the final checkpoint, so a resume serves them again (Task 5 `test_end_gives_back_running_jobs_samples`).
4. **FedOpt over one group** must leave the momentum of the other groups' tensors alone. Expected: after a `fedopt`
   nesterov round of group 0, group 1's server state is unchanged (Task 4 `test_fedopt_steps_only_the_group`).
5. **Float16:** the host adds a device's change to its float32 master, never to the rounded values the device holds;
   the merge sent is the master rounded through float16. Expected: Task 5 `test_float16_streaming_round`.

---

### Task 1: Config: `mode = "streaming"`, `fragments`, `merge_alpha`

**Files:**
- Modify: `host/experiments/config.py`
- Test: `tests/host/test_streaming.py` (new)

**Interfaces:**
- Produces: `RunConfig.fragments: int | None = None`, `RunConfig.merge_alpha: float | None = None` (both in
  `SECTIONS["rounds"]`); `streaming_settings(cfg: RunConfig) -> tuple[int, float]`, the run's (F, α) with defaults
  (2, 0.5).

- [ ] **Step 1: Write the failing tests**

```python
def test_streaming_config(tmp_path):
    cfg = load_config(_write(tmp_path, '[rounds]\nmode = "streaming"\nfragments = 4\nmerge_alpha = 0\n'))
    assert (cfg.mode, cfg.fragments, cfg.merge_alpha) == ("streaming", 4, 0)
    assert streaming_settings(cfg) == (4, 0.0)
    assert streaming_settings(RunConfig(mode="streaming")) == (2, 0.5)


@pytest.mark.parametrize("rounds, match", [
    ('fragments = 2', "fragments applies to"),            # sync
    ('merge_alpha = 0.5', "merge_alpha applies to"),
    ('mode = "streaming"\nfragments = 0', "fragments must be"),
    ('mode = "streaming"\nfragments = 1.5', "fragments must be"),
    ('mode = "streaming"\nmerge_alpha = 1', "merge_alpha must be"),
    ('mode = "streaming"\nmerge_alpha = -0.1', "merge_alpha must be"),
    ('mode = "streaming"\nverify_every = 2', "verify_every"),
    ('mode = "streaming"\nquick_checks = true', "quick_checks"),
    ('mode = "streaming"\nbuffer = 2', "buffer"),
])
def test_streaming_config_errors(tmp_path, rounds, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, f"[rounds]\n{rounds}\n"))
```

Plus: `mode = "streaming"` with `[train] lr_schedule = "cosine"` raises `needs mode = "sync"` (the existing rule).

- [ ] **Step 2: Run them; expect FAIL** (`unknown mode 'streaming'`, `unknown key [rounds] fragments`).
- [ ] **Step 3: Implement** in `_check_mode`: accept `"streaming"`; the errors above, worded `fragments applies to mode =
  "streaming" only`, `fragments must be an integer >= 1, not ...`, `merge_alpha must be a number, 0 <= merge_alpha < 1,
  not ...` (a bool is not a number), `verify_every needs mode = "sync" or "async" (streaming checks each device when it
  joins only)`, the same for `quick_checks`. The unknown-mode message lists all three modes.
- [ ] **Step 4: Run `python -m pytest -q -p no:logging tests/host/test_streaming.py tests/host/test_async.py
  tests/host/test_experiments.py`; expect PASS.**
- [ ] **Step 5: Commit** `config: mode = "streaming", fragments and merge_alpha`.

### Task 2: Weight groups

**Files:**
- Create: `host/coordinator/groups.py`
- Test: `tests/host/test_streaming.py`

**Interfaces:**
- Produces: `groups(weights: dict[str, torch.Tensor], f: int) -> list[list[str]]`: walk `weights` in order, each name to
  the group with the fewest values so far (ties: lowest index). Raises `ValueError` when `f < 1` or `f > len(weights)`
  (message names both numbers). Consts are never passed in (callers pass params only).

- [ ] **Step 1: Write the failing tests**

```python
def test_groups_of_baby_gpt():
    w = build_run(load_config(CONFIGS / "nanogpt-baby-lan.toml")).weights
    size = lambda names: sum(w[n].numel() for n in names)
    assert [size(g) for g in groups(w, 2)] == [402_048, 402_048]
    assert [size(g) for g in groups(w, 4)] == [221_568, 188_544, 180_608, 213_376]
    assert sorted(n for g in groups(w, 4) for n in g) == sorted(w)  # each tensor in exactly one group
    assert groups(w, 4) == groups(w, 4) and groups(w, 1) == [list(w)]
    with pytest.raises(ValueError, match="28"):
        groups(w, 28)
```

- [ ] **Step 2: Run; expect FAIL** (no module `host.coordinator.groups`).
- [ ] **Step 3: Implement `groups`.**
- [ ] **Step 4: Run; expect PASS.**
- [ ] **Step 5: Commit** `streaming: weight groups of about equal size`.

### Task 3: Simulated device: streaming jobs and merges

**Files:**
- Modify: `host/coordinator/sim.py`
- Test: `tests/host/test_streaming.py`

**Interfaces:**
- Consumes: `SimDevice.probe` as today (it sets the device's weights, AdamW state and start weights).
- Produces:
  - `TrainResult.merges: list[dict] | None = None`: each merge applied during the job,
    `{"round": r, "step": i, "t": virtual time applied}` (`step` 0 = before the job's first step).
  - `SimDevice.merge_delay_s: float = 0.0`: simulated seconds from `merge()` to the merge being usable.
  - `SimDevice.merge(rnd: int, tensors: dict[str, torch.Tensor], alpha: float) -> None`: queue it, usable from
    `loop.time() + merge_delay_s`.
  - `async SimDevice.stream(rnd: int, chunk: dict, hyper: dict, group: list[str], change: bool = False) -> TrainResult`:
    `_maybe_drop(rnd, "train")`, then for each batch of the chunk: apply every usable queued merge, in round order
    (`local = α·local + (1 − α)·global` on that merge's tensors, the device's reference for them becomes `global`,
    optimizer state untouched), run one M3 step continuing the device's weights and state, and with `wait` sleep
    `per_sample_s × batch` (the device's first job also sleeps `fixed_s` once before its first step; later jobs have no
    fixed cost). Merges queued during the device's first job are applied from its second job's first step on. Returns
    `weights` = reference + change for the group's tensors only, `change` = local − reference for the group (through
    `sim_change` when `change=True`, else None), `samples` (probe rows + chunk rows on the first job, chunk rows
    after), `seconds` (the simulated time it slept), `gpu_ms = seconds × 1000`, `merges`. Weights and state stay on the
    device; a cancelled job keeps the steps it finished and its queued merges.

- [ ] **Step 1: Write the failing tests** (the `tiny_model` fixture and `BASE` from `tests/host/test_gpt_run.py`:
  AdamW, so kept optimizer state shows; run each under `run_virtual`):
  - `test_two_streaming_jobs_equal_one_long_run`: probe + `stream` of n batches + `stream` of n batches equals M3's
    `run_chunk` of the probe batch then all 2n batches in one call with one state dict (weights `torch.equal`).
  - `test_merge_blends_only_its_group`: after a merge with α = 0.5 queued before a job, the first step starts from
    `0.5·local + 0.5·global` on the merge's tensors and the others unchanged; the AdamW state tensors equal a copy
    taken before; the reported merge is `{"round": r, "step": 0, ...}`.
  - `test_merge_arrives_mid_job`: with `merge_delay_s` = 3 steps' time, a merge queued at a job's start is reported at
    step 3.
  - `test_change_covers_the_group_since_its_reference`: the returned change has exactly the group's names and equals
    local − (the last merged global, or the probe's start) for each; with `change=True` it equals `sim_change` of the
    same.
  - `test_first_job_holds_merges`: a merge queued during the first job is not applied in it; the second job reports it
    at step 0.
  - `test_merge_survives_a_cut_off_job` (Review Focus 1): cancel a job with `asyncio.wait_for` mid-way after a merge was
    queued for a later time; the next job applies it.
- [ ] **Step 2: Run; expect FAIL** (`SimDevice` has no `stream`).
- [ ] **Step 3: Implement** (one `run_chunk` call per batch, reusing `self._state`).
- [ ] **Step 4: Run `tests/host/test_streaming.py` and `tests/host/test_engine.py tests/host/test_async.py`; expect PASS
  (sync and async use `probe`/`train`, which do not change).**
- [ ] **Step 5: Commit** `sim: streaming jobs that keep weights and optimizer state, and merges`.

### Task 4: Streaming engine: rounds, group averaging, no waiting, stopping

**Files:**
- Create: `host/coordinator/streaming_engine.py`
- Modify: `host/coordinator/async_engine.py` (`make_coordinator` picks `StreamingCoordinator` for streaming)
- Test: `tests/host/test_streaming.py`

**Interfaces:**
- Consumes: `groups` (Task 2), `SimDevice.stream`/`merge`/`TrainResult.merges` (Task 3), `streaming_settings`
  (Task 1); from `Coordinator`: setup, `_start`, `_batch`, `_evaluate`, `_note`, `_target_reached`, `_checkpoint`,
  `_request_checks(n, works, periodic=False)`, `hyper_for`, `Work`, the log.
- Produces: `StreamingCoordinator(Coordinator)` with the constructor signature of `Coordinator`. It raises
  `ValueError` for `wait_for_devices=True` and for F above the number of weight tensors (from `groups`).
- Behaviour (decided in the spec and above):
  - Per device, a loop: first job = `probe` with the global model (`self._start()`, remembered as the device's
    download, with `self.round` at that time) then `stream`; later jobs `stream` only. Each job takes its samples from
    the pool when issued (`job` event: `round, device, samples, steps`) and is sized to end at its round's due end:
    `chunk_rows(0.0, last_s / last_rows, time_left, b, last)` from `last_chunk`, or after the probe
    `first_round(b, p.gpu_ms, time_left, p.seconds)` as `_rows_for` does.
  - The group of round r is `groups(...)[r % F]`. `result` events carry `round, device, group, samples_trained, losses,
    seconds, gpu_ms`; each reported merge is logged as `merge {round, group, device, step, delay_s}` (`delay_s`: from
    the last `result` of that round to the device applying it).
  - Rounds close in order. Round r closes once its due end has passed, every job issued for it has reported (result,
    drop or cut-off) and round r − 1 has closed. Closing: the group's master values become the strategy's combine of
    `{k: self.weights[k] for k in group}` over that round's results (each `master + change`, or the group weights in
    float32 runs), weighted by samples; `self.round = r`; evaluate, `eval`, `_note`, targets and patience read at once
    (not one round late); checkpoint when due; then `merge(r, group values, α)` to every active device whose download
    was before round r (float16 runs: the values through `start_weights`). A round with no result changes nothing
    and sends nothing.
  - The join check: the device's first job only, `Work(r, did, download, probe_idx, chunk_idx, p.loss, losses, None)`.
  - `run_start` and `run_end` carry `mode="streaming", fragments=F, merge_alpha=α`.

- [ ] **Step 1: Write the failing tests** (spiral, `RunConfig(mode="streaming", target_seconds=0.3, timing_override=False,
  min_devices=2, max_rounds=6, checkpoint_every=2)`, two `SimDevice`s with `wait=True` and different speeds, run with
  `run_virtual`; helpers `run`/`of` as in `tests/host/test_async.py`):
  - `test_make_coordinator_picks_streaming`.
  - `test_round_changes_only_its_group`: from each checkpoint pair (rounds r − 1 and r, `checkpoint_every=1`) the
    tensors outside group `r % F` are bit-identical.
  - `test_one_device_f1_global_equals_its_upload`: one device, `min_devices=1`, F = 1, float32: after each round the
    checkpoint equals the weights in that round's result.
  - `test_average_is_weighted_by_samples`: with F = 1, fedavg, round 1's global = the two results weighted by
    `samples_trained`.
  - `test_no_waiting`: each device's job r + 1 is issued at the virtual time its job r reported, also with
    `merge_delay_s` longer than a round (record times with a log listener on `loop.time()`).
  - `test_jobs_follow_the_round_clock`: every job's end is within one step's time of its round's due end, for the fast
    and the slow device; a job that ends late by less than half a target is followed by a shorter job for the next
    round.
  - `test_fedopt_steps_only_the_group` (Review Focus 4): `strategy="fedopt", server_optimizer="nesterov"`, F = 2.
    Round 1 syncs group 1 and round 2 group 0, so the momentum of group 1's tensors after round 2 (the optimizer state
    in round 2's checkpoint) equals its value after round 1.
  - `test_stopping_rules`: `max_rounds` ends at that round; `target_loss` and `patience` stop on the global model at the
    round that met them; `best.json` is the best round's.
  - `test_join_check_only`: exactly one `verify` per device, `level == "join"`, on its first job, passing; none later.
- [ ] **Step 2: Run; expect FAIL** (`host.coordinator.streaming_engine` missing).
- [ ] **Step 3: Implement `StreamingCoordinator`.**
- [ ] **Step 4: Run the whole suite; expect PASS, existing tests unchanged.**
- [ ] **Step 5: Commit** `streaming: the engine (rounds on a clock, one group averaged per round, devices never wait)`.

### Task 5: Streaming engine: drops, cut-off, joins, resume, float16, repeatability

**Files:**
- Modify: `host/coordinator/streaming_engine.py`
- Test: `tests/host/test_streaming.py`

**Interfaces:**
- Consumes: Task 4's engine.
- Produces, in the same engine:
  - **Cut-off:** a job still running `deadline_factor × target_seconds` after its round's start is cancelled
    (`dropped`, reason `deadline`, phase `train`, its samples back to the pool); the round is averaged without it; the
    device keeps what it trained, gets its next job by the rule above and still gets merges.
  - **Drop** (`DeviceDropped`): `dropped` with phase `probe` or `train`, samples back; a device that is not `alive`
    leaves `active` and its loop ends; the others carry on. Fewer than `min_devices` left: the run ends with
    `no_devices` at the next round close.
  - **Join mid-run** (`join()`): a loop starts for it: full download, probe, one join check, merges held during its
    first job.
  - **End** (max rounds, target, patience, stop, no devices): no new jobs; running jobs are cancelled and their
    samples given back before the final checkpoint (`_pool_state` counts in-flight samples, as async mode does).
  - **Resume:** `resume_from` continues the round numbering; every device starts from the global model (a new first
    job, probe and join check). `fragments`, `merge_alpha` and `mode` must match (already: they are not in
    `RESUME_FREE`).

- [ ] **Step 1: Write the failing tests:**
  - `test_cut_off_device_keeps_training`: a device whose `stalls` stalls one job past the cut-off: `dropped` reason
    `deadline` for that round, the round averaged from the other device, and the stalled device has results in later
    rounds.
  - `test_late_device_skips_a_round` (Review Focus 2): a job that ends more than half a target after its round's due
    end: the device's next job is for a later round and ends within a step of that round's due end.
  - `test_drop_and_no_devices`: `drop_rounds={2}`, not alive: the other device carries on; with `min_devices=2` the run
    ends `no_devices`.
  - `test_join_mid_run`: a third device joined at virtual time ~1.5 rounds: one probe, one join check, a merge for a
    round closed during its first job reported at step 0 of its second job.
  - `test_end_gives_back_running_jobs_samples` (Review Focus 3): stop mid-run; the final checkpoint's pool serves the
    cancelled jobs' samples first (as `tests/host/test_async.py`'s pool tests read it).
  - `test_resume_continues_rounds`: resume after round 3 of 6: rounds 4-6 logged, each device probed again and checked
    once more (`join`).
  - `test_float16_streaming_round` (Review Focus 5): `weights="float16"`: the master after round 1 = master before +
    the sample-weighted mean of the decoded changes (`sim_change`), and the merge each device got equals
    `start_weights` of the new master's group.
  - `test_same_seed_same_log`: two runs with the same seed: the event lists equal once each event's `t` is removed.
- [ ] **Step 2: Run; expect FAIL on the behaviours Task 4 left out.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the whole suite; expect PASS.**
- [ ] **Step 5: Commit** `streaming: cut-off, drops, joins, resume and float16`.

### Task 6: `compare` gets streaming and time to a loss; the real-device tools refuse it

**Files:**
- Modify: `host/experiments/compare.py`, `host/serve.py`, `scripts/lan_series.py`, `host/experiments/replay.py`
- Test: `tests/host/test_compare.py`, `tests/host/test_streaming.py`

**Interfaces:**
- Consumes: Task 4-5's engine via `make_coordinator`.
- Produces:
  - `compare_modes(..., modes=("sync", "async"), merge_delay: float = 1.0, seconds_to: float | None = None)`: a
    `streaming` mode (the config's `fragments`/`merge_alpha`); `merge_delay` sets each `SimDevice.merge_delay_s`.
    Every row gains `seconds_to` and `rows_to` when `seconds_to` is given: the simulated seconds from the run's start,
    and the rows trained, when the validation loss (test loss without a validation set) first reaches that value,
    interpolated linearly between the two evaluations around the crossing; None when never reached. Times come from a
    listener on `c.log.listeners` that records `loop.time()` for each `eval` and `result` event.
  - `crossing(evals: list[tuple[float, float, int]], target: float) -> tuple[float, float] | None`: from
    (seconds, loss, rows so far) per evaluation, in order, the (seconds, rows) where the loss first reaches `target`.
  - CLI: `--modes` takes any of `sync,async,streaming`; `--fragments N`, `--merge-alpha A`, `--merge-delay S`,
    `--seconds-to LOSS`; the table prints `secs to` and `rows to` columns when `--seconds-to` is given.
  - `host.serve`, `lan_series` and `replay` raise or exit with `mode = "streaming" runs on simulated devices only for
    now (python -m host.experiments.compare)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_compare_streaming_row` in `test_compare.py`: `modes=("sync", "streaming")` gives two rows with
    `mode` sync and streaming, both with `rows > 0`.
  - `test_merge_delay_reaches_the_devices`: with `merge_delay=5.0` the `merge` events' `delay_s` are all >= 5.
  - `test_crossing_on_a_known_curve`: `crossing([(10, 1.6, 100), (20, 1.4, 200)], 1.45) == (17.5, 175.0)`; a first
    evaluation already at or below the target gives its own point; never reached gives None.
  - `test_real_device_tools_refuse_streaming`: `serve(...)` raises, `lan_series` variant parsing raises, `replay` of a
    streaming run folder raises, each with `simulated devices only`.
- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the whole suite; expect PASS.**
- [ ] **Step 5: Commit** `compare: streaming mode and time to a loss; serve, lan_series and replay refuse it`.

### Task 7: Docs

**Files:** `docs/plans.md` (status checklist, M7), `docs/assumptions.md` (Decided: the barrier, the group rule, α on
merge, the bar of 2026-12-25; Assumed: this plan's "Decisions" section), `docs/issues.md` (risks: the global model lags
the devices by up to F rounds; a resume loses device state; only the join check runs), `docs/future.md` (the Streaming
DiLoCo entry: stage 1 built; streaming without a barrier), `CLAUDE.md` (one line: `mode = "streaming"`, simulated only).

- [ ] **Step 1: Write them; keep IP addresses, network names and the Mac's SSH host out.**
- [ ] **Step 2: Commit** `docs: streaming mode, stage 1`.

### Task 8: The experiment

**Files:** `docs/benchmarks.md` (new section "Streaming DiLoCo on simulated devices"); run folders under
`runs/streaming/` (not committed).

- [ ] **Step 1: Measure the cost.** One sync run of arm 0 for 2 rounds; read the seconds per M3 step on this machine
  and work out the whole experiment's time. Run as many arms side by side as leaves the machine responsive (half the
  cores at most); tell the user the estimate before Step 3.
- [ ] **Step 2: Arms 0 and 1, seeds 0, 1, 2.** For each:
  `python -m host.experiments.compare configs/nanogpt-baby-lan.toml --modes sync --seed S --max-rounds 24
  --set patience=0 --seconds-to 1.45 --runs runs/streaming/armN` with `--devices rtx5080 --set min_devices=1` (arm 0)
  or `--devices rtx5080,m4` (arm 1).
  **Gate (stop and ask the user):** any seed of arm 0 never reaches 1.45, or arm 1's median time to 1.45 is shorter than
  arm 0's (the LAN showed the opposite).
- [ ] **Step 3: Arms 2-8, seeds 0, 1, 2,** `--modes streaming --devices rtx5080,m4 --set patience=0 --seconds-to 1.45`
  with, per arm: 2 `--fragments 1 --merge-alpha 0.5 --merge-delay 1`; 3 `--fragments 2`; 4 `--fragments 4`;
  5 `--fragments 2 --target-seconds 7.5 --max-rounds 48`; 6 `--fragments 4 --target-seconds 3.75 --max-rounds 96`;
  7 `--fragments 4 --merge-delay 7.5`; 8 `--fragments 4 --merge-alpha 0` (α 0.5 and a 1 s delay unless named; 24
  rounds unless named).
- [ ] **Step 4: Write up** in `docs/benchmarks.md`: per arm the medians of time to 1.45, rows to 1.45, best validation
  loss, validation loss after 120, 240 and 360 s (from each run's `eval` events and the recorded times), values synced
  per round; then the bar's verdict: an arm of 3-6 passes when its median time to 1.45 is at least 10% below arm 0's
  and its median best validation loss is no higher than arm 0's. Name the passing arm with the fewest bytes per
  second, or record that none passed and move the idea back to `docs/future.md` with what was learned.
- [ ] **Step 5: Commit** `docs: streaming DiLoCo on simulated devices, against the RTX alone`.
