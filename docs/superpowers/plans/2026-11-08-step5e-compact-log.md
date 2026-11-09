# Build step 5e: compact run log Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sample indices and per-step losses leave `events.jsonl` for binary files, and all log writing moves to a
background thread, so logging costs well under a millisecond per device on the host's event loop.

**Architecture:** `RunLog.event()` takes the lists as `samples=` / `losses=` keywords, appends their bytes to
`samples.bin` / `losses.bin` and puts pointers in the event; the JSON line and the bytes go to one writer thread
through a queue, in order. Module functions `load_samples` / `load_losses` read a list back from either format.
The engine passes tensors instead of `.tolist()`; replay and tests read through the loaders.

**Tech Stack:** Python 3.14 (`threading`, `queue`), torch, pytest.

**Spec:** `docs/assumptions.md` → "Compact run log (user confirmed 2026-11-08, build step 5e)"; `spec/protocol.md` →
"Dashboard" (events sent as they are).

## Global Constraints

- `samples.bin`: int32 little-endian; `losses.bin`: float32 little-endian; appended in order, never rewritten.
- `probe` / `job`: `n_samples`, `samples_at: [offset, count]` (offset in elements) instead of `samples`.
- `result`: `n_losses`, `first_loss`, `last_loss`, `losses_at: [offset, count]` instead of `losses`
  (`first_loss` / `last_loss` are `null` when there are no losses).
- A list's bytes are queued before the event line that points at them; one writer thread writes in queue order.
- The JSON line is built on the caller's thread (`allow_nan=False` still raises there); listeners get the event at once.
- `close()` waits for everything queued; a writer error is raised on the next `event()`, `flush()` or `close()`.
- Checkpoints stay synchronous. Pool and checkpoint formats unchanged.
- Replay and the loaders still read old logs that have `samples` / `losses` lists.

## Review Focus

1. A resumed run (`RunLog(..., run_dir=...)`) appends to existing binary files: offsets continue from the files'
   current sizes, not from 0. (Task 1 test.)
2. `Server.attach` reads `events.jsonl` to build the history: events still queued would be in neither the file nor the
   listener stream. It must `flush()` the log first. (Task 2 test.)
3. Events logged after `close()` are ignored, as today (devices disconnecting after the run). (Task 1 test.)
4. A writer error (disk full) must not vanish in the thread. (Task 1 test.)
5. An event with an empty list (a result with 0 losses) works, with `first_loss` / `last_loss` null. (Task 1 test.)

---

### Task 1: RunLog writes lists to binary files from a background thread

**Files:**
- Modify: `host/experiments/runlog.py`
- Test: `tests/host/test_runlog.py` (new), `tests/host/test_experiments.py` (the existing RunLog test reads the file
  after `log.flush()`)

**Interfaces:**
- Produces:
  - `RunLog.event(kind: str, *, samples: torch.Tensor | list[int] | None = None, losses: list[float] | None = None, **fields) -> None`
  - `RunLog.flush() -> None`: returns once everything queued so far is written.
  - `load_samples(run_dir: Path, event: dict) -> list[int]`, `load_losses(run_dir: Path, event: dict) -> list[float]`:
    from `samples_at` / `losses_at` in the binary file, or the event's own list in an old log.

- [ ] **Step 1: Write the failing tests** in `tests/host/test_runlog.py` (config from `configs/spiral-sim.toml`):
  - `test_lists_go_to_binary_files`: `log.event("job", device="a", samples=torch.tensor([5, 1, 9]), steps=1)` and
    `log.event("result", device="a", losses=[0.5, 0.25], seconds=1.0)`, then `log.close()`. The job line has
    `n_samples == 3`, `samples_at == [0, 3]`, no `samples`; the result line has `n_losses == 2`, `first_loss == 0.5`,
    `last_loss == 0.25`, `losses_at == [0, 2]`, no `losses`. `load_samples(log.dir, job) == [5, 1, 9]`,
    `load_losses(log.dir, result) == [0.5, 0.25]`; `samples.bin` is 12 bytes.
  - `test_offsets_continue_across_events_and_a_reopened_run`: two jobs (3 then 2 samples) → `samples_at` `[0, 3]`,
    `[3, 2]`; close; `RunLog(tmp, cfg, run_dir=log.dir)` logs a job with 4 samples → `[5, 4]`; all three load back.
  - `test_old_logs_still_load`: `load_samples(dir, {"event": "job", "samples": [1, 2]}) == [1, 2]`; same for losses.
  - `test_empty_losses`: `losses=[]` → `n_losses 0`, `first_loss`/`last_loss` `None`, `losses_at == [0, 0]`, loads `[]`.
  - `test_event_does_not_wait_for_the_disk`: replace the writer's write function with one that sleeps 0.3 s per item
    (monkeypatch `RunLog._write`); 5 `event()` calls return in under 0.1 s total; `close()` then takes ≥ 1 s and the file
    has all 5 lines in order.
  - `test_listeners_get_the_compact_event_at_once`: a listener sees `samples_at` before `flush()`.
  - `test_nan_still_raises_where_it_is_logged`: `log.event("eval", loss=float("nan"))` raises `ValueError`.
  - `test_write_error_is_raised`: make `_write` raise `OSError("disk full")`; after one `event()`, the next `event()`
    (or `close()`) raises `OSError`.
  - `test_events_after_close_are_ignored`: `close()` then `event(...)` does nothing and doesn't raise.
- [ ] **Step 2: Run** — `python -m pytest -q -p no:logging tests/host/test_runlog.py`. Expected: FAIL (`load_samples`
  missing).
- [ ] **Step 3: Implement.** Offsets are counted on the caller's thread (starting from the files' sizes ÷ 4 when the
  run folder is reopened). Bytes: `torch.as_tensor(samples, dtype=torch.int32).numpy().astype("<i4").tobytes()`,
  losses `"<f4"`. Queue items `(file, bytes)`; the event line's item comes after its list items. The writer thread
  (daemon, started in `__init__`) writes each item and flushes the events file after each line; it stores the first
  exception and stops. `flush()` uses `queue.join()`. `close()` flushes, stops the thread, closes the files, and
  raises a stored error. Update the module docstring.
- [ ] **Step 4: Run** — same command, then `python -m pytest -q -p no:logging tests/host/test_experiments.py`.
  Expected: PASS (after adding `log.flush()` before the existing test reads `events.jsonl`).
- [ ] **Step 5: Commit** — `git commit -m "feat(runlog): lists to binary files, writes on a background thread"`

### Task 2: engine, server and replay use it; tests and docs

**Files:**
- Modify: `host/coordinator/engine.py` (`probe` / `job` / `result` events), `host/coordinator/server.py` (`attach`
  flushes before reading the history), `host/experiments/replay.py`
- Modify tests: `tests/host/test_engine.py`, `tests/host/test_server.py` (read samples through `load_samples`),
  `tests/host/test_live.py` if it reads samples
- Test: `tests/host/test_runlog.py` (append)
- Modify docs: `docs/plans.md` checklist, `docs/issues.md` (scaling entry: logging fixed), `CLAUDE.md` phase line

**Interfaces:**
- Consumes: Task 1's `RunLog.event(..., samples=, losses=)`, `flush()`, `load_samples`, `load_losses`.

- [ ] **Step 1: Write the failing tests** (append to `tests/host/test_runlog.py`):
  - `test_engine_log_is_compact_and_replays`: `Coordinator(BASE, devices(), tmp)` (from `test_engine`) runs; no line
    in `events.jsonl` has `samples` or `losses`; every `probe`/`job` has `samples_at`, every `result` has
    `losses_at`; `replay(s.run_dir)` equals the final weights exactly (as `test_engine`'s replay test does today).
  - `test_replay_reads_an_old_style_log`: after that run, rewrite `events.jsonl` with each `samples_at` / `losses_at`
    expanded into `samples` / `losses` lists (via the loaders), delete the `.bin` files; `replay` still equals the
    final weights.
  - `test_attach_history_includes_queued_events`: build a `Coordinator(NET, [], root, wait_for_devices=True)`, log an
    event with `_write` slowed (monkeypatch, 0.2 s per item), then `Server(c)`: its `history` contains that event.
- [ ] **Step 2: Run** — `python -m pytest -q -p no:logging tests/host/test_runlog.py`. Expected: the three new tests FAIL.
- [ ] **Step 3: Implement.** Engine: `samples=probe_idx[did]` / `samples=chunk_idx[did]` (tensors) and
  `losses=t.losses`. `Server.attach`: `coordinator.log.flush()` before reading `events.jsonl`. Replay: indices via
  `load_samples(run_dir, e)`. Existing tests that read `e["samples"]` use `load_samples(s.run_dir, e)`.
- [ ] **Step 4: Run** — `python -m pytest -q -p no:logging` at the root and `npm test` in `device/`. Expected: all
  pass. Then re-run the host benchmark (scratchpad `bench.py`, with the job event logged through `RunLog.event`) and
  check that logging a 23k-step job costs under 1 ms on the caller.
- [ ] **Step 5: Docs.** `docs/plans.md` checklist: `- [x] Build step 5e: compact run log (sample indices and losses
  in binary files, written by a background thread).` `docs/issues.md`: mark the logging cost in the scaling entry as
  fixed by 5e. `CLAUDE.md`: add "the compact run log (5e)" to the "Also done" line.
- [ ] **Step 6: Commit** — `git commit -m "feat(log): engine logs compact events; replay and history read the binary lists"`
