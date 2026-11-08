# Build Step 5c: Restart From the Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The host stays up between runs. The dashboard can start a **New run** (any time) or **Continue** the finished run for N more rounds, and the connected devices take part without being reopened.

**Architecture:**
- **Engine:** `Coordinator` exposes the round of its latest checkpoint. A cancelled (force-stopped) run still announces `done`.
- **Server:** stops being tied to one run. `Server.attach(c)` switches it to a new coordinator: the log listeners, the history, a fresh object store, connected devices re-joined, and a fresh `snapshot` to every dashboard. Dashboard `new_run` / `continue` messages set the next run, and `Server.wait_next_run()` hands it over.
- **Run loop:** a new `host/coordinator/runs.py` loops "run → wait for the next command → build the next coordinator → attach". `host/serve.py` calls it, so it can be tested without TLS.
- **Device:** a device keeps its connection after `done`, and stops reconnecting only if the host then closes it. The headless client exits on a closed connection, not on `done`.
- **Dashboard:** New run and Continue buttons, plus a rounds box, next to Stop.

**Tech Stack:** Python 3.14, aiohttp, asyncio (`Task.cancelling()`), plain ES modules, Node 20 `node:test`, playwright-core 1.64.1 with installed Chrome.

**Spec:**
- [spec/protocol.md](../../../spec/protocol.md), "Run state" and "Dashboard" (committed in c9e6ede).
- [docs/assumptions.md](../../assumptions.md), "Run lifecycle (M7)" → "Restart from the dashboard" (Decided 2026-11-08).

## Global Constraints

- **Messages (spec):** `{"type": "new_run"}`; `{"type": "continue", "rounds": N}`, where N is an int from 1 to 100000 (not a bool). A fresh `snapshot` is sent to every dashboard when a run starts. `run` gains `checkpoint` (the latest checkpoint's round, or `null`).
- **Spec addendum, part of this plan:**
  - **The rounds box default:** `run` also gains `config_max_rounds`, the config's own `max_rounds`. The decided default for the box is "the config's max_rounds", and a continued run's `max_rounds` is `checkpoint + N`, so the page can't derive it. Task 2 adds one line to protocol.md.
  - **Logging refused `continue`:** a refusal is logged as `bad_message` only while a run's log is open (during a run). After `done`, the run's log is closed, so a refusal there (no checkpoint, bad `rounds`) just does nothing. The page never sends those, because it hides Continue and validates the box. Task 2 adjusts protocol.md's sentence.
- **New run:** same config, fresh weights, a new run folder. Mid-run, the current run stops after its round (final checkpoint, `stop_requested` with `"then": "new_run"`) and the new run starts as soon as it ends. Pressing it repeatedly changes nothing.
- **Continue:** only when the run is `done` and has a checkpoint. It builds `Coordinator(replace(cfg, max_rounds=checkpoint + N, target_accuracy=0.0), [], runs_root, resume_from=<that run's folder>, wait_for_devices=True)`. `max_rounds` and `target_accuracy` are already resume-free (`STOP_FIELDS`).
- **Dashboard Stop / Force stop end only the run.** The host stays up. Force stop cancels only the run's task. The coordinator then sets state `done`, so devices and dashboards hear it, and there is no `run_end` (as today).
- **Terminal Ctrl+C means quit:** the first press stops the current run after its round (if one is running) and exits after it. When idle, it exits at once. The second press forces it (cancels `serve`, as today). `--once` (and `serve(once=True)`) exits after the first run.
- **Protocol version stays 1.**

## Review Focus

1. **A force stop mid-job, then New run at once:** the device is still busy with the old job, and its late `result` / upload for the old round must be ignored (`expects_upload` is false → 409). It then answers the new run's probe, possibly late (dropped for one round, back the next). Task 2 tests a force stop followed by `new_run` with the same clients finishing the new run.
2. **Commands at the wrong moment:**
   - `continue` mid-run is refused.
   - `new_run` pressed three times mid-run starts one new run, not three.
   - `stop` after `done` does nothing.
   - Ctrl+C while a `new_run` is pending quits instead of starting it.
   Tests in Task 2 (commands) and Task 3 (quit).
3. **A device that joins between runs** (state `done`): it must take part in the next run. Its join on the finished coordinator goes to a closed log, and `attach` joins it to the new one. Task 2.
4. **Memory across many runs:** each run gets a fresh `ObjectStore`, so a finished run's weights and chunks aren't kept. Old coordinators drop their listeners when replaced. Task 2 checks that the store holds only the graph right after `attach`.
5. **A dashboard open across runs** must show only the new run: charts, feed and devices start from the new snapshot. The page rebuilds its whole state on every `snapshot` (already true in `app.js`). Task 4 checks it in the e2e test.

---

## File structure

- Modify `host/coordinator/engine.py`: the `checkpoint_round` attribute; `run_async` sets `done` on cancel.
- Create `host/coordinator/runs.py`: `NextRun`, `run_until_quit(...)`.
- Modify `host/coordinator/server.py`: `attach`, `_snapshot`, new dashboard messages, `wait_next_run`, `quit`, `run_task`.
- Modify `host/serve.py`: use `run_until_quit`; the `once` and `quit` parameters; `--once`; the Ctrl+C meaning.
- Modify `device/agent/worker.js`, `device/join.js`: stay connected after `done` (Task 4).
- Modify `dashboard/state.js`, `dashboard/app.js`, `dashboard/index.html`: `checkpoint` tracking, the buttons.
- Tests:
  - create `tests/host/test_restart.py`;
  - modify `tests/host/netclient.py` (`stay` option) and `tests/host/test_serve.py` (`once=True`);
  - modify `device/tests/e2e.test.js` (`--once` for the existing tests, plus a new restart test) and `device/tests/dashboard.test.js`.
- Docs: `spec/protocol.md` (the addendum), `docs/plans.md`, `docs/assumptions.md` (Assumed: the build choices), `CLAUDE.md` (the run line).

---

### Task 1: Engine: checkpoint round, done on cancel

**Files:**
- Modify: `host/coordinator/engine.py`
- Test: `tests/host/test_restart.py`

**Interfaces:**
- Produces:
  - `Coordinator.checkpoint_round: int | None`: `None` for a fresh run until its first checkpoint. Set in `_checkpoint`; on resume, set to the checkpoint's round.
  - `run_async()`: on `CancelledError`, calls `self._set_state("done")` and re-raises.

- [ ] **Step 1: Write the failing tests**
  - `test_checkpoint_round_tracks_latest`: `BASE` (checkpoint_every=2, 3 rounds) gives `checkpoint_round == 3` after the run (the final checkpoint). A fresh `Coordinator` has `None`. A coordinator resumed from that run has `3` before running.
  - `test_cancelled_run_reports_done`: `on_state` records states. Cancel the run task once `round >= 1`. The task raises `CancelledError`, and the last recorded state is `"done"`.

- [ ] **Step 2: Run to see them fail**
  Run: `python -m pytest -q -p no:logging tests/host/test_restart.py`
  Expected: FAIL (`AttributeError: checkpoint_round`; last state `running`).

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run the tests and the whole suite**
  Run: `python -m pytest -q -p no:logging`
  Expected: all pass.

- [ ] **Step 5: Commit**
  `git commit -m "feat(coordinator): checkpoint_round; a cancelled run still reports done"`

---

### Task 2: Server switches runs; new_run / continue; the run loop

**Files:**
- Create: `host/coordinator/runs.py`
- Modify: `host/coordinator/server.py`, `spec/protocol.md` (the addendum), `tests/host/netclient.py`
- Test: `tests/host/test_restart.py`

**Interfaces:**
- Consumes: Task 1's `checkpoint_round`, plus done-on-cancel.
- Produces:
  - `Server.attach(c: Coordinator) -> None`:
    - set `self.c`; add `_on_event` to `c.log.listeners`; set `c.on_state`;
    - make a new `ObjectStore` with the graph re-put (`self.graph_id` unchanged);
    - reload `self.history` from `c.log.dir / "events.jsonl"` (the existing line-by-line code, moved here);
    - for every `dev` in `by_id`, set `dev.log, dev.store = c.log, self.store`, and `c.join(dev)` if `dev.alive`;
    - put `self._snapshot()` in every dashboard queue.
    - `__init__` calls it, so `Server(c)` is unchanged for callers.
  - `Server._snapshot() -> dict`: the existing snapshot message. `_run_info()` adds `"checkpoint": c.checkpoint_round` and `"config_max_rounds"`. The latter comes from `self.config_max_rounds`, which is set from the first coordinator's `cfg.max_rounds` in `__init__`, so a continued run keeps the config's value.
  - `Server.run_task: asyncio.Task | None`: set by the run loop. A force stop with no `on_force_stop` hook cancels it.
  - `Server.wait_next_run() -> NextRun | None` (async): waits until a command is pending or `quit()` was called; returns `None` on quit.
  - `Server.quit() -> None`: sets the quit flag, wakes the waiter, and calls `self.c.stop()` if a run is going.
  - `runs.py`:
    - `NextRun(kind: Literal["new", "continue"], rounds: int | None = None)` (frozen dataclass).
    - `async def run_until_quit(server, cfg, runs_root, *, once=False, on_coordinator=None, on_run_end=None) -> RunSummary | None`:
      - loop: `on_coordinator(c)`; `server.run_task = create_task(c.run_async())`; await it;
      - on `CancelledError`: re-raise if `asyncio.current_task().cancelling()` (the host is being cancelled), else the summary is `None` (abandoned);
      - `on_run_end(summary)`; return if `once`; then `await server.wait_next_run()`; on `None`, return the last summary;
      - otherwise build the next coordinator (Global Constraints) and `server.attach(...)`.
  - `NetClient(..., stay=False)`: with `stay=True`, `done` doesn't end `run()`; only the socket closing does.
  - Dashboard messages (in `_dashboard_message`):
    - `stop`: does nothing once `c.state == "done"`; otherwise behaves as today.
    - `new_run`: if a run is going, log `stop_requested(source="dashboard", force=False, then="new_run")` and call `c.stop()`. Then set the pending command to `NextRun("new")`.
    - `continue`: valid only if `c.state == "done"`, `c.checkpoint_round is not None`, and `rounds` is an int (not bool) from 1 to 100000. Then set `NextRun("continue", rounds)`. Otherwise log `bad_message(device=None, type="continue", role="dashboard")`, which is dropped if the log is closed.

- [ ] **Step 1: Write the failing tests** (`TestServer` + `Dash` from test_dashboard + `NetClient(stay=True)`, `NET` config, with a helper that runs `run_until_quit` in a task):
  - `test_new_run_after_done_uses_the_same_devices`: run 1 ends (max_rounds 3). The dash sends `new_run`. Run 2 gets a new run folder (≠ run 1's), and both `dev-a` and `dev-b` have `result` events in run 2's `events.jsonl`. The dash receives a second `snapshot` whose `history` starts with run 2's events (no run 1 `eval`). Then `server.quit()`, and the loop returns run 2's summary.
  - `test_continue_runs_n_more_rounds_in_the_same_folder`: a config with `target_accuracy=0.5` (reached in round 1, so run 1 stops early) and checkpoint_every=1. `continue` with `rounds: 2` gives the same folder, a `run_resumed` event, and a `run_end` at round `checkpoint + 2`. That run's summary has `stopped_by == "max_rounds"` (target off).
  - `test_new_run_mid_run_stops_then_starts_once`: `max_rounds=50`. After round 1's `eval`, send `new_run` three times. Run 1 ends with `stopped_by == "stop"` and a `stop_requested` event with `then == "new_run"`. Exactly one more run folder is created before `quit()` (count folders under runs_root == 2).
  - `test_continue_refused_mid_run_and_without_checkpoint`:
    - mid-run, `continue` logs a `bad_message` with `type == "continue"` and the run goes on;
    - after a force stop in round 1 with checkpoint_every=10 (no checkpoint yet), `continue` doesn't start a run (no new folder or events within 0.5 s);
    - `{"rounds": True}`, `0` and `100001` are refused the same way.
  - `test_force_stop_keeps_host_up`: a force stop (no hook) cancels the run. Clients get `run_state done` and stay connected. Then `new_run` runs a full run with both clients.
  - `test_device_joining_between_runs_takes_part`: a third `NetClient` connects while `done`. After `new_run`, it has `result` events in run 2.
  - `test_attach_resets_object_store`: right after `attach`, `server.store` holds exactly one object (the graph), and `server.graph_id` is unchanged.
  - `test_once_returns_after_first_run`: `run_until_quit(once=True)` returns run 1's summary without any command.

- [ ] **Step 2: Run to see them fail**
  Run: `python -m pytest -q -p no:logging tests/host/test_restart.py`
  Expected: FAIL (`ModuleNotFoundError: host.coordinator.runs`).

- [ ] **Step 3: Implement** `runs.py`, the `Server` changes, the `NetClient` `stay` option, and the protocol.md addendum (the `config_max_rounds` field; the `bad_message` "while a run's log is open" wording).

- [ ] **Step 4: Run the whole Python suite**
  Run: `python -m pytest -q -p no:logging`
  Expected: all pass (existing dashboard tests unchanged: `Server(c)` still works, and the force-stop hook test still passes).

- [ ] **Step 5: Commit**
  `git commit -m "feat(server): restart from the dashboard (new_run, continue); the host switches runs"`

---

### Task 3: `host.serve` stays up; `--once`; Ctrl+C quits

**Files:**
- Modify: `host/serve.py`, `tests/host/test_serve.py`, `device/tests/e2e.test.js` (add `'--once'` to `startHost`'s default args)
- Test: `tests/host/test_serve.py`

**Interfaces:**
- Consumes: `run_until_quit`, `Server.quit()`, `Server.run_task`.
- Produces: `serve(cfg, runs_root, *, port, cert_dir, resume_from=None, once=False, quit=None, ready=None, on_coordinator=None, on_run_end=None) -> RunSummary | None`.
  - `quit: asyncio.Event | None`: when set, `serve` calls `server.quit()` (a watcher task).
  - The `on_force_stop` parameter is removed: a dashboard force stop now cancels the run task (Task 2).
  - CLI `--once`.
  - `_main`:
    - the first Ctrl+C prints `quitting after this round (Ctrl+C again to force)` (or `quitting` when idle), logs `stop_requested(source="terminal")` if a run is going, and sets `quit`;
    - `on_run_end` prints the `done: ...` and `run folder:` lines per run, plus (unless `--once`) `start another from the dashboard: <url>dashboard, or Ctrl+C to quit`;
    - an abandoned run prints `run abandoned (force stop from the dashboard)`.

- [ ] **Step 1: Write the failing tests**
  - Update `test_serve_over_tls` to pass `once=True`, so it still returns run 1's summary.
  - `test_serve_stays_up_until_quit`: `serve(...)` with two `NetClient(stay=True)`. After run 1 ends, the task is still running 0.3 s later. Set `quit` and it returns run 1's summary within 5 s; the clients' sockets close (`close_code` set).
  - `test_quit_mid_run_finishes_round_then_exits`: `max_rounds=50`; set `quit` after round 1's `eval`. `serve` returns with `stopped_by == "stop"`, without waiting for another command.

- [ ] **Step 2: Run to see them fail**
  Run: `python -m pytest -q -p no:logging tests/host/test_serve.py`
  Expected: FAIL (`serve()` got an unexpected keyword `once` / `quit`).

- [ ] **Step 3: Implement** in `serve.py`. Add `'--once'` to the e2e host args (the existing tests expect the host to exit).

- [ ] **Step 4: Run both suites**
  Run: `python -m pytest -q -p no:logging` and `cd device && npm test`
  Expected: all pass.

- [ ] **Step 5: Commit**
  `git commit -m "feat(serve): stay up between runs; --once; Ctrl+C quits"`

---

### Task 4: Devices stay connected; dashboard buttons; an end-to-end restart

**Files:**
- Modify: `dashboard/state.js`, `dashboard/app.js`, `dashboard/index.html`, `device/agent/worker.js`, `device/join.js`
- Test: `device/tests/dashboard.test.js`, `device/tests/e2e.test.js` (the restart test is also the failing test for the
  device change: the worker can't be unit-tested without a page and a socket)

**Interfaces:**
- Consumes: `run.checkpoint`, `run.config_max_rounds`, a `snapshot` at each run start, `checkpoint` events.
- Produces:
  - **worker.js:** on every `run_state`, `stopped = msg.state === 'done'`. So a close after `done` doesn't reconnect, and
    a later run clears it. `welcome` refusal and close code 4001 are unchanged.
  - **join.js:** exits on `conn: closed` or `refused` only (comment: "exits when the host closes the connection").
  - **state.js:** `applyEvent` on `checkpoint` sets `state.run.checkpoint = e.round`.
  - **index.html:** buttons `#new-run`, `#continue`, and `<input id="more-rounds" type="number" min="1" max="100000">` with a label "more rounds", grouped with `#stop`.
  - **app.js:**
    - `#new-run` is enabled when connected. If the state isn't `done`, it asks `confirm('Stop this run after the current round and start a new one?')`, then sends `{type: 'new_run'}`.
    - `#continue` and the box are shown only when the state is `done` and `run.checkpoint != null`. The box defaults to `run.config_max_rounds` (set when the snapshot arrives, unless the user has typed). It sends `{type: 'continue', rounds}` only for a valid integer in range; otherwise it sets the box's `setCustomValidity` and calls `reportValidity()`.

- [ ] **Step 1: Write the failing tests**
  - `dashboard.test.js`, `test('checkpoint events update run.checkpoint')`: a snapshot with `run.checkpoint: null` and then a `checkpoint` event at round 2 gives `state.run.checkpoint === 2`.
  - `e2e.test.js`, a new test `'New run from the dashboard restarts with the same Chrome clients'` (`startHost` without `--once`, `--max-rounds 2`):
    - two device pages and a dashboard; wait for `#run-state` to read `done`;
    - `#continue` is visible and the box shows `2`; click `#new-run`;
    - wait for the dashboard's round to reach 2 again and the state to read `done`;
    - two run folders, each with 4 `result` events from the same 2 device IDs;
    - the dashboard shows only run 2's history (the accuracy polyline has 2 points);
    - kill the host process and confirm it exits.

- [ ] **Step 2: Run to see them fail**
  Run: `cd device && npm test`
  Expected: FAIL (`run.checkpoint` undefined; `#new-run` not found).

- [ ] **Step 3: Implement** worker.js, join.js, state.js, app.js, index.html (the buttons in the header's existing style; the input in `var(--mono)`).

- [ ] **Step 4: Run both suites**
  Run: `cd device && npm test` and `python -m pytest -q -p no:logging`
  Expected: all pass.

- [ ] **Step 5: Commit**
  `git commit -m "feat(dashboard): New run and Continue buttons; devices stay connected for the next run"`

---

### Task 5: Docs, and the Mac

**Files:**
- Modify: `docs/plans.md` (status: build step 5c), `docs/assumptions.md` (Assumed: `runs.py` loop; fresh object store per run; the `then` field on `stop_requested`; refused commands after `done` aren't logged), `CLAUDE.md` (run line: "the host stays up between runs; `--once` to exit after one; Ctrl+C quits")

- [ ] **Step 1: Docs**
- [ ] **Step 2: Both suites on the PC, commit, push; the Mac runs both suites**
  Expected: all pass on both.
- [ ] **Step 3: Commit**
  `git commit -m "docs: build step 5c (restart from the dashboard) complete"`
- [ ] **Step 4: Hand the user a running host** (`python -m host.serve configs/spiral-lan.toml`) to try New run and Continue themselves.
