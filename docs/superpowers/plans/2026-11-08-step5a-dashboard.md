# Build Step 5a: Live Dashboard (M9) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A dashboard page at `https://<host>:8443/dashboard` that shows a running training run live (devices, round times, accuracy and loss, events, and the spiral's decision boundary) and can stop it.

**Architecture:**
- **Host:** the server gets a second WebSocket role, `dashboard` (spec/protocol.md "Dashboard"). A dashboard gets one `snapshot` (run info, connected devices, every past event) and then each new event live, fed by the run log's `listeners` from 3b. So the dashboard and `events.jsonl` show the same stream. A dashboard can also send `stop`.
- **Page:** `dashboard/state.js` is a pure reducer: events in, view state out, so Node can test it. `dashboard/charts.js` draws small SVG line charts (no libraries, so it works on a LAN without internet). `dashboard/app.js` wires the WebSocket to the DOM.
- **Model-specific view:** a host endpoint returns the spiral's decision boundary for the current weights. The dashboard core stays model-agnostic and shows the panel only when the model has a view.

**Tech Stack:** Python 3.14, aiohttp, `segno` (new: pure-Python QR codes, no dependencies; for the decided "URL + QR code in the terminal and on the dashboard"), plain ES modules and SVG, Node 20 `node:test`, playwright-core 1.64.1 with installed Chrome.

**Spec:**
- [spec/protocol.md](../../../spec/protocol.md), "Dashboard" and `run_state`.
- [docs/assumptions.md](../../assumptions.md), "Dashboard content (M9)", "One event stream", "Stop command sources", "Finding the host".
- The `M9 Dashboard` row in [docs/plans.md](../../plans.md).

## Global Constraints

- **Dashboard protocol:** `hello` with `"role": "dashboard"` → `welcome` (`accepted: true`, no token) → one `snapshot` `{run, devices, history}` → an `{"type": "event", "event": {...}}` for every new event. Dashboards also get every `run_state`. Dashboard → host: `{"type": "stop", "force": false}`, the same stop path as Ctrl+C (`force: true` = the second Ctrl+C).
- **Spec change, confirm before Task 2:** events sent to dashboards drop the sample index lists. `probe`/`job` events carry `samples: [...]`, which is about 1.5 MB per round at current chunk sizes. Dashboards get `n_samples: <count>` instead, and `events.jsonl` keeps the full lists. protocol.md currently says the inner object is "exactly an `events.jsonl` line"; Task 2 updates that sentence.
- **Dashboard content (decided):**
  1. Run header: name, state (`waiting / running / paused / stopping / done`), round and epoch, elapsed time, join URL + QR code, Stop button.
  2. Devices table: friendly name, GPU, status (`probing / training / uploading / idle / dropped`), chunk size and N, round time split into network vs GPU, last verification error ("–" until build step 5b).
  3. Charts over rounds: global test accuracy and loss; per-device round time; per-device chunk size.
  4. Event feed: joins, dropoffs, verification failures, checkpoints.
  5. Optional model-specific view (spiral: decision boundary over test points). The core stays model-agnostic.
- **One event stream:** everything the dashboard shows comes from the events (plus the snapshot's run info and device list), so it can't disagree with `events.jsonl`.
- **Works offline on the LAN:** no CDN scripts or fonts. The page and its modules are served by the host.
- **Layout (this plan's choice; the user reviews it here):** header across the top; below it two columns: left, the devices table and event feed; right, the charts and the boundary view. One column under ~900 px wide. Light and dark themes via `prefers-color-scheme`.
- **No authentication** (decided: own devices on the LAN). Anyone who can open the URL can press Stop.

## Review Focus

1. **A dashboard opened mid-run, or reopened after a refresh:** it must show the same devices, charts and feed as one open from the start, rebuilt from the snapshot's history. Task 5 (the reducer replays the history) and Task 6 (the e2e test opens the dashboard after the run has started).
2. **A long run:** the snapshot and the page must stay small. That means no sample lists, and the feed shows only the last 200 entries. A 100-round run must not send megabytes. Tests in Tasks 2 and 5.
3. **Stop pressed twice:** the first click stops after the current round; the second forces the stop. The button shows which one comes next. Two dashboards pressing Stop at once must not crash the host. Tasks 3 and 6.
4. **A device that drops and rejoins with a new ID:** the old row shows `dropped`/offline and stays visible, greyed out; the new row appears. A rejoin with the same ID reuses its row. Task 5.
5. **Dashboard socket closing mid-run** (laptop sleeps): the host keeps training; the page reconnects every 2 s and rebuilds from a fresh snapshot. Task 2 tests the host side; the page's reconnect is checked by hand in Task 6 Step 3 (stop and restart the host while the dashboard is open).

---

## File structure

```
host/experiments/runlog.py        + "t" (unix seconds) on every event                       (Task 1)
host/coordinator/sim.py           ProbeResult/TrainResult + gpu_ms                           (Task 1)
host/coordinator/netdevice.py     pass the device's gpu_ms through                           (Task 1)
host/coordinator/engine.py        gpu_ms in probe/result events                              (Task 1)
host/coordinator/server.py        "uploaded" event; dashboard role, snapshot, events, stop   (Tasks 1-3)
host/coordinator/views.py         VIEWS registry; spiral decision boundary                   (Task 4)
host/serve.py                     terminal QR, join URL to the server, force-stop hook       (Task 3)
dashboard/index.html, app.js      the page                                                   (Task 6)
dashboard/state.js                reducer: events -> view state                              (Task 5)
dashboard/charts.js               SVG line chart                                             (Task 6)
tests/host/test_dashboard.py      dashboard protocol tests                                   (Tasks 1-4)
device/tests/dashboard.test.js    reducer tests (Node)                                       (Task 5)
device/tests/e2e.test.js          + dashboard checks                                         (Task 6)
```
The dashboard's JS tests live in `device/tests/` so `npm test` runs them with the existing Node and Chrome setup.

---

### Task 1: Richer events: timestamps, GPU time, uploads

**Files:** Modify `host/experiments/runlog.py`, `host/coordinator/sim.py`, `host/coordinator/netdevice.py`, `host/coordinator/engine.py`, `host/coordinator/server.py`. Create `tests/host/test_dashboard.py`.

**Interfaces:**
- Produces:
  - Every event gets `"t": <unix seconds, 3 decimals>`, added by `RunLog.event`.
  - `ProbeResult(loss, seconds, gpu_ms: float | None = None)` and `TrainResult(weights, losses, samples, seconds, gpu_ms: float | None = None)`. SimDevice sets `gpu_ms = seconds × 1000`; NetDevice takes the device's `gpu_ms` when it is a finite number ≥ 0, else None.
  - The `probe` and `result` events gain `gpu_ms`.
  - The server logs `uploaded` `{device, round, bytes}` when it accepts an upload.

- [ ] **Step 1: Write the failing tests.** Add a helper `async run_two_net_devices(tmp_path, **cfg_changes) -> (Coordinator, RunSummary)` to `test_dashboard.py`. It is the setup of `test_net.py`'s `test_two_net_devices_train_and_replay_exactly`: `start()`, two `NetClient`s, `run_async`, close. NetClient reports `gpu_ms: 0.0`.

```python
def test_events_have_time_gpu_ms_and_uploads(tmp_path):
    c, s = asyncio.run(run_two_net_devices(tmp_path, max_rounds=2))
    ev = events(s)
    assert all(isinstance(e["t"], float) for e in ev)
    assert all(e["gpu_ms"] == 0.0 for e in ev if e["event"] in ("probe", "result"))
    assert sum(e["event"] == "uploaded" for e in ev) == 4
```
Plus, in `test_engine.py`: a SimDevice run logs `gpu_ms == seconds * 1000` on its probe events.

- [ ] **Step 2: Run, verify FAIL; implement; run all Python tests, verify PASS**

Run: `python -m pytest -q -p no:logging`

- [ ] **Step 3: Commit** — `feat(host): event timestamps, device GPU time and upload events`

---

### Task 2: Dashboard role: snapshot, live events, run state

**Files:** Modify `host/coordinator/server.py`, `spec/protocol.md` (the "Dashboard" paragraph). Extend `tests/host/test_dashboard.py`.

**Interfaces:**
- Consumes: `RunLog.listeners` (3b), `Coordinator.state/round/cfg/devices/active`.
- Produces:
  - **Hello and welcome:** `hello {"role": "dashboard", "protocol": 1}` → `welcome {"accepted": true, "protocol": 1, "run": {...}}`.
  - **Snapshot:** `{"type": "snapshot", "run": RUN, "devices": [...], "history": [...]}`.
    - `RUN = {name, state, round, join_url, batch_size, min_devices, max_rounds, target_seconds, view}`. `view` is the model's view name or null (Task 4).
    - `devices` = `[{device_id, name, gpu}]` for currently connected NetDevices.
    - `history` = every event so far, stripped.
  - `strip(event) -> dict` replaces `samples` with `n_samples`. It is applied to history and to live events.
  - **Live updates:** each new event goes to every open dashboard as `{"type": "event", "event": strip(e)}`, and every `run_state` goes to dashboards as well as devices.
  - **Startup and resume:** the history starts with the run's existing `events.jsonl` (so a resumed run shows its past) and then grows from the listener. It is held in memory, stripped.
  - **Dashboards don't change the run:** they never `join` the coordinator. Their messages other than `stop` are logged as `bad_message` and ignored.

- [ ] **Step 1: Write the failing tests**

```python
def test_dashboard_gets_snapshot_then_live_events(tmp_path):
    # connect a dashboard ws before the devices; run 2 rounds with two NetClients
    # assert: welcome.accepted; snapshot.run has name/state "waiting"/batch_size; history is a list
    # assert: live events include joined x2, round_start, probe, job, result, eval, run_end, in log order
    # assert: no event has "samples"; probe/job events have n_samples == the logged len(samples)
    # assert: run_state messages arrived (waiting -> running -> done)

def test_dashboard_opened_mid_run_gets_full_history(tmp_path):   # Review Focus 1
    # open the dashboard after round 1's eval; snapshot.history equals the stripped events.jsonl lines so far

def test_snapshot_stays_small(tmp_path):                         # Review Focus 2
    # 3 rounds with timing_override (fixed chunk size); json.dumps(snapshot) < 20_000 bytes

def test_dashboard_disconnect_does_not_affect_run(tmp_path):     # Review Focus 5
    # a dashboard closes during round 2; the run finishes all rounds with both devices
```

- [ ] **Step 2: Run, verify FAIL; implement; update protocol.md's Dashboard paragraph** ("the inner object is an `events.jsonl` line with `samples` lists replaced by `n_samples`"); **run all Python tests, verify PASS**

- [ ] **Step 3: Commit** — `feat(host): dashboard WebSocket role (snapshot, live events, run state)`

---

### Task 3: Stop from the dashboard; join URL and QR code

**Files:** Modify `host/coordinator/server.py`, `host/serve.py`, `pyproject.toml` (add `segno`). Extend `tests/host/test_dashboard.py` and `tests/host/test_serve.py`.

**Interfaces:**
- Produces:
  - `Server(coordinator, on_force_stop=None)`, plus a `server.join_url: str | None` attribute (set by `serve` once listening).
  - **`stop` handling:**
    - `stop {"force": false}` calls `coordinator.stop()`. It's idempotent: a second graceful stop changes nothing.
    - `stop {"force": true}` calls `on_force_stop()` when one is set. Otherwise it is treated as graceful.
    - Each stop is logged as `stop_requested {source: "dashboard", force}`.
  - `GET /dashboard` serves `dashboard/index.html`, and static `/dashboard/` serves the `dashboard/` folder.
  - `GET /join-qr.svg` returns the join URL as an SVG QR code: `segno.make(url, error="m").svg_inline(scale=4)`, `image/svg+xml`. It returns 404 when `join_url` is None.
  - **Terminal:** `serve` prints the QR code under the `join:` line (`segno.make(url).terminal(compact=True)`), plus `dashboard: https://<lan-ip>:<port>/dashboard`.
  - **Force stop:** `serve` passes `on_force_stop` = the same path as the second Ctrl+C (cancel the run task). The first Ctrl+C now also logs `stop_requested {source: "terminal", force: false}`, and the print moves out of the signal handler into the `call_soon_threadsafe` callback (fixes the 3b review's minor 9).

- [ ] **Step 1: Write the failing tests**

```python
def test_dashboard_stop_is_graceful_and_idempotent(tmp_path):    # Review Focus 3
    # max_rounds=50, two NetClients; after round 1 two dashboards each send stop(force=false)
    # assert: run ends stopped_by "stop" at round 2 or 3; two stop_requested events; final checkpoint exists

def test_dashboard_force_stop_calls_hook(tmp_path):
    # Server(c, on_force_stop=hook): stop(force=true) -> hook called once; without a hook -> graceful stop

def test_join_qr_and_dashboard_page(tmp_path):
    # join_url None -> /join-qr.svg 404; set it -> 200 image/svg+xml containing "<svg"; GET /dashboard -> text/html
```
In `test_serve.py`: `test_serve_over_tls` also asserts `GET /join-qr.svg` returns 200.

- [ ] **Step 2: Run, verify FAIL; implement; `python -m pip install segno`; run all Python tests, verify PASS**

- [ ] **Step 3: Commit** — `feat(host): stop from the dashboard, join URL QR code`

---

### Task 4: Model-specific view: spiral decision boundary

**Files:** Create `host/coordinator/views.py`. Modify `host/coordinator/server.py`. Extend `tests/host/test_dashboard.py`.

**Interfaces:**
- Produces:
  - `VIEWS: dict[str, Callable]`, mapping model name → `view(model, weights, test_x, test_y) -> dict`. For now only `"spiral": spiral_boundary`. The server calls it with the coordinator's `model`, `weights`, `test_x` and `test_y`.
  - `spiral_boundary(model, weights, test_x, test_y, n: int = 48) -> dict` returns:
    - `{"kind": "boundary", "extent": [-1.1, 1.1], "n": 48, "grid": [n*n class ints, row-major from y=+1.1 down], "points": [[x, y, label], ...]}`;
    - `points` = the test set, rounded to 3 decimals.

    Use `torch.func.functional_call` on an n×n `meshgrid`, then `argmax`.
  - `GET /dashboard/view.json` returns `VIEWS[cfg.model]` for the current global weights, or 404 when the model has no view. `RUN.view` in the snapshot is `"boundary"` or null.

- [ ] **Step 1: Write the failing tests**

```python
def test_spiral_boundary_shape_and_agreement():
    # grid has 48*48 ints in {0,1,2}; points has len(test set) entries
    # each test point's label in the grid cell nearest it matches the model's own prediction for that point
    #   in at least 90% of points (grid resolution)

def test_view_endpoint(tmp_path):
    # spiral run -> GET /dashboard/view.json 200, kind "boundary"; snapshot.run.view == "boundary"
```

- [ ] **Step 2: Run, verify FAIL; implement; run all Python tests, verify PASS**

- [ ] **Step 3: Commit** — `feat(host): spiral decision-boundary view for the dashboard`

---

### Task 5: Dashboard state reducer

**Files:** Create `dashboard/state.js`, `device/tests/dashboard.test.js`.

**Interfaces:**
- Consumes: the event shapes from Tasks 1–2 (including `t`, `gpu_ms`, `n_samples`, `uploaded`, `stop_requested`).
- Produces:
  - `initialState(snapshot) -> State`, which replays `snapshot.history` through `applyEvent`. `applyEvent(state, event) -> State` mutates and returns the same object; `applyRunState(state, msg) -> State`.
  - `State = { run: {...snapshot.run, state, round, epoch, startedT, endedT}, devices: Map<id, Device>, rounds: Round[], feed: FeedItem[] }`, where:
    - `Device = { id, name, gpu, status, connected, steps, rows, roundS, gpuS, netS }`;
    - `Round = { round, accuracy, loss, perDevice: {id: {seconds, steps}} }`;
    - `FeedItem = { t, kind, text }`.
  - **Status rules:**
    - `round_start` → every listed device becomes `probing`; `job` → `training`; `uploaded` → `uploading`; `result` → `idle`, recording `roundS = probe.seconds + result.seconds`, `gpuS = (probe.gpu_ms + result.gpu_ms) / 1000` (null if either is null) and `netS = roundS − gpuS`.
    - `dropped` → `dropped`, and the device stays dropped until its next `round_start`.
    - `joined` → `idle`, `connected = true`; `left` → `connected = false`.
    - `rows = steps × run.batch_size`.
  - **Feed:** only `joined`, `left`, `refused`, `dropped`, `paused`, `checkpoint`, `stop_requested`, `device_error`, `upload_rejected` and `run_end`, newest first, capped at **200** entries.
  - `run.epoch` comes from `round_start.epoch`; `startedT` is the first `run_start.t`; `endedT` is `run_end.t`.

- [ ] **Step 1: Write the failing tests** (build event lists by hand, shaped like Tasks 1–2's)

- `replaying history equals applying events live` (Review Focus 1): the same events through `initialState({history})` and through `initialState({history: []})` + `applyEvent` each give deep-equal states.
- `device status follows the round`: assert the status after each event of one round, and `roundS`/`gpuS`/`netS` on `result`.
- `rejoin with a new id adds a row; same id reuses it` (Review Focus 4).
- `feed keeps the newest 200 relevant events` (Review Focus 2): 500 `checkpoint` events → 200 entries, the first being the newest; `probe` events never enter the feed.
- `rounds collect accuracy, loss and per-device time and steps for the charts`.

- [ ] **Step 2: Run, verify FAIL; implement; run, verify PASS**

Run (in `device/`): `node --test tests/dashboard.test.js`

- [ ] **Step 3: Commit** — `feat(dashboard): state reducer for the live view`

---

### Task 6: Dashboard page, charts, and an end-to-end check

**Files:** Create `dashboard/index.html`, `dashboard/app.js`, `dashboard/charts.js`. Modify `device/tests/e2e.test.js`.

**Interfaces:**
- Consumes: `initialState`/`applyEvent`/`applyRunState` (Task 5); `/ws` dashboard role, `/join-qr.svg`, `/dashboard/view.json` (Tasks 2–4).
- Produces:
  - `lineChart(svg: SVGElement, series: {name, points: [x, y][]}[], {yLabel, yMin?, yMax?})` draws into the element: axes with min/max tick labels, one polyline per series, and a legend. Colours come from CSS custom properties `--series-1`…`--series-6`.
  - **`app.js`:**
    - **Connection:** connect to `wss://${location.host}/ws` with the dashboard hello. Rebuild the state on each `snapshot` and apply each `event`/`run_state`. Re-render with `requestAnimationFrame` batching (at most once per frame). Reconnect 2 s after a close.
    - **Stop button:** sends `stop`. The first click (labelled "Stop after this round") sends `force: false` and relabels the button "Force stop". A second click asks `confirm()`, then sends `force: true`. The button is disabled while the state is `done`.
    - **Boundary view:** after each `eval` event, when `run.view === "boundary"`, fetch `/dashboard/view.json` and draw the grid as tinted cells under the test points. Use a canvas, 3 class colours.
  - **`index.html`:**
    - Sections with ids: `#header` (`#run-name`, `#run-state`, `#run-round`, `#run-epoch`, `#run-elapsed`, `#join-url`, `#join-qr`, `#stop`), `#devices` (a table, one `tr[data-device]` per device), `#feed`, `#chart-accuracy`, `#chart-loss`, `#chart-round-time`, `#chart-chunk`, `#view`.
    - Layout as in Global Constraints. Theme tokens on `:root` with a dark override; `#devices` and `#feed` have `aria-live="polite"`.

- [ ] **Step 1: Extend the end-to-end test** (fails until the page exists)

In `e2e.test.js`, after the two device pages are open and joined, open `url + 'dashboard'` in a third context (mid-run, Review Focus 1). Then:
- **Mid-run:** wait until `#run-round` shows ≥ 2. Assert two `tr[data-device]` rows, the `#chart-accuracy` SVG has a polyline with ≥ 2 points, and `#view canvas` exists.
- **After the run:** assert `#run-state` shows `done` and `#stop` is disabled.

Add a second test `dashboard Stop ends the run gracefully` (Review Focus 3):
- Start the host with `configs/spiral-e2e.toml` and `--port 0`, overriding `max_rounds` with a new CLI flag `--max-rounds N`.
- Two clients join; click `#stop` once after round 2.
- Assert the host exits 0 and `run_end.stopped_by` is `stop`.

`--max-rounds` is a small addition to `serve.main`, done in this task.

- [ ] **Step 2: Run, verify FAIL; implement the page; run, verify PASS; then `npm test` and the Python suite**

- [ ] **Step 3: Look at it.** Run `python -m host.serve configs/spiral-lan.toml`, open the dashboard in Chrome, and join two headless clients with `node device/join.js`. Check by eye: the layout holds at desktop width and at 375 px, both themes are readable, the charts update every round, and the boundary sharpens as accuracy rises. Note anything off in the ledger.

- [ ] **Step 4: Commit** — `feat(dashboard): live dashboard page with charts, devices, feed and decision boundary`

---

### Task 7: Docs, and a LAN look with the Mac

**Files:** Modify `docs/plans.md` (status), `docs/assumptions.md` (Assumed: the stripped events; the layout; `segno`; `--max-rounds`), `docs/issues.md` (remove "M9 Dashboard: visual layout"), `CLAUDE.md` (the dashboard URL).

- [ ] **Step 1:** Mac session: pull, `.venv/bin/python -m pip install segno`, run both suites.
- [ ] **Step 2:** PC hosts `configs/spiral-lan.toml`, the Mac joins with `node device/join.js`, and the user watches the dashboard on the PC. Press Stop once mid-run → the run ends after that round.
- [ ] **Step 3:** Update the docs; commit — `docs: build step 5a (dashboard) complete`
