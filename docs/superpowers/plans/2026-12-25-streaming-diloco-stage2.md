# Streaming DiLoCo, stage 2 (real devices) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `mode = "streaming"` on real browser GPUs (protocol 6), then measure it on the PC + Mac over the LAN
against the PC alone and against sync.

**Architecture:** The stage 1 engine (`StreamingCoordinator`) already talks to devices through `probe()`, `stream()`
and `merge()`. This stage gives `NetDevice` those calls over the WebSocket (protocol 6: a streaming `job`, a `merge`
message, a `merged` reply), lets the engine run on network devices, and teaches the browser agent and the M5 runtime
to keep training while merges land between chunk parts.

**Tech Stack:** Python 3.14 (aiohttp, torch, M3), JavaScript (WebGPU in Chrome, node:test, playwright-core).

**Spec:** `docs/superpowers/specs/2026-11-17-streaming-diloco-design.md` (the engine and a device's life) and
`spec/protocol.md` (the contract; its "Streaming mode (protocol 6)" section is written in Task 1). Approved in chat
2026-12-25: "yes, build stage 2 with mid-job merges".

## Global Constraints
- Chrome only; training on the GPU only (no CPU fallback).
- A change to `spec/protocol.md` is written before the code that implements it (Task 1 first).
- Protocol version 6 everywhere a version is sent or checked (host, device page, dashboard, test clients). Sync and
  async runs differ from version 5 only in the number: their messages, uploads and results are unchanged, and their
  existing tests pass unchanged apart from the version number.
- Nothing below float16: a float16 run's merges travel as float16 weights (as a probe's), its uploads as scaled float16
  changes (as today).
- Merges are applied mid-job, between chunk parts (a part is at most 2 MiB of samples: ~341 Baby GPT steps).
- Repo is public: no IP addresses, Wi-Fi names or the Mac's SSH alias in committed files.

## Decisions (this plan's; recorded under Assumed in docs/assumptions.md in Task 7)
- A merge is a tensor set fetched by id (`merge.weights_id`), like a probe's weights, not tensors inside the JSON.
- The device acknowledges each merge as it applies it (`merged {round, step}`); the host stamps its own clock on the
  reply, so the `merge` event's `delay_s` needs no device clock.
- The device blends on the CPU: it reads the group back, computes `α·own + (1−α)·merged` in JavaScript (one float32
  rounding) and writes it back; for nanogpt-char that is ~21 MB a round. `shortcut:` comment in runtime.js; a GPU
  kernel if it shows up in timings.
- Any drop of a still-connected device other than a cut-off (`deadline`) sends it a fresh download and probe before
  its next job: its reference may no longer match the host's.
- With network devices (`wait_for_devices`), the run waits for `min_devices` before its first round. Below
  `min_devices` mid-run it carries on with the devices it has (no `no_devices` end, no pause); rounds with no result
  close as empty rounds do in stage 1.
- The host keeps bulk objects of the last `ceil(deadline_factor) + 1` rounds (a job may run that long after its round
  starts).
- No `prefetch` in streaming mode: a job's first part downloads when the job starts (~2 MiB; measured in Task 7).
- `replay` still refuses streaming runs (merge steps are not replayed); `serve` and `lan_series` accept them.

## Review Focus
1. A merge that arrives after a `probe` message but before the agent's queue reaches that probe must survive (it is on
   top of the weights that probe sends); one that arrived before the probe must not.
2. A job the host cut off keeps running on the device; its upload is refused (409) and its later `merged` replies
  land on the next job. The device must carry on, not report an error.
3. A failed merge download leaves the device's reference wrong: it must stop streaming (error, then a fresh probe),
  never upload a change against the old reference.
4. A streaming upload of the wrong tensors (all params, or another group) is refused (float32: 422; float16: the
  device is dropped), and the run goes on.
5. Run end with merge sends still in flight: no event is logged after the run log closes, no task is left pending.

Each has its test in the owning task (marked "Review Focus N").

---

### Task 1: Protocol 6 in the spec and the version number

**Files:**
- Modify: `spec/protocol.md` (new section "Streaming mode (protocol 6)", the `error` table, "Versioning", the
  status line and the `hello`/`welcome` examples)
- Modify: `host/coordinator/server.py` (`PROTOCOL = 6`), `device/agent/worker.js` (hello `protocol: 6`),
  `dashboard/app.js` (hello `protocol: 6`), `tests/host/netclient.py`, `tests/host/test_dashboard.py`
- Test: `tests/host/test_server.py`

**Interfaces:**
- Produces: the message shapes every later task implements, exactly as written in the spec section below.

- [ ] **Step 1: Write the spec section.** After "Async mode", add "Streaming mode (protocol 6)", with these rules:
  - A device's first job in a connection, in a run, or after a drop starts with a `probe` as in sync mode.
  - `job` in a streaming run adds `"stream": true` and `"group"` (the state_dict names of the params to upload):
    `{"type": "job", "round": 12, "chunk_ids": [...], "steps": 40, "hyper": {...}, "stream": true, "group":
    ["wte.weight", "h.0.attn.c_attn.weight"], "result_kind": "change"}`. The device trains from its current weights
    and optimizer state (its last probe's, plus every job and merge since), with no probe for this round; `round` is
    the round that averages the group and need not be its probe's. It uploads only the group's params: their weights
    (float32 run), or with `result_kind: "change"` their change since its **reference** for each tensor (the values
    it was last sent for it, by the probe or a merge). Encoding, gzip, `result` and upload responses as in a sync job;
    a float32 streaming upload must hold exactly the group's params, else `422`.
  - `merge` (host → device): `{"type": "merge", "round": 11, "weights_id": "c4…", "alpha": 0.5}`. `weights_id` is a
    tensor set of one group's params, encoded as a probe's weights (a float16 run: float16 where exact). The device
    downloads it at once and, before the next chunk part of a streaming job, sets each of its tensors to
    `alpha × own + (1 − alpha) × merged` and makes the merged values that tensor's reference; optimizer state is not
    touched. Merges are applied in the order they arrive. Merges that arrive before the first job after a probe has
    ended wait until it ends (that job is checked against M3). A `probe` or `welcome` discards the merges that arrived
    before it.
  - `merged` (device → host), as each merge is applied: `{"type": "merged", "round": 11, "step": 120}`: `step` is
    the steps of the running job trained before it.
  - A merge download that fails twice is reported as `error` `hash_mismatch` with the running job's round, and the
    device takes no streaming job until its next probe. A streaming `job` with nothing to stream from is answered
    `error` `no_weights` (new row in the error table: drop it from this round; the host sends it a probe next).
  - The cut-off: a streaming job still running `deadline_factor × target_seconds` after its round's start is no
    longer wanted (its upload gets `409`); the device keeps its weights and takes the next job.
  - `run_state.round` carries the number of rounds closed.
- [ ] **Step 2: Versioning.** Status line "protocol 6"; examples `"protocol": 6`; add "Version 6: streaming mode's
  `job` fields, `merge`, `merged` and error `no_weights`. Sync and async runs differ from version 5 only in the number."
- [ ] **Step 3: Write the failing test** `test_protocol_5_page_is_refused` in `tests/host/test_server.py`, modelled on
  `test_protocol_3_page_is_refused`: a hello with `"protocol": 5` gets `welcome` `accepted: false`,
  `reason: "protocol_version"`.
- [ ] **Step 4: Run it.** `python -m pytest -q -p no:logging tests/host/test_server.py -k protocol_5 -n 0`
  Expected: FAIL (protocol 5 is accepted).
- [ ] **Step 5: Bump the version** in the five files above.
- [ ] **Step 6: Run** `python -m pytest -q -p no:logging tests/host/test_server.py tests/host/test_dashboard.py tests/host/test_net.py`
  Expected: PASS.
- [ ] **Step 7: Commit** `git add spec/protocol.md host/coordinator/server.py device/agent/worker.js dashboard/app.js tests/host && git commit -m "protocol 6: streaming jobs, merge and merged (spec), version bump"`

### Task 2: The host streams to network devices

**Files:**
- Modify: `host/coordinator/netdevice.py`, `host/coordinator/server.py` (`_upload`), `host/coordinator/streaming_engine.py`,
  `host/coordinator/sim.py` (`stream` gains an ignored `compress` keyword), `tests/host/netclient.py`
- Create: `tests/host/test_streaming_net.py`

**Interfaces:**
- Consumes: Task 1's messages.
- Produces:
  - `NetDevice.stream(rnd: int, chunk: dict, hyper: dict, group: list[str], change: bool = False, compress: bool = False) -> TrainResult`:
    `samples` = chunk rows, plus the probe's rows on the first streaming job after a probe; `change` the decoded group
    change (float16 runs, checked: float16, exactly the group, the right shapes; else `DeviceDropped`); `weights` the
    group's uploaded tensors (float32 runs) or `{}`; `merges` = `[{"round", "step", "t"}]` from the `merged` replies
    received for this job (`t`: host `loop.time()` on arrival).
  - `NetDevice.merge(rnd: int, tensors: dict, alpha: float) -> asyncio.Task | None`: None if the device is not alive;
    else a task that encodes `tensors` (`encoded_weights`, the probe's `half`), stores it under round `rnd`, logs a
    `sent` event (`what: "merge"`, `parts: {"weights": n}`) and sends the `merge` message. Each device's merge sends
    run in order (a task awaits the device's previous one). A send that fails is ignored (the device's next job fails).
  - `NetDevice.upload_keys: list[str] | None`: the group while a streaming job is pending, else None; the server's
    float32 upload check compares the upload's names with it as a set (sync and async: the check is unchanged).
  - `NetDevice.on_message` handles `merged` (round and step must be non-negative ints, else `bad_message`).
  - `StreamingCoordinator`: accepts `wait_for_devices=True`; `keep_from(rnd) = rnd - ceil(deadline_factor) - 1`;
    passes merges as a `StartSet` (one encode for every device); tracks the tasks `merge()` returns and cancels and
    awaits them when the run ends, before `run_end`.
  - `NetClient` (tests): streaming jobs (weights and optimizer state kept, merges applied before each part except in
    the first job after a probe, `merged` replies, group uploads relative to the reference), a `merge` handler.

- [ ] **Step 1: Write the failing tests** in `tests/host/test_streaming_net.py` (config: `S`-like streaming spiral,
  `target_seconds = 0.3`, `max_rounds = 4`, `fragments = 2`, `min_devices = 2`, real-time server from `test_net.start`):
  - `test_two_net_devices_stream`: two NetClients; `stopped_by == "max_rounds"`, `rounds == 4`; every `result` has a
    `group` equal to `round % 2`; between consecutive `eval`s only the tensors of `groups(c.weights, 2)[r % 2]` change
    (compare checkpoints of rounds 2, 3 and 4: `checkpoint_every = 1`); at least one `merge` event, each with
    `delay_s >= 0`; no `dropped`, no `upload_rejected`; exactly one `verify` per device, all `ok`.
  - `test_float16_stream`: the same with `weights = "float16"`, `compress_uploads = true`: no drops, merges logged,
    `sent` events with `what == "merge"` whose `parts` is `{"weights": n}`.
  - `test_a_float32_upload_of_every_param_is_refused` (Review Focus 4): a client that uploads all params on streaming
    jobs gets `upload_rejected` 422; the run still ends by `max_rounds`.
  - `test_a_float16_change_of_the_wrong_group_drops_the_device` (Review Focus 4): a client that uploads the other
    group's change is `dropped`; the run ends by `max_rounds`.
  - `test_a_dropped_device_downloads_again`: a client that answers its second streaming job with `error` `gpu_error`
    then behaves; the next message it gets after the error is a `probe`; the run ends by `max_rounds`.
  - `test_waits_for_min_devices`: start the run with one client connected and `min_devices = 2`; state is `waiting`
    and no `round_start` is logged until the second client joins; then it runs to `max_rounds`.
  - `test_merge_sends_end_with_the_run` (Review Focus 5): `NetDevice.merge` on a device whose socket send blocks
    forever; the run ends, no task is left pending (`asyncio.all_tasks()` holds only the test's), and no event is
    logged after `run_end`.
  - `test_bad_merged_messages`: `merged` with a missing, negative or non-int `step` or `round` is logged as
    `bad_message` and does not crash the run.
- [ ] **Step 2: Run them.** `python -m pytest -q -p no:logging tests/host/test_streaming_net.py -n 0`
  Expected: FAIL (`wait_for_devices` raises `simulated devices only`).
- [ ] **Step 3: Implement** the Interfaces above. In `_drop` of the engine: unless the reason is `deadline`, pop
  `_ready[did]` (a fresh download next). In `_run`: before `_t0`, with `wait_for_devices`, set state `waiting` and wait
  on `_wake` until `len(self.active) >= cfg.min_devices` or stop (then `stopped_by = "stop"`). In `_close`:
  `no_devices` only without `wait_for_devices`. `_one_job` passes `compress=self.compress` to `stream`. Delete
  `SIMULATED_ONLY` from the engine's checks.
- [ ] **Step 4: Run** `python -m pytest -q -p no:logging tests/host/test_streaming_net.py tests/host/test_streaming.py tests/host/test_server.py tests/host/test_net.py`
  Expected: PASS (stage 1's tests unchanged).
- [ ] **Step 5: Commit** `git commit -m "streaming: network devices (NetDevice.stream and merge, merged replies, waiting for devices)"`

### Task 3: `serve` and `lan_series` take streaming runs

**Files:**
- Modify: `host/serve.py`, `scripts/lan_series.py`, `host/experiments/replay.py`, `host/experiments/config.py`
  (`SIMULATED_ONLY` becomes `NO_REPLAY = 'replay does not support mode = "streaming" (merge steps are not replayed)'`)
- Test: `tests/host/test_streaming.py` (replace `test_real_device_tools_refuse_streaming`)

- [ ] **Step 1: Write the failing tests:** `test_replay_refuses_streaming` (replay and compare raise `ValueError`
  matching "replay does not support"); `test_lan_series_takes_streaming_variants` (`variants(RunConfig(), ["streaming,fragments=4"], 2)`
  gives one config with `mode == "streaming"`, `fragments == 4`, `min_devices == 2`).
- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_streaming.py -k "replay_refuses or lan_series_takes" -n 0`
  Expected: FAIL.
- [ ] **Step 3: Implement:** drop the refusals in `serve` and `variants`; replay raises `NO_REPLAY`.
- [ ] **Step 4: Run** `python -m pytest -q -p no:logging tests/host/test_streaming.py tests/host/test_serve.py tests/host/test_lan_series.py`
  Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "serve and lan_series take streaming runs; replay still refuses them"`

### Task 4: The runtime reads, uploads and merges one group

**Files:**
- Modify: `device/runtime.js`
- Test: `device/tests/runtime.test.js`

**Interfaces:**
- Produces:
  - `readWeights(names?: string[]) -> Map` and `readChanges(names?: string[]) -> Map`: only those params (state_dict
    names), in graph order; no argument: every param, as today.
  - `merge(tensors: Map<state_dict, Tensor>, alpha: number) -> Promise`: each tensor (float32, or wire float16 with or
    without planes) must be a param of the graph with its shape, else it throws before any GPU work. Sets each param
    to `alpha × own + (1 − alpha) × merged` (computed in double, stored float32); when `start` buffers exist (float16
    runs) the merged values become that param's start, so `readChanges` is relative to them. Optimizer state untouched.

- [ ] **Step 1: Write the failing tests** (spiral fixture, `fixtures/ir/spiral_mlp`):
  - `readWeights and readChanges take a list of names`: after a chunk, `readWeights([a])` equals `readWeights().get(a)`
    and holds only `a`; float16 weights set, `readChanges([a])` holds only `a`.
  - `merge blends the named params and leaves the others`: weights set, one chunk trained, `merge(new Map([[a, g]]),
    0.25)`; `readWeights().get(a)` equals `0.25 × own + 0.75 × g` element by element (`Math.fround`), every other param
    unchanged.
  - `merge makes the merged values the reference`: float16 weights set, chunk trained, merge `a` with float16 `g`
    (`alpha = 0.5`); `readChanges([a])` decodes to `readWeights([a]) − g` within float16 precision.
  - `merge keeps the optimizer state`: AdamW graph (`gpt_tiny_adamw`): two chunks with a merge of `alpha = 1` between
    equal two chunks with none (losses identical).
  - `merge refuses an unknown name or a wrong shape` (throws, weights unchanged).
- [ ] **Step 2: Run** `npm test -- --test-name-pattern "names|merge"` in `device/`
  Expected: FAIL (`merge` is not a function).
- [ ] **Step 3: Implement** as in the Interfaces (`shortcut:` comment on the CPU blend).
- [ ] **Step 4: Run** `npm test` in `device/`
  Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "runtime: read or upload one group of params, and merge one"`

### Task 5: The device agent streams and merges mid-job

**Files:**
- Modify: `device/agent/agent.js`, `device/agent/worker.js`
- Test: `device/tests/agent.test.js`

**Interfaces:**
- Consumes: Task 4's `readWeights(names)`, `readChanges(names)`, `merge(tensors, alpha)`.
- Produces: `Agent.arrived(msg) -> boolean`, called by the worker for every host message as it arrives: handles
  `prefetch` and `merge` at once (returns true: not queued); for `probe` and `welcome` discards held merges and returns
  false (queued as today). The worker becomes `if (!agent.arrived(msg)) chain = chain.then(() => agent.handle(msg))`.

- [ ] **Step 1: Write the failing tests** (the fake runtime gains `merge(tensors, alpha)` logging `merge <round>` and
  `readWeights(names)` / `readChanges(names)` recording `names`):
  - `a streaming job trains from the current weights and uploads only its group`: probe, then
    `job {stream: true, group: [a], round: 3}` (round ≠ the probe's): `result` for round 3, `readWeights` called with
    `[a]`, no new probe needed; a second streaming job also runs.
  - `a merge is applied before the next part, and acknowledged`: probe, first job, then a merge arrives, then a
    two-part streaming job: the log shows `merge 4` before the first `run-start`; `merged {round: 4, step: 0}` is sent
    before the job's `result`.
  - `merges wait for the first job after a probe`: a merge arriving during the first job is applied in the next job,
    not between the first job's parts.
  - `a merge that arrives after a probe message but before the queue reaches it is kept; one before it is dropped`
    (Review Focus 1): `arrived(merge 1)`, `arrived(probe)`, `arrived(merge 2)`, then the handles: only `merge 2` is
    applied.
  - `a streaming job with nothing to stream from is answered no_weights` (no probe yet, or after a `gpu_error`).
  - `a failed merge download stops streaming until the next probe` (Review Focus 3): the merge object always fails its
    hash: `error` `hash_mismatch` for the job's round, nothing uploaded; the next streaming job gets `no_weights`; after
    a probe, streaming works again.
  - `a refused streaming upload is not an error and streaming goes on` (Review Focus 2): upload rejects once; no
    `error` sent; the next streaming job runs.
  - `float16 streaming jobs upload the group's change`: `result_kind: "change"`: `readChanges` called with the group.
- [ ] **Step 2: Run** `npm test -- --test-name-pattern "stream|merge"` in `device/`
  Expected: FAIL.
- [ ] **Step 3: Implement.** Agent state: `merges` (queued `{round, alpha, promise}`; the download starts in
  `arrived`), `streamFrom` (true after a probe succeeds; false at probe start, on any reported error and on `welcome`),
  `holdMerges` (true after a probe; cleared when the next job ends). In `#job`: a `stream` job without `streamFrom`
  throws code `no_weights`; else before each part (unless held) apply queued merges in order (`await` the download,
  `runtime.merge`, send `merged` with the steps trained so far); the upload uses `msg.group` with `readWeights` or
  `readChanges`; `samples` counts the probe's rows only in the first job after a probe. Worker: `arrived`, hello
  `protocol: 6` (Task 1).
- [ ] **Step 4: Run** `npm test` in `device/`
  Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "agent: streaming jobs with merges applied between chunk parts"`

### Task 6: End to end: Chrome clients stream through the real host

**Files:**
- Create: `configs/spiral-e2e-stream.toml` (as `spiral-e2e-f16.toml`, plus `mode = "streaming"`, `fragments = 2`,
  `target_seconds = 1.0`, `deadline_factor = 8.0`, `max_rounds = 6`)
- Modify: `device/e2e/e2e.test.js`

- [ ] **Step 1: Write the test** `two Chrome clients stream the spiral (protocol 6): float16 changes of one group a
  round, merges mid-job`: host `--once` on that config, two pages. Asserts: exit 0; `stopped_by == "max_rounds"`;
  no `dropped`, no `upload_rejected`; every `result` has `group == round % 2`; at least one `merge` event per device;
  each `uploaded` event's `bytes` is less than 70% of a full change set's (one group of the spiral); two `verify`
  events, both `ok`; the last `eval` loss below the first. Print the merge delays.
- [ ] **Step 2: Run** `npm run test:all` in `device/`
  Expected: PASS (all e2e tests, the new one included).
- [ ] **Step 3: Commit** `git commit -m "e2e: two Chrome clients stream the spiral through the real host"`

### Task 7: On the LAN, and the docs

**Files:**
- Modify: `docs/benchmarks.md`, `docs/plans.md`, `docs/assumptions.md`, `docs/issues.md`, `docs/future.md`,
  `CLAUDE.md`

- [ ] **Step 1: Run** on the PC (host and RTX client) + the Mac (headless client):
  `python -m scripts.lan_series configs/nanogpt-baby-lan.toml --variants "streaming,fragments=2" "streaming,fragments=4" --devices 2 --repeat 2 --seconds 600 --runs runs/lan-baby/stream`
  Expected: four runs, no drops; every join check passes.
- [ ] **Step 2: Write up** in `docs/benchmarks.md`, next to the 2026-12-25 PC alone and sync rows: time to validation
  1.50 / 1.47 / 1.45, best validation and test loss, steps per round per device, MB down and up, median merge delay,
  the gap between a device's jobs. The verdict: does streaming beat the PC alone by at least 10% to 1.45 with a best
  loss no higher, and does it beat sync?
- [ ] **Step 3: Docs.** `plans.md` checklist (stage 1 and 2); `assumptions.md` (Assumed: this plan's Decisions);
  `issues.md` (streaming risks: the "simulated only" line goes, add the CPU blend and the no-prefetch gap);
  `future.md` (Streaming DiLoCo entry: built, with the LAN result); `CLAUDE.md` (one line on `mode = "streaming"`).
- [ ] **Step 4: Commit** `git commit -m "streaming on the LAN: Baby GPT on PC + Mac; docs"`
