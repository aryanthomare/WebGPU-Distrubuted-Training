# Protocol spec

**Status:** draft v0 (protocol 6). **Host side:** M7 Coordinator (Python). **Device side:** M8 Device agent (JS).
**Also used by:** M9 Dashboard. Tensor bytes: [encoding.md](encoding.md). Graph: [ir.md](ir.md).

## New choices this draft makes (review these)
Everything else follows decisions already in [docs/assumptions.md](../docs/assumptions.md).
1. **Heartbeat uses WebSocket protocol pings,** not JSON messages. The host sends a ping frame every 5 s and the
   browser answers automatically. There are no `ping`/`pong` JSON messages.
2. **The graph ID travels in every `probe`,** so a device fetches the graph the first time (or if it ever changes)
   and otherwise uses its cached copy.
3. **Per-step losses come back in `result`** (one number per local step), because they're cheap and useful research data.
4. **A failed download is retried once,** then reported as an `error`; the host drops the device from that round.
5. **Uploads have a size cap:** the expected weights size plus 10% plus 4 KiB (header slack for a tiny model's change
   set), applied after a gzip upload is inflated. Anything bigger gets `413`.

## Endpoints (one host process, HTTPS, port 8443 by default)
| Path | What |
|---|---|
| `GET /` | the device page (the agent and runtime worker) |
| `GET /dashboard` | the dashboard page |
| `WSS /ws` | one control WebSocket per device or dashboard, JSON text messages |
| `GET /obj/<sha256>` | an immutable bulk object: graph JSON or a tensor set. `Cache-Control: immutable`; gzip-compressed when it helps (below) |
| `POST /upload/<round>` | a device uploads its result (a tensor set: its weights, or its change when the `job` says so). Header `X-Session-Token` |

Bulk objects are addressed by content ID = lowercase hex SHA-256 of their bytes. The device hashes every download
and the host hashes every upload ([assumptions.md](../docs/assumptions.md)).

**Compression (protocol 2: gzip; protocol 3: zstd).** When the host stores a bulk object it also compresses it with
gzip (level 1) and with zstd (level 3) and keeps each compressed copy only if it is at least 10% smaller than the raw
bytes. `GET /obj/<id>` sends the zstd copy with `Content-Encoding: zstd` when one is kept and the request's
`Accept-Encoding` includes `zstd`; otherwise the gzip copy with `Content-Encoding: gzip` when one is kept and `gzip` is
accepted; otherwise the raw bytes. The content ID is always the SHA-256 of the uncompressed bytes, which is what a
client hashes (browsers decompress before the page sees the body). Uploads are not compressed, except a float16 run's
change uploads with `compress_uploads` (gzip, protocol 5; "job" below).

**Shuffled tensor sets (protocol 3).** The tensor sets the host serves (weights, probe batches, chunk parts) store their
float32 tensors byte-shuffled ([encoding.md](encoding.md), "Byte shuffle"), which is lossless and compresses better.
Devices upload float32 sets unshuffled; change sets (float16) go up as byte planes (protocol 5).

**Float16 weights (protocol 4).** In a run with `[network] weights = "float16"` the weights set of a `probe` holds its
params as float16 tensors ([encoding.md](encoding.md), "Float16"): tensors whose values are all exactly float16 values
travel as wire float16 (the set is version 2), as 2 byte planes (`"shuffle": 2`, protocol 5). A device decodes them to
float32 as for any other set. In a float32 run the weights are sent as before.

## Messages
Every WebSocket message is a JSON object with a `type` field. Unknown fields are ignored, so fields can be added
without a version change. Unknown `type` values are logged and ignored.

### Joining
**`hello`** (device → host, first message)
```json
{"type": "hello", "role": "device", "protocol": 6,
 "device_id": "3f2c…", "name": "MacBook",
 "gpu": {"vendor": "apple", "architecture": "metal-3", "description": "Apple M2", "is_fallback": false},
 "limits": {"max_buffer_size": 4294967296, "max_storage_buffer_binding_size": 4294967292},
 "machine": {"platform": "macOS", "cores": 8, "memory_gb": 8, "user_agent": "…"},
 "cache_bytes": 1073741824,
 "matmul_inputs": "float32",
 "refusal": null}
```
`matmul_inputs` (optional): `"bfloat16"` when the device rounds the inputs of every `mm`, `addmm` (not its bias) and `bmm`,
split-K's partial matmuls included, to bfloat16 (round to nearest even) and sums and outputs them in float32; `"float32"`
otherwise. Absent means `"float32"` (every browser device). The host records it, shows it on the dashboard and checks the
device against M3 with the same rounding. Any other value is refused (`"reason": "matmul_inputs"`), since M3 couldn't check
it. The native iPhone app (M12) sends `"bfloat16"` (or `"float32"` when forced, or without Metal 4 tensor ops), reports
`machine.platform: "iOS"` and `machine.user_agent: "wgdt-ios/<app version>"`, and takes its `gpu` and `limits` from Metal.
`cache_bytes` (protocol 3) is the memory the device will spend on keeping weights between jobs (see "Weights
cache"): a non-negative integer; missing or invalid counts as 0. The device page uses Chrome's JS heap limit / 4,
else `navigator.deviceMemory` / 8, else 256 MB.
`refusal` is `"no_webgpu"` or `"fallback_adapter"` when the device can't train (then `gpu` may be `null`). It still says
`hello`, so the dashboard can show why it was refused.

**`welcome`** (host → device)
```json
{"type": "welcome", "protocol": 6, "accepted": true, "session_token": "9b1e…", "run": {"name": "spiral-01", "state": "waiting"}}
```
On refusal: `"accepted": false, "reason": "no_webgpu" | "fallback_adapter" | "protocol_version" | "matmul_inputs"`, and the host closes the socket.

A reconnecting device sends a new `hello` with the same `device_id` and gets a new `session_token`. It takes part from
the next round's `probe`.

### One round (probe → size → train → average)
**`probe`** (host → every device in the round)
```json
{"type": "probe", "round": 12, "graph_id": "a1…", "weights_id": "c4…", "batch_id": "e7…", "hyper": {"lr": 0.1}}
```
The device fetches anything it doesn't have cached (`/obj/<id>`), runs **one step** on the probe batch, and keeps the
resulting weights on the GPU.

**`probe_result`** (device → host)
```json
{"type": "probe_result", "round": 12, "gpu_ms": 3.1, "loss": 0.94,
 "matmul": {"kernel": "reg8x4", "tiled_ms": 44.0, "reg8_ms": 40.0, "reg8x4_ms": 34.0, "remembered": false}}
```
`matmul` (optional): the matmul kernel this device runs the graph with: `tiled`, `reg8` or `reg8x4`. `tiled_ms` / `reg8_ms` /
`reg8x4_ms` are the median step times it timed: all `null` when the kernel was forced or the choice was remembered from an
earlier load (`remembered: true`), and one `null` when that kernel failed to compile. `reg8x4_ms` is optional (2027-01-01;
a device that times only `tiled` and `reg8`, such as the iPhone app, leaves it out). Absent for a graph with no matmuls and no convolutions that run as matmuls. The host only records it.
The host times `probe` sent → `probe_result` received. Together with the previous round's chunk timing, this fits
"round time = fixed cost + per-sample cost × samples" and sizes the chunk ([assumptions.md](../docs/assumptions.md)).

**`job`** (host → device), in a float32 run:
```json
{"type": "job", "round": 12, "chunk_ids": ["f9…", "0b…"], "steps": 40, "hyper": {"lr": 0.1}}
```
and in a float16 run (protocol 4; `upload_encoding` with `compress_uploads`, protocol 5):
```json
{"type": "job", "round": 12, "chunk_ids": ["f9…", "0b…"], "steps": 40, "hyper": {"lr": 0.1}, "result_kind": "change",
 "upload_encoding": "gzip"}
```
`result_kind` (protocol 4) is absent in a float32 run: the device uploads its final weights. It is `"change"` in a
float16 run: the device uploads the **change**, its final params minus the params it was sent at `probe` (computed in
float32 on the device), as a tensor set whose every tensor is wire float16 with its own `scale_exp`
([encoding.md](encoding.md), "Float16"), stored as 2 byte planes (`"shuffle": 2`, protocol 5; the host accepts it either
way). `upload_encoding` (protocol 5) is present only in a float16 run with `[network] compress_uploads = true`, and is
`"gzip"`: the device gzips the set before uploading it (below). A device that does not know the value uploads the set
uncompressed. The change holds exactly the graph's params (BatchNorm's running statistics included; no consts, no optimizer state),
each in its own shape. The host adds it to its master weights.
`hyper` has one value per `hyper` input of the graph. A graph with dropout (version 4) also has an integer `seed`, in
the int32 range and the same in the round's probe and job, e.g. `{"lr": 0.001, "seed": -1834712207}`.
`steps` = chunk rows ÷ B. The chunk comes in **parts**, in order: each part is a tensor set of whole batches, at most
2 MiB uncompressed (a single batch if one batch is bigger), so a small chunk is one part. The device runs `steps` steps
over the parts in order, **continuing from its probe weights**, and fetches the next part while it trains the current
one (prefetch), so download and training overlap.

The device then uploads its result (its final weights, or its change if `result_kind` says so): `POST /upload/12` with `X-Session-Token` and the tensor set as the body.
With `upload_encoding: "gzip"` the body is the set as one gzip member (`CompressionStream("gzip")`) and the request
says `Content-Type: application/gzip`; the host inflates it before anything else, under the size cap, and everything
after (decode, checks, the content ID) uses the inflated set. Not `Content-Encoding`: the host's HTTP server would
inflate that itself, outside the cap. Any other `Content-Type` is taken as the set itself.
The response is `{"id": "<sha256>"}` (of the inflated set).

**`result`** (device → host)
```json
{"type": "result", "round": 12, "weights_id": "b2…", "samples": 328, "losses": [0.91, 0.88, "…"], "gpu_ms": 118.4}
```
`samples` counts probe + chunk (here 8 + 320). `losses` has one entry per chunk step, across all parts in order;
`gpu_ms` is the sum over the parts. The host times `job` sent →
`result` received (this whole-round time drives sizing), waits for every device still in the round, then averages
in device-ID order. A server optimizer applies to the trained params only: BatchNorm's running statistics are always the
plain average, and a running variance that rounding or a stale change would take below 0 is set to 0.

### Weights cache (protocol 3)
A device keeps the weights of its latest `probe`, with their content ID, **if** that weights object is at most the
`cache_bytes` it reported (the object's size as served, uncompressed). It keeps at most one. When a later `probe`
names the same `weights_id`, the device uses its copy and doesn't download it.

The host follows the same rule to know what a device downloaded: it remembers the last `weights_id` it sent on a
connection and whether that object fit the device's `cache_bytes`. A `welcome` starts a connection with nothing
cached on either side. The host still serves the object, so a device that lost its copy can always fetch it; only the
host's byte counts (`sent` events) would then be low.

### Errors
**`error`** (device → host)
```json
{"type": "error", "code": "unsupported_ops", "round": 12, "message": "…", "detail": {"ops": ["aten.foo.default"]}}
```
| `code` | When | Host response |
|---|---|---|
| `unsupported_ops` | the graph uses ops this runtime lacks | exclude the device from the run; show it on the dashboard |
| `hash_mismatch` | a download failed its hash check twice | drop the device from this round; its chunk returns to the pool |
| `gpu_error` | the GPU device was lost or out of memory | drop it from this round; it may rejoin |
| `limit_exceeded` | an object is too big for this device's GPU limits, or the page ran out of memory (see below) | drop it from this round; logged (the host should never cause this) |
| `no_weights` (protocol 6) | a streaming `job` arrived and the device has nothing to stream from (no probe since its last error) | drop it from this round; the host sends it a `probe` before its next job |
| `non_finite` (protocol 4) | after training, a weight or the change is NaN or infinity, or the change cannot be put in float16 (a value above 65,504 after scaling) | drop it from this round; its chunk returns to the pool; logged. It does not upload |

### Run state
**`run_state`** (host → devices and dashboards, whenever it changes)
`{"type": "run_state", "state": "waiting" | "running" | "paused" | "stopping" | "done", "round": 12}`

`done` means this run is over. The host may start another run on the same connections (a dashboard's `new_run` or
`continue`): a device stays connected and takes part when the next run's `run_state` arrives, and a new run counts
rounds from 1 again. A device stops reconnecting only when the host closes its connection with close code **4000**
(the host quit) or **4001** (the same device ID connected again elsewhere); any other disconnect, including one between
runs, reconnects.

## Async mode
A run config with `mode = "async"` (docs/superpowers/specs/2026-11-10-async-design.md) uses the same messages and
endpoints; only the meaning of the round number changes:
- Each device runs its own cycle (`probe` → `probe_result` → `job` → upload → `result`, then the next `probe`) without
  waiting for other devices. There is no shared round.
- The `round` field of `probe`, `probe_result`, `job` and `result`, and the `/upload/<round>` path, carry the **job
  number**: unique within a run, increasing, never shared by two devices. The host accepts an upload only for the
  uploading device's current job (as before: a device's own pending exchange), so an upload for another device's job
  is refused with 409.
- `run_state.round` carries the host's current **version** (the number of updates applied).
- The device agent needs no change: it already echoes the `round` it was sent.

**`prefetch`** (host → device, protocol 3, async mode)
```json
{"type": "prefetch", "round": 13, "batch_id": "e7…", "chunk_ids": ["f9…", "0b…"]}
```
Sent while the device trains a job: `round` is the device's **next** job number, whose probe batch and chunk the host
has already chosen. The device downloads `batch_id` and the **first** of `chunk_ids` in the background and holds them
in memory; the later `probe` and `job` for that job number name the same IDs, so those downloads are already done.
The device never answers a `prefetch`, and a prefetch that fails or hasn't finished is not an error: the job fetches
what it lacks. A device holds the prefetch of one upcoming job: a new `prefetch` replaces any held data except what
belongs to the job it is running. A `welcome` empties it. If the host never starts that job (the device left, or the
run ended) nothing more is sent.

The run log's events (`job_start`, `apply`, ...) are not part of the protocol.

## Streaming mode (protocol 6)
A run config with `mode = "streaming"` (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md): each device
trains job after job from its own weights and optimizer state, round `r` averages one group of the model's params
(`r mod F`), and the host sends that group back to every device as a `merge`, which the device blends in while it
keeps training.
- A device's first job in a connection, in a run, or after it was dropped starts with a `probe`, as in sync mode (the
  download: weights, probe batch, one step).
- **`job`** in a streaming run adds `"stream": true` and `"group"`, the state_dict names of the params to upload:
  ```json
  {"type": "job", "round": 12, "chunk_ids": ["f9…"], "steps": 40, "hyper": {"lr": 0.001}, "stream": true,
   "group": ["wte.weight", "h.0.attn.c_attn.weight"], "result_kind": "change"}
  ```
  The device trains from its current weights and optimizer state (its last probe's, plus every job and merge since),
  with no probe for this round; `round` is the round that averages the group and need not be its probe's. It uploads
  only the group's params: their weights (a float32 run), or with `result_kind: "change"` their change since its
  **reference** for each tensor (the values it was last sent for it, by the probe or by a merge). Encoding, gzip,
  `result` and the upload responses are as in a sync job; a float32 streaming upload must hold exactly the group's
  params, else `422`.
- **`merge`** (host → device):
  ```json
  {"type": "merge", "round": 11, "weights_id": "c4…", "alpha": 0.5}
  ```
  `weights_id` is a tensor set of one group's params, encoded as a probe's weights (a float16 run: float16 where
  exact). The device downloads it at once and, before the next chunk part of a streaming job, sets each of its tensors
  to `alpha × own + (1 − alpha) × merged` and makes the merged values that tensor's reference. Optimizer state is not
  touched. Merges are applied in the order they arrive. Merges that arrive before the first job after a probe has
  ended wait until it ends (that job is checked against M3). A `probe` or `welcome` discards the merges that arrived
  before it.
- **`merged`** (device → host), sent as each merge is applied: `{"type": "merged", "round": 11, "step": 120}`;
  `step` is the steps of the running job trained before it. The host logs the delay from the round's last upload.
- A merge download that fails twice is reported as `error` `hash_mismatch` with the running job's round, and the
  device takes no streaming job until its next probe (its reference no longer matches the host's).
- **Cut-off:** a streaming job still running `deadline_factor × target_seconds` after its round's start is no longer
  wanted: its upload gets `409`. The device keeps its weights and takes the next job.
- `run_state.round` carries the number of rounds closed.

## Upload responses
| Status | When |
|---|---|
| `200 {"id": …}` | stored |
| `401` | unknown session token |
| `409` | the round isn't the current one, or this device isn't in it |
| `413` | bigger than the expected weights size + 10% + 4 KiB, or (gzip) inflates past it |
| `422` | not a valid tensor set, or (a weights upload) its tensors don't match the graph's params, or (gzip) not exactly one complete gzip member (corrupt, truncated, trailing bytes) |

A change upload (protocol 4) whose float16 data is non-finite (infinity or NaN patterns) does not decode: the upload
is answered `422`. The device reports nothing to the host (its page shows the refused upload) and sends no `result`,
so the host drops it from the round at the round's deadline (async: the job's), like any device that misses it.
A change that decodes is stored and checked when its `result` arrives: it must be wire float16, with exactly the
graph's params, each in its shape. One that is not (a float32 set, say) drops the device from the round then. Either
way the run goes on.

Rejected uploads are logged as events.

## Timeouts and dropoffs
- **Heartbeat:** a WebSocket ping every 5 s. A device that misses a pong is disconnected.
- **Deadline:** each phase (probe and job) must finish within the round deadline (default 3 × the target round time).
  A device that misses it, disconnects, or sends `error` is dropped from the round. Its chunk samples return to the pool.
- Late messages for an old round are ignored and logged.
- The host keeps the current and previous round's objects available; older objects are deleted (checkpoints live on disk).

## Dashboard
**`hello`** with `"role": "dashboard"` → `welcome` (no token), then:
- host → dashboard: one **`snapshot`** (`run`, `devices`, `history` of past events), then an **`event`** for every new
  event: `{"type": "event", "event": { … }}`, where the inner object is an `events.jsonl` line (M11). Since build
  step 5e those lines are compact (`probe`/`job` carry `n_samples` and `samples_at`, `result` carries `n_losses`,
  `first_loss`, `last_loss` and `losses_at`; the lists themselves are in the run folder's binary files), so they are
  sent as they are. A line that still has the old long lists (`samples`,
  `losses`) is summarized: `samples` becomes `n_samples` and `losses` becomes `n_losses` and `last_loss`.
  `history` uses the same form.
  `run` = `{name, state, round, join_url, batch_size, min_devices, max_rounds, target_seconds, view}`;
  `devices` = the connected devices `[{device_id, name, gpu}]`. Dashboards also receive every `run_state`.
- Among the events, **`sent`** (host-side only; devices never see it) is logged when the host sends a device its
  `probe` or `job` message: `{"event": "sent", "round": 3, "device": "…", "what": "probe", "bytes": 9620,
  "parts": {"weights": 3100, "batch": 6520}}`. `what` is `probe` or `job`; `parts` gives the size in bytes of each
  object the message points to (`probe`: `weights`, `batch`, and `graph` on the first probe sent over a connection;
  `job`: `chunk`, the parts' total); `bytes` is their sum, uncompressed. `wire_bytes` (protocol 2) is the same total as
  sent over the network, counting the gzip copy for objects that have one. It is what the device is about to download,
  logged when the message goes out (the downloads themselves are not logged).
- dashboard → host: **`stop`** `{"type": "stop", "force": false}`: stop after the current round (final checkpoint);
  `force: true` abandons the current round. Either way the host stays up for another run.
- dashboard → host: **`new_run`** `{"type": "new_run"}`: a fresh run with the same config (new weights, new run folder).
  During a run it first stops that run after its current round (as `stop`), then starts the new one.
- dashboard → host: **`continue`** `{"type": "continue", "rounds": 20}`: once a run is `done`, resume it from its latest
  checkpoint in the same folder and run exactly `rounds` more rounds (an integer, 1 to 100000), with the
  config's early stops (`target_accuracy`, `target_loss`, `patience`) off. Refused during a run, without a checkpoint, or with a bad `rounds`; a refusal is logged as
  `bad_message` while a run's log is open (after `done` the run's log is closed, so it just does nothing).
- dashboard → host: **`min_devices`** `{"type": "min_devices", "value": 3}`: devices needed (an integer, 1 to 1000).
  During a run it applies at once, logged as an event `min_devices` `{round, value, was}`: a waiting run starts once
  that many devices are in; a running one pauses at the end of its round (async: stops handing out jobs) while fewer
  are. An async run keeps the `buffer` it started with, also when continued. The value also holds for the runs after this one until the host
  quits (then the config's value is back). A bad `value` is refused as `bad_message`. `paused` events carry `need`.
- When a run starts (`new_run` or `continue`), every dashboard receives a fresh **`snapshot`** for that run and rebuilds
  from it. `run` also carries `checkpoint` (the latest checkpoint's round, or `null`), so the page knows whether
  Continue is possible, and `config_max_rounds` (the config's own `max_rounds`, the default for Continue's rounds).

## Example round (two devices)
```
host → A, B   probe{round 12}            A, B fetch weights + probe batch, run 1 step
A → host      probe_result{gpu_ms 3}     host: A fast  → chunk 320 rows (40 steps)
B → host      probe_result{gpu_ms 19}    host: B slow  → chunk  64 rows ( 8 steps)
host → A, B   job{...}                   fetch chunk parts (next while training current), POST /upload/12
A, B → host   result{...}                host waits for both, averages in device-ID order, logs
host → A, B   probe{round 13} ...        the host evaluates round 12's weights while round 13 trains
```

**Out of memory on the device (protocol 3).** If a `probe` fails with an allocation error while fetching or decoding
(a JavaScript `RangeError`), or the GPU runs out of memory while the weights are set (their upload, float16 decode and
start copy), the device drops its cached weights and any prefetched data and runs the probe once more.
A second failure, or one during a `job`, is reported as `limit_exceeded`.

## Tests
M7 is tested with simulated Python devices that speak this protocol and train with M3, including: joining and
refusal; a full round; a device that disconnects mid-round (its chunk returns to the pool); a late `result` (ignored);
bad uploads (401 / 409 / 413 / 422); a hash mismatch; `unsupported_ops`; the dashboard `stop`, `new_run` and `continue`.
M8 is tested against a stub host that replays recorded messages.

## Versioning
`protocol` in `hello`/`welcome` is 6. It changes only when an existing message's meaning changes. Adding fields or
new message types doesn't change it (unknown ones are ignored). Version 2: `job` carries `chunk_ids` (the chunk in
parts) instead of `chunk_id`, and `/obj` may be gzip-encoded. The host refuses a device on another version
(`protocol_version`). Version 3: tensor sets from the host may be byte-shuffled, `/obj` may be zstd-encoded, `hello`
carries `cache_bytes` and both sides follow the weights-cache rule, and the host may send `prefetch`; device pages come from the host, so a reload picks up the matching version.
Version 4: a `probe`'s weights set may hold float16 tensors (a float16 run), the `job` may carry `result_kind: "change"`
(the upload is then a change set, not weights), and the error code `non_finite` exists. Float32 runs differ from version
3 only in the number.
Version 5: float16 tensors in a float16 run's sets travel as 2 byte planes (`"shuffle": 2`, [encoding.md](encoding.md)),
which a version-4 page cannot decode; the `job` may carry `upload_encoding: "gzip"`, and uploads may be gzip
(`Content-Type: application/gzip`). Float32 runs differ from version 4 only in the number.
Version 6: streaming mode's `job` fields (`stream`, `group`), `merge`, `merged` and the error `no_weights`. Sync and
async runs differ from version 5 only in the number.
