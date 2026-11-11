# Less waiting on the network: design

Date: 2026-11-10. Status: written, awaiting review. Branch: `network`.

## Goal
Devices spend less time waiting on downloads, with **bit-identical data and weights**: every transform is
lossless, and every job trains on exactly the samples the host logs, from the newest weights at the moment it
starts (no speculative start). Total bytes drop as a side effect.

**Done when:** the measures below are built and tested, and `docs/benchmarks.md` has a "Network" table per job for
`nanogpt-baby` and `nanogpt-char` (wire bytes down and up, async weights-cache hit rate, time from `job_start` to
the probe result), before and after, from the async end-to-end run and a simulated async run; LAN times when the
user runs them.

## What a job moves now (measured 2026-11-10, baby GPT, a 200-step job of 2,400 windows)
| Transfer | Today | Best lossless measured |
|---|---|---|
| Weights down (3.2 MB) | raw (gzip saves < 10%, so it isn't kept) | 85.8% with byte-shuffle + zstd level 3 |
| Weights up (3.2 MB) | raw | ~95% with byte-shuffle + gzip (the only compressor browsers have) |
| Token chunk (1.23 MB raw, int32 `x` + `y`) | 0.54 MB gzip | 0.13 MB zstd (zstd also finds that `y` repeats `x`) |

Sending weights as a difference from the device's previous copy (XOR) doesn't help: AdamW changes every mantissa
bit (85.4%). So weights only shrink ~15% losslessly; the bigger levers are not sending them twice and hiding data
downloads behind training.

## 1. Weights cache on the device
- The agent keeps the last weights it decoded and their content id. A `probe` naming the same `weights_id` reuses
  them: no download.
- The device caches only if the weights set's size ≤ its `cache_bytes` (section 3). The host applies the same rule:
  each network device remembers the last weights id it sent and whether that set fits, so on a repeat its `sent`
  event leaves the weights out (`cached: true`) and byte counts stay exact.
- Hits in async mode when a device starts its next job before an update is applied, and when a dropped job's
  device retries from the same version. Sync rounds change the weights every round, so no hits there.

## 2. zstd downloads
- The object store keeps a zstd copy (level 3, `compression.zstd`, Python 3.14 standard library) next to the gzip
  copy, each only if it is ≤ 90% of the raw size (the existing rule), compressed on the worker thread.
- `GET /obj/<id>` serves zstd when the request's `Accept-Encoding` contains `zstd`, else gzip when it contains
  `gzip`, else raw. Browsers decode `Content-Encoding` themselves; desktop Chrome sends zstd, others fall back.

## 3. Byte-shuffled float tensors (encoding change)
- The host encodes float32 tensors in every tensor set it serves (weights, probe batches, chunk parts) as 4 byte
  planes: all first bytes of the tensor's values, then all second bytes, then the third, then the fourth. The
  tensor's header entry gets `"shuffle": 4`; `nbytes` is unchanged.
- Decoders (Python `decode_tensor_set`, JS `decodeTensorSet`) undo it, so values are bit-identical. Encoding stays
  deterministic (shuffled sets have their own content ids).
- Devices upload unshuffled sets (browser gzip gains ~4% from it); the host decodes both forms.

## 4. Prefetching the next job's data (async mode)
- When the host sends job j's `job` message, it reserves the device's next job, j + 1: takes its probe batch
  (`batch_size` samples) and chunk from the pool, sized with the existing sizing code from job j's probe and the
  device's history (`last_chunk`), encodes them into the store under job number j + 1, and sends
  `prefetch {round: j + 1, batch_id, chunk_ids}`.
- The device fetches the probe batch and the **first** chunk part in the background and holds them in memory by
  content id. Later parts stream one part ahead during training, as today. At most one job's prefetch is held; a
  new `prefetch` replaces it. `prefetch` is handled at once, outside the one-message-at-a-time queue.
- Job j + 1 runs as today (`job_start`, `probe`, `job`, `result`) and names the prefetched ids, so those come from
  memory; only the weights may download (or come from the cache). The log records its samples as usual, so replay
  stays exact. A device's first job is sized as today; later chunks are sized one probe earlier than without
  prefetch.
- A reservation counts as in flight: a checkpoint gives its samples back at the front of the pool, and the store
  keeps its objects. When the device drops or leaves, or the run ends, the reservation is cancelled, its samples go
  back to the pool once, and the log records `discarded {job, device, reason: "unused_prefetch"}`.
- Sync mode is unchanged.

## 5. Memory on the device
- **Budget:** at `hello` the device reports `cache_bytes`: Chrome's `performance.memory.jsHeapSizeLimit / 4` where it
  exists, else `navigator.deviceMemory` GB / 8, else 256 MB (iOS tabs are killed at roughly 1-1.5 GB).
- **Prefetch is bounded by design:** a probe batch plus one chunk part (parts are ≤ 2 MiB unless one batch is
  bigger), about 4 MiB.
- **Failure path:** an allocation error (`RangeError`) while fetching or decoding drops the cache and any prefetch and
  retries once; a second failure reports `limit_exceeded`, which already drops the job without removing the device.
- Nothing is written to disk; the device keeps no dataset copy beyond one job's prefetch. GPU memory is unchanged
  (planned at graph load against the adapter's limits).

## 6. Protocol and encoding (spec changes, confirmed 2026-11-10)
- **`spec/encoding.md`:** the `shuffle` header field and its decoding rule.
- **`spec/protocol.md` → protocol 3:** the `prefetch` message; `hello.cache_bytes`; the weights-cache rule both sides
  follow; zstd in `GET /obj` negotiation; the memory failure path. The host refuses protocol < 3 (the device page
  comes from the host, so a reload updates it).
- **Run log:** `sent` gets `what: "prefetch"` and `cached: true` for skipped weights; `discarded` gets
  `unused_prefetch`. The dashboard's live map shows "↓ prefetch" packets.

## 7. Testing
- Encoding: shuffle round trip in Python and JS; Python-encoded shuffled bytes decode identically in JS; unshuffled
  uploads still decode on the host.
- Store and server: zstd served when accepted, gzip otherwise, raw when neither saves 10% or the client accepts none.
- Agent (Node, injected fetch): the same `weights_id` isn't fetched again; weights over `cache_bytes` aren't cached;
  prefetched batch and first part are used without another fetch; a new prefetch replaces the old; a `RangeError`
  drops the cache, retries once, then reports `limit_exceeded`.
- Host (async engine, network clients): a reserved job's samples are logged when it runs, given back on a drop and
  at run end, present in a checkpoint's pool; its objects stay in the store; replay stays exact; `sent` events
  mark cached weights.
- End-to-end: the async spiral run passes with `prefetch` messages and cache hits in its log.

## Not in this step (parked in `docs/future.md`)
Prefetch in sync mode; compressing uploads; peer-to-peer weight sharing between devices; a disk cache; starting a
job from weights fetched during the previous one (speculative start, declined 2026-11-10).
