# Lossless Coding of Float16 Transfers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Float16 runs send fewer bytes with no change to any value: float16 tensors travel as two byte planes (low
bytes, then high bytes), downloads keep zstd, and uploads may be gzipped in the browser.

**Architecture:** `spec/encoding.md` gains `"shuffle": 2` on float16 tensors. The host's encoder writes it for float16
sets it serves; the device keeps shuffled tensors in plane order and its GPU kernels read and write the planes
directly (no JavaScript unshuffle pass on weights). With `[network] compress_uploads = true` the `job` carries
`"upload_encoding": "gzip"`; the device gzips the change set with `CompressionStream` and posts it as
`Content-Type: application/gzip`; the host inflates it under a cap before decoding. Protocol version 5.

**Tech Stack:** Python 3.14 (numpy, torch, aiohttp 3.14, zlib), WGSL compute shaders, browser JS
(`CompressionStream`), node:test + headless Chrome for device tests, pytest for host tests.

**Spec:** docs/superpowers/specs/2026-11-16-lossless-float16-design.md

## Global Constraints

- Lossless: decoded tensors are bit-identical to today's float16 path; checks, replay, training results unchanged.
- `[network] weights = "float32"` runs are byte for byte as now (sets, `job` messages, uploads).
- No optional WebGPU features; `CompressionStream("gzip")` only (no zstd uploads, no streaming bodies).
- `"shuffle": 2` is allowed only on wire `float16`; `"shuffle": 4` only on wire `float32`; anything else is a decode
  error on host and device. Encoding stays version 2.
- Upload cap: inflated bytes may not pass `1.1 * len(encode_tensor_set(ref))` (today's limit) → 413; a body that is not
  exactly one complete gzip member (corrupt, truncated, trailing bytes) → 422.
- `compress_uploads` defaults to `false`; `true` requires `weights = "float16"`; it may not change on resume.
- Protocol version 5; every page and test client that sends `hello` sends `protocol: 5`.
- Tests: `python -m pytest -q -p no:logging` (root) and `npm test` (in `device/`); `npm run test:all` before merge.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; no model IDs in commits.

## Review Focus

1. A float32 run after this change: weights sets, `job` messages (no `upload_encoding`) and uploads are the same bytes
   as before → Task 3 test `test_float32_job_has_no_upload_encoding`; Task 1 test `test_float32_sets_unchanged`.
2. Float16 tensors of 0, 1 and 3 elements through the GPU plane kernels (the odd tail word, an empty tensor) decode and
   encode exactly → Task 2 sizes include 0 and odd counts in both plane kernels.
3. An upload that inflates to exactly the cap is accepted; one byte over is 413 → Task 3
   `test_gunzip_capped_boundary`.
4. A gzip upload of an unshuffled (plain float16) change set is accepted: the host never requires the shuffle → Task 3
   `test_gzip_upload_of_plain_change_set`.
5. Async mode with `compress_uploads` (the async engine passes the flag too) → Task 3 test in `tests/host/test_net.py`.

---

### Task 1: Host encoder and decoder: two-plane float16 shuffle

**Files:**
- Modify: `host/encoding.py` (`_shuffle`, `_unshuffle`, `encode_tensor_set`, `encode_change`, `decode_tensor_set`)
- Modify: `spec/encoding.md` ("Float16 (version 2)", "Byte shuffle", "Decoder checks")
- Test: `tests/host/test_encoding.py`

**Interfaces:**
- Produces: `encode_tensor_set(tensors, shuffle=False, half=False) -> bytes` — with `shuffle=True`, float16 tensors get
  `"shuffle": 2` (float32 tensors keep `"shuffle": 4`). `encode_change(change, shuffle=False) -> bytes` — with
  `shuffle=True`, every tensor gets `"shuffle": 2`. `decode_tensor_set` accepts both plane counts on their wire dtype.
- Note: `host/coordinator/netdevice.py:encoded_weights` already calls `encode_tensor_set(..., shuffle=True, half=True)`,
  so float16 downloads become shuffled with this task. Browser devices decode them only after Task 2; the branch is
  not run against Chrome until then.

- [ ] **Step 1: Write the failing tests** in `tests/host/test_encoding.py`:

```python
@pytest.mark.parametrize("n", [0, 1, 2, 3, 1025])
def test_f16_shuffle_round_trip(n):
    w = {"w": torch.from_numpy(f16_values(np.arange(n, dtype=np.uint16) * 7 % 0x7bff)), "i": torch.arange(3)}
    plain, shuffled = encode_tensor_set(w, half=True), encode_tensor_set(w, shuffle=True, half=True)
    entry = json_header(shuffled)["tensors"][0]
    assert entry["shuffle"] == 2 and entry["wire_dtype"] == "float16" and entry["nbytes"] == 2 * n
    raw = np.frombuffer(plain, np.uint8)[data_start(plain):][: 2 * n]
    assert np.frombuffer(shuffled, np.uint8)[data_start(shuffled):][: 2 * n].tobytes() == \
        raw.reshape(-1, 2).T.tobytes()  # plane 0: low bytes, plane 1: high bytes
    for k in w:
        assert torch.equal(decode_tensor_set(shuffled)[k], decode_tensor_set(plain)[k])
    assert shuffled == encode_tensor_set(w, shuffle=True, half=True) and (n == 0 or shuffled != plain)

def test_change_shuffle_round_trip():
    change = {"a": torch.randn(5, 3) * 1e-3, "b": torch.zeros(4), "c": torch.randn(1) * 5}
    plain, shuffled = encode_change(change), encode_change(change, shuffle=True)
    assert all(e["shuffle"] == 2 and "scale_exp" in e for e in json_header(shuffled)["tensors"])
    assert all(torch.equal(decode_tensor_set(shuffled)[k], decode_tensor_set(plain)[k]) for k in change)
    assert all_float16(shuffled)

@pytest.mark.parametrize("wire,planes", [("float32", 2), ("float16", 4), ("float16", 3), ("float16", True)])
def test_shuffle_on_wrong_wire_dtype_is_refused(wire, planes):
    data = set_with_entry_field(wire, "shuffle", planes)  # helper: a one-tensor set with that header field
    with pytest.raises(EncodingError, match="shuffle"):
        decode_tensor_set(data)

def test_float32_sets_unchanged():
    w = {"w": torch.randn(4, 3), "i": torch.arange(3)}
    assert encode_tensor_set(w, shuffle=True) == encode_tensor_set(w, shuffle=True, half=False)
    assert content_id(encode_tensor_set(w, shuffle=True)) == FLOAT32_SHUFFLED_ID  # pinned from main before the change
```

Write the small helpers `json_header`, `data_start` and `set_with_entry_field` in the test file if they don't exist.
Pin `FLOAT32_SHUFFLED_ID` by computing it on the base commit with a fixed seed (`torch.manual_seed(0)` before
`torch.randn`).

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q -p no:logging tests/host/test_encoding.py -n 0`
Expected: the new round-trip tests FAIL (`KeyError: 'shuffle'` / `unexpected keyword argument 'shuffle'`); the
wrong-wire test for `("float16", 4)` passes already; `test_float32_sets_unchanged` passes.

- [ ] **Step 3: Implement**

`_shuffle(raw, planes)` / `_unshuffle(raw, planes)`: reshape to `(-1, planes)` and transpose (planes 4 or 2).
In `encode_tensor_set`, a float16 tensor gets `entries[-1]["shuffle"] = 2` and `_shuffle(raw, 2)` when `shuffle`.
`encode_change(change, shuffle=False)` does the same per tensor. In `decode_tensor_set` the allowed pairs are
`(4, "float32")` and `(2, "float16")` (`type(planes) is int`), error text
`shuffle {planes!r} is not allowed (4 on float32, 2 on float16)`; a float16 tensor with planes is unshuffled before
`np.frombuffer(..., "<u2")`. Update the docstrings.

- [ ] **Step 4: Update `spec/encoding.md`**

"Float16": replace "and `shuffle` on a float16 tensor, are decode errors" with "are decode errors; a float16 tensor
may carry `"shuffle": 2` (Byte shuffle)". "Byte shuffle": add the 2-plane rule (value i's bytes are `data[i]`,
`data[n + i]`), the measured reason (the high byte compresses to ~66%, the low byte not at all; 2026-11-16 probe), and
that in a float16 run the host shuffles float16 tensors of the sets it serves and devices upload change sets with
`"shuffle": 2`. "Decoder checks": `shuffle` other than 4 on float32 or 2 on float16.

- [ ] **Step 5: Run the host suite**

Run: `python -m pytest -q -p no:logging`
Expected: all pass (the known Mac-only failures excepted: the MNIST fixture test).

- [ ] **Step 6: Commit**

```bash
git add host/encoding.py spec/encoding.md tests/host/test_encoding.py
git commit -m "encoding: two-plane byte shuffle for float16 tensors"
```

---

### Task 2: Device: float16 planes in the decoder, the GPU kernels and the encoder

**Files:**
- Modify: `device/encoding.js` (`decodeTensorSet`, `checkFloat16`, `encodeTensorSet`, new `float16Bits`)
- Modify: `device/transfer.js` (`decodeF16`, `encode`, `encodeChanges`; a planes decode kernel and a planes encode kernel)
- Modify: `device/runtime.js` (`setWeights` / `#decodeInto`, `#readChanges`)
- Modify: `scripts/make_f16_vectors.py`; regenerate `fixtures/transfer/*`
- Test: `device/tests/encoding.test.js`, `device/tests/transfer.test.js`, `device/tests/cases.js`
  (`transferSizes`, `runtimeChangeScenario`, `setWeightsGpuErrorScenario`), `device/tests/agent.test.js`

**Interfaces:**
- Consumes: Task 1's set format (`"shuffle": 2` on float16).
- Produces:
  - A decoded shuffled float16 tensor is `{ dtype: 'float32', wire: 'float16', shuffle: 2, shape, data, scaleExp }`:
    `data` is a `Uint16Array` of length n over a whole-word buffer whose bytes are the planes as stored (byte i = low
    byte of value i, byte n + i = its high byte). Unshuffled float16 tensors are as today (no `shuffle`).
  - `float16Bits(t) -> Uint16Array`: the values' bits in element order for either layout (tests, CPU-side checks).
  - `encodeTensorSet` writes `"shuffle": 2` for a tensor with `shuffle: 2` (an error on any other wire dtype or value).
  - `decodeF16(device, src, dst, n, { planes = false } = {})`.
  - `encodeChanges(device, pairs)` returns `{ data, scaleExp, shuffle: 2 }` per name, `data` in plane order;
    `roundF16` keeps element order (the rounding vectors).
  - `runtime.readChanges()` tensors carry `shuffle: 2`; `setWeights` decodes a `shuffle: 2` tensor with
    `planes: true`.

- [ ] **Step 1: Regenerate the fixtures** in `scripts/make_f16_vectors.py` `build_sets`: `mixed.wgts` stays
  `encode_tensor_set(mixed, shuffle=True, half=True)` (now float16 planes too), add `"mixed_plain.wgts":
  encode_tensor_set(mixed, half=True)`, `spiral_start.wgts` stays `shuffle=True, half=True` (now planes),
  `spiral_change.wgts` becomes `encode_change(change, shuffle=True)`, `change_small.wgts` stays plain. In
  `build_sizes`, the decode and encode lists include n = 0 (with 1, 2, 3, 1,025). Run
  `python -m scripts.make_f16_vectors` and check `git diff --stat fixtures/transfer` shows the expected files.

- [ ] **Step 2: Write the failing tests**

`device/tests/encoding.test.js`:
- `mixed.wgts` and `mixed_plain.wgts` decode to the same values (`float16Bits` equal per float16 tensor, the other
  tensors equal); `mixed.wgts`'s float16 tensors carry `shuffle: 2`.
- `encodeTensorSet(decodeTensorSet(x))` is byte-identical to `x` for `mixed.wgts`, `spiral_start.wgts`,
  `spiral_change.wgts` and `change_small.wgts` (the device writes the host's bytes in both layouts).
- `shuffle: 2` on a float32 entry, `shuffle: 4` on a float16 entry and `shuffle: 3` are refused with a message
  containing `shuffle`; `encodeTensorSet` refuses `shuffle: 2` on an int32 tensor.
- A shuffled float16 tensor whose high plane holds an infinity pattern (0x7c) is refused (`checkFloat16` on planes).

`device/tests/cases.js` `transferSizes`: `decode` runs every size through `decodeF16` twice, element order and
`planes: true` (the planes built in the test from the bits), both equal to `d.values`; `encode` compares
`float16Bits(c)` with `e.bits` and checks `c.shuffle === 2`; `big` likewise. `runtimeChangeScenario` and
`setWeightsGpuErrorScenario` compare through `float16Bits`. `device/tests/agent.test.js` needs no change if it
passes (its fake runtime returns the decoded `spiral_change.wgts`, which now carries `shuffle: 2`, and the upload must
equal the fixture's bytes).

- [ ] **Step 3: Run them to verify they fail**

Run: `cd device && npm test`
Expected: the new encoding tests FAIL (`shuffle 2 is not allowed`), the transfer/runtime cases report mismatches or
errors on the shuffled fixtures.

- [ ] **Step 4: Implement `device/encoding.js`**

`decodeTensorSet`: allowed pairs as in Task 1 (same error text); a float16 tensor with `shuffle: 2` copies its 2n
bytes as stored into the whole-word buffer and sets `shuffle: 2`. `checkFloat16(name, t)` reads magnitudes as
`((hi & 0x7f) << 8) | lo` from the planes when shuffled (one pass, as today). `float16Bits(t)` unshuffles into a new
`Uint16Array` only when `t.shuffle === 2`, else returns `t.data`. `encodeTensorSet`: keys stay sorted (`shuffle` sits
between `shape` and `wire_dtype`).

- [ ] **Step 5: Implement `device/transfer.js` and `device/runtime.js`**

Planes decode kernel (same bindings as `DECODE`; `byte(k) = (src[k >> 2] >> ((k & 3) * 8)) & 0xff`):

```wgsl
dst[i] = f32Bits(byte(i) | (byte(p.n + i) << 8u));
```

Planes encode kernel: one thread per output word j < ceil(2n / 4); for each of its 4 bytes k = 4j + b: k < n → low
byte of `f16Bits(change(k), s)`; n <= k < 2n → high byte of `f16Bits(change(k - n), s)`; else 0. Its row width is
`dispatch(ceil(2n / 4))`, carried in the uniform's `wrow` slot. `encode(device, items, { raw, scales, planes })` picks
the kernel; the readback size is unchanged (`max(4, ceil(n / 2) * 4)` bytes). `encodeChanges` passes `planes: true`,
and its top-binade check reads the high plane: `(byte(n + i) & 0x7f) >= 0x78`. `#decodeInto(p, t)` passes
`{ planes: t.shuffle === 2 }`; `#readChanges` spreads `shuffle: 2` into each tensor.

- [ ] **Step 6: Run the device and host suites**

Run: `cd device && npm test`, then `python -m pytest -q -p no:logging` at the root.
Expected: all pass (the 3 known Mac-only device failures excepted; name them in the report if seen).

- [ ] **Step 7: Commit**

```bash
git add device/encoding.js device/transfer.js device/runtime.js device/tests scripts/make_f16_vectors.py fixtures/transfer
git commit -m "device: float16 byte planes in decode, GPU kernels and encode"
```

---

### Task 3: Host: gzip uploads, `compress_uploads`, protocol 5

**Files:**
- Modify: `host/experiments/config.py` (`RunConfig.compress_uploads`, `"network"` keys, `_check_weights`)
- Modify: `host/coordinator/engine.py`, `host/coordinator/async_engine.py` (pass `compress=`)
- Modify: `host/coordinator/netdevice.py` (`train(..., compress=False)`)
- Modify: `host/coordinator/store.py` (`UploadTooLarge`, `gunzip_capped`)
- Modify: `host/coordinator/server.py` (`PROTOCOL = 5` and its comment, `_upload`)
- Modify: `device/agent/worker.js` and `dashboard/app.js` (`protocol: 5` in `hello`)
- Modify: `tests/host/netclient.py` (`protocol: 5`; uploads changes with `encode_change(..., shuffle=True)`, gzipped
  as `application/gzip` when the job says `upload_encoding: "gzip"`), `tests/host/test_dashboard.py` (protocol 5)
- Modify: `spec/protocol.md` (version 5)
- Test: `tests/host/test_server.py`, `tests/host/test_experiments.py`, `tests/host/test_net.py`,
  `tests/host/test_engine.py` (or wherever float16 replay is tested)

**Interfaces:**
- Consumes: Task 1's `encode_change(change, shuffle=True)`.
- Produces: `RunConfig.compress_uploads: bool = False`. `NetDevice.train(rnd, chunk, hyper, change=False,
  compress=False)`; the job gets `"upload_encoding": "gzip"` when `change and compress`.
  `gunzip_capped(data: bytes, limit: int) -> bytes` raises `UploadTooLarge` when the inflated size would pass `limit`,
  `ValueError` when `data` is not exactly one complete gzip member. Upload event `uploaded` gains `wire_bytes` (the
  body as received; `bytes` stays the decoded set's size).
- Task 4 relies on: the host accepts `Content-Type: application/gzip` uploads and sends `upload_encoding`.

- [ ] **Step 1: Write the failing tests**

`tests/host/test_server.py` (unit tests of `gunzip_capped` plus upload tests through the real server, reusing the
file's `F16` config and helpers):

```python
def test_gunzip_capped_boundary():
    data = os.urandom(1000)
    assert gunzip_capped(gzip.compress(data), 1000) == data
    with pytest.raises(UploadTooLarge):
        gunzip_capped(gzip.compress(data + b"x"), 1000)

def test_gunzip_capped_bomb_stays_small():
    bomb = zlib.compressobj(9, zlib.DEFLATED, 31)
    body = b"".join(bomb.compress(b"\0" * 2**20) for _ in range(256)) + bomb.flush()  # 256 MiB of zeros
    tracemalloc.start()
    with pytest.raises(UploadTooLarge):
        gunzip_capped(body, 10 * 2**20)
    assert tracemalloc.get_traced_memory()[1] < 40 * 2**20
    tracemalloc.stop()

@pytest.mark.parametrize("body", [b"not gzip", gzip.compress(b"x" * 100)[:-8], gzip.compress(b"x") + b"junk",
                                  gzip.compress(b"a") + gzip.compress(b"b")])
def test_gunzip_capped_refuses_bad_gzip(body):
    with pytest.raises(ValueError):
        gunzip_capped(body, 10**6)
```

Upload tests (a float16 run with `compress_uploads=True`, a netclient-driven device): a gzip upload is accepted and the
result equals the uncompressed run's (same tensors, same content ID: taken from the inflated set); an upload that
inflates past the cap is 413 with reason containing `inflates`; corrupt gzip is 422 with reason containing `gzip`;
`test_gzip_upload_of_plain_change_set` (gzip of `encode_change(change)` without shuffle) is accepted; an
`application/octet-stream` upload still works in the same run; the `uploaded` event carries `wire_bytes` smaller than
`bytes` for the gzip upload.

`tests/host/test_experiments.py`: `[network] compress_uploads = true` with float32 weights → `ValueError` naming
`compress_uploads`; a non-bool value (`"yes"`) → `ValueError`; with float16 it loads. A resume whose config flips
`compress_uploads` is refused (the engine's resume check, `config differs`).

`tests/host/test_net.py`: the job a device receives carries `upload_encoding: "gzip"` in a float16 run with
`compress_uploads`; `test_float32_job_has_no_upload_encoding` (no `upload_encoding`, no `result_kind`); the float16
async run (`mode="async", buffer=2`) with `compress_uploads=True` completes and its live checks pass.

Float16 replay: parametrize the existing simulated float16 replay test (sync and async) with
`compress_uploads=True`; replay stays bit for bit.

Protocol: a `hello` with `protocol: 4` is refused with `protocol_version` (update the existing refusal test's
expectations to version 5 where they hard-code 4).

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q -p no:logging tests/host/test_server.py tests/host/test_experiments.py tests/host/test_net.py -n 0`
Expected: FAIL on `ImportError: cannot import name 'gunzip_capped'`, unknown key `compress_uploads`, and missing
`upload_encoding`.

- [ ] **Step 3: Implement**

- `store.py`: `class UploadTooLarge(Exception)`. `gunzip_capped` uses `zlib.decompressobj(wbits=31)` and
  `decompress(..., max_length)` in a loop so output never exceeds `limit + 1` bytes held at once; at the end it
  requires `d.eof` and empty `d.unused_data` (else `ValueError("not one complete gzip member")`); `zlib.error`
  becomes `ValueError`.
- `server.py` `_upload`: compute `limit = 1.1 * len(encode_tensor_set(ref))` first; read the body; if
  `request.content_type == "application/gzip"`, inflate it with `gunzip_capped(body, int(limit))`
  (`UploadTooLarge` → 413 `"inflates past the expected weights size + 10%"`, `ValueError` → 422
  `f"not valid gzip: {e}"`); then today's size check, decode and checks on the inflated bytes. Event `uploaded`:
  `bytes=len(inflated), wire_bytes=len(body)`. `PROTOCOL = 5`, extend the version comment: `5: float16 byte planes,
  job.upload_encoding, gzip uploads (Content-Type: application/gzip)`.
- `config.py`: `compress_uploads: bool = False  # float16 runs: devices gzip their change uploads`; add to the
  `"network"` keys; `_check_weights` refuses a non-bool and `True` without float16.
- Engines: `self.compress = cfg.compress_uploads`, passed as `compress=self.compress` next to `change=self.half`.
- `netdevice.train`: `**({"upload_encoding": "gzip"} if change and compress else {})`.
- `netclient.py`: `post_upload(rnd, body, token=None, content_type="application/octet-stream")`; a change upload is
  `encode_change(..., shuffle=True)`, gzipped (`gzip.compress(..., mtime=0)`) with `application/gzip` when the job asks.
- `spec/protocol.md`: the `job` example and text for `upload_encoding` (protocol 5; present only in a float16 run with
  `compress_uploads`); the upload paragraph (`Content-Type: application/gzip`, inflated before anything else, the 413
  and 422 cases; other content types as now); "Float16 weights": float16 tensors arrive with `"shuffle": 2`; the
  error table rows for 413/422; Versioning: `protocol` is 5, and a Version 5 sentence.

- [ ] **Step 4: Run the host suite**

Run: `python -m pytest -q -p no:logging`
Expected: all pass (known Mac-only failures excepted).

- [ ] **Step 5: Commit**

```bash
git add host spec/protocol.md tests/host device/agent/worker.js dashboard/app.js
git commit -m "host: gzip change uploads (compress_uploads), protocol 5"
```

---

### Task 4: Device agent: gzip uploads, timing case, e2e

**Files:**
- Modify: `device/encoding.js` (new `gzip`)
- Modify: `device/agent/agent.js` (job handling), `device/agent/worker.js` (`upload` content type)
- Modify: `device/tests/cases.js` (`transferTiming`)
- Modify: `device/e2e/e2e.test.js` (the float16 test runs with `compress_uploads = true`)
- Test: `device/tests/agent.test.js`, `device/tests/encoding.test.js`

**Interfaces:**
- Consumes: Task 2's shuffled change tensors; Task 3's `upload_encoding` and `application/gzip` uploads.
- Produces: `gzip(bytes: Uint8Array) -> Promise<Uint8Array>` (via `CompressionStream('gzip')`). The agent's injected
  `upload(round, bytes, { contentType } = {})`; the worker sets the `Content-Type` header when given.
  `transferTiming` returns, in addition, `planesDecodeMs`, `gzipMs`, `setBytes`, `gzipBytes`.

- [ ] **Step 1: Write the failing tests**

`device/tests/agent.test.js` (float16 section): a job with `upload_encoding: 'gzip'` calls `upload` with
`{ contentType: 'application/gzip' }` and bytes that inflate (`DecompressionStream('gzip')`) to exactly
`spiral_change.wgts`; a job with `upload_encoding: 'zstd'` (unknown) uploads the plain set with no `contentType`; a job
without it is as today. `device/tests/encoding.test.js`: `gzip` of a set inflates back to the same bytes, and of
an empty array to an empty array.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd device && npm test`
Expected: FAIL: `gzip` is not exported; the agent never passes `contentType`.

- [ ] **Step 3: Implement**

`gzip` reads the `CompressionStream` output through `new Response(stream).arrayBuffer()`. The agent gzips only when
`msg.upload_encoding === 'gzip'`, inside the existing upload `try` (a failure is an `upload_failed` like any other).
Worker `upload` adds `'Content-Type': contentType` when given. `transferTiming`: decode the same random weights as
planes (`planesDecodeMs`) and time `gzip(encodeTensorSet(changes))` on the `encodeChanges` output (`gzipMs`, with the
sizes). e2e: the float16 Chrome test's config adds `compress_uploads = true` under `[network]`, and asserts an
`uploaded` event with `wire_bytes < bytes`.

- [ ] **Step 4: Run the full device suite and e2e**

Run: `cd device && npm run test:all`
Expected: all pass (known Mac-only failures excepted, named in the report).

- [ ] **Step 5: Commit**

```bash
git add device
git commit -m "device: gzip change uploads when the job asks; transfer timing for planes and gzip"
```

---

### Task 5: Measure, set the configs, write up

**Files:**
- Modify: `scripts/measure_network.py` (float16: upload as `encode_change(..., shuffle=True)`; report
  `upload_gzip` = `len(gzip.compress(up, 6, mtime=0))`, level 6 being zlib's default, which `CompressionStream` uses)
- Test: `tests/host/test_measure_network.py`
- Modify (by the measurements): `configs/nanogpt-baby-lan.toml`, `configs/nanogpt-baby-lan-async.toml`,
  `configs/nanogpt-char-lan.toml`
- Modify: `docs/benchmarks.md`, `docs/future.md`, `CLAUDE.md`, `docs/assumptions.md` (if a config default changes),
  `docs/plans.md` status line if it lists the network work

- [ ] **Step 1: Write the failing test**: `measure("spiral", 16, 3, weights="float16")` has `upload_gzip` with
  `upload_gzip <= upload`, and `weights_after` no larger than before this change (pin the number from the base commit).
- [ ] **Step 2: Run it** — `python -m pytest -q -p no:logging tests/host/test_measure_network.py -n 0`; expected FAIL
  (`KeyError: 'upload_gzip'`).
- [ ] **Step 3: Implement**, rerun, expected PASS; commit `scripts/measure_network.py` and the test.
- [ ] **Step 4: Bytes per job**: `python -m scripts.measure_network nanogpt-baby 12 200 --weights float16 --config
  configs/nanogpt-baby-lan.toml` and `python -m scripts.measure_network nanogpt-char 64 54 --weights float16 --config
  configs/nanogpt-char-lan.toml`; record against the "Float16 transfers" table. Success: with gzip uploads, at least
  10% below today's float16 bytes per job for both.
- [ ] **Step 5: Device timings**: bench `call` jobs `transferTiming` for `fixtures/bench/nanogpt-baby_b12.json` and the
  `nanogpt-char` bench graph on the Mac (headless), then the RTX 5080 and the iPhone when the user has them connected
  (this step waits for the user). Success: planes decode within 150 ms of today's decode; record `gzipMs`.
- [ ] **Step 6: Configs**: set `compress_uploads = true` in a LAN config only if `gzipMs` on the slowest device it uses
  is under 300 ms (2% of a 15 s round); record each decision with its numbers.
- [ ] **Step 7: Docs**: `docs/benchmarks.md` section "Lossless coding of float16 transfers (2026-11-16)" with both
  tables and the config decisions; `docs/future.md` "Lossless coding of float16 sets": built, with the numbers;
  CLAUDE.md network line: protocol 5, byte planes, `compress_uploads`; `docs/assumptions.md` under Decided if a config
  default changed. Commit.
