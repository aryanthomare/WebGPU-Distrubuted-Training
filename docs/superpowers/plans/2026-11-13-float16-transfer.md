# Float16 Transfers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With `[network] weights = "float16"`, devices download weights as float16 and upload the round's change as
scaled float16, about half the bytes per job, with checks and replay as trustworthy as today.

**Architecture:** One host module (`host/transfer.py`) owns the arithmetic: float32 -> float16 rounding with
integer operations, the per-tensor scale, and what a simulated device or replay does with a change. The tensor-set
encoding gains wire dtype `float16` (+ `scale_exp`). Engines send `start = f16(master)` and add each device's change
to the float32 master. The device decodes downloads and encodes changes in WGSL kernels, with the same integer
rounding, so every GPU matches the host bit for bit.

**Tech Stack:** Python (torch, numpy, pytest), JavaScript (WebGPU/WGSL, node:test, headless Chrome).

**Spec:** `docs/superpowers/specs/2026-11-13-float16-transfer-design.md`

## Global Constraints

- `[network] weights = "float32"` (default) behaves exactly as now, byte for byte: float32-only tensor sets keep
  encoding version 1 and the same bytes.
- Rounding: round to nearest, ties to even; subnormals kept, never flushed; overflow, NaN and infinity are encoder
  errors. Integer operations only (numpy on the host, `u32` arithmetic in WGSL); never `pack2x16float`.
- Scale: `s` = the integer with the largest `|change * 2^s|` in [2^14, 2^15); `s = 0` for an all-zero tensor.
  Downloads carry no scale.
- Host master stays float32: a device's result is `master + change`.
- Training stays float32; no optional WebGPU features.
- Replay: simulated runs bit-exact; browser runs within GPU rounding; no extra logging.
- Protocol version 4 (all runs). Encoding version 2 only for sets with a float16 tensor.
- Branch `float16-transfer` (spec at 9514a8c). Commit locally per task; do not push.
- Tests: `.venv/bin/python -m pytest -q -p no:logging` (parallel; `test_mnist_env_fixture_matches_record` fails on
  the Mac on `main` too); `npm test` in `device/` (fast set); `npm run test:all` adds the end-to-end runs.

## Review Focus

1. **A tensor float16 can't hold exactly** (a const with `-inf`, like a causal mask; any value not exactly a
   float16): downloads send it as float32 unchanged, never a rounded or failed copy. Test in Task 1.
2. **A device page from before this change** (protocol 3) joins a host on protocol 4: refused with
   `protocol_version`, not a confusing decode failure. Test in Task 3.
3. **A device whose training diverges** (NaN or infinity in the change): it reports `non_finite`, the host drops that
   job (samples back to the pool) and the run continues. Tests in Tasks 3 and 4.
4. **Resuming a float16 run as float32, or the reverse:** refused (`weights` is not resume-free). Test in Task 2.
5. **Tensors with an odd element count or a single element** (two float16 per 32-bit word on the GPU): exact
   encode and decode, no stray half-word. Test in Task 4.

---

### Task 1: Float16 arithmetic and the tensor-set format (host)

**Files:**
- Create: `host/transfer.py`, `tests/host/test_transfer.py`, `fixtures/transfer/f16_vectors.json`
- Modify: `host/encoding.py`, `spec/encoding.md`, `tests/host/test_encoding.py`

**Interfaces:**
- Produces (`host/transfer.py`):
  - `f16_bits(x: np.ndarray[float32], s: int = 0) -> np.ndarray[uint16]`: RNE of `x * 2^s` as float16 bits, computed
    exactly with integer operations on the float32 bits (exponent shift by `s`, then round the mantissa). Raises
    `ValueError` on NaN, infinity, or a result above 65,504.
  - `f16_values(bits: np.ndarray[uint16], s: int = 0) -> np.ndarray[float32]`: `value * 2^-s`, computed in float64
    and rounded to float32 (exact unless the result is below float32's normal range).
  - `scale_exp(x: np.ndarray[float32]) -> int`: the spec's `s`.
  - `representable(t: torch.Tensor) -> bool`: every value finite and exactly a float16 value.
  - `start_weights(params: dict[str, Tensor]) -> dict[str, Tensor]`: each tensor rounded through float16, as float32.
    Raises `ValueError("weight <name> ... float16")` if one can't be (|w| > 65,504 or non-finite).
  - `sim_change(trained: dict, start: dict) -> dict[str, Tensor]`: per param, `trained - start` (float32), encoded
    with its scale and decoded again: exactly what the host would get from a device.
- Produces (`host/encoding.py`):
  - `encode_tensor_set(tensors, shuffle=False, half=False)`: `half=True` sends every float32 tensor that is
    `representable` as wire `float16` (lossless), others as float32 (shuffled if `shuffle`). Version 2 if any tensor
    is float16, else 1 (same bytes as today).
  - `encode_change(change: dict[str, Tensor]) -> bytes`: every tensor wire `float16` with `"scale_exp": s` in its
    header entry (always written, 0 included). Version 2.
  - `decode_tensor_set` accepts versions 1 and 2; wire `float16` (logical `float32`, 2 bytes per value) with optional
    integer `scale_exp` (default 0), decoded with `f16_values`. `scale_exp` on any other wire dtype, `shuffle` on
    float16, or a non-integer `scale_exp` is an `EncodingError`.
- `spec/encoding.md`: version 2, the dtype row, `scale_exp`, the rounding rule and scale rule, the version-1/2 rule,
  and a "Float16 test vectors" section pointing at `fixtures/transfer/f16_vectors.json`.
- `fixtures/transfer/f16_vectors.json`: `{"cases": [{"x": [<float32 bits as ints>], "s": int, "bits": [<uint16>]}],
  "scale": [{"x": [...], "s": int}]}`, written by a small `python -m scripts.make_f16_vectors` (create it) from
  `f16_bits`. Cases: ties to even (both directions), rounding up into the next power of two, largest finite 65,504,
  smallest subnormal 2^-24 and values just below it (to 0 and to 2^-24), 0 and -0, a negative of each, a value
  needing `s = 20`, `s = -3`; scale cases: all zero (0), max exactly 2^14, max just below 2^15, a subnormal max.

- [ ] **Step 1: Write the failing tests**

```python
# tests/host/test_transfer.py
import numpy as np
import pytest
import torch

from host.transfer import f16_bits, f16_values, representable, scale_exp, sim_change, start_weights


def test_rounding_matches_numpy_float16_for_normal_values():
    x = np.random.default_rng(0).normal(0, 100, 100_000).astype(np.float32)
    assert np.array_equal(f16_bits(x), x.astype(np.float16).view(np.uint16))  # numpy rounds RNE too


@pytest.mark.parametrize("x, bits", [
    (1 + 2**-11, 0x3C00),             # tie, rounds to even (down)
    (1 + 3 * 2**-11, 0x3C02),         # tie, rounds to even (up)
    (2 - 2**-12, 0x4000),             # rounds up into the next power of two
    (65504.0, 0x7BFF), (2**-24, 0x0001), (2**-25, 0x0000), (1.5 * 2**-25, 0x0001),
    (-0.0, 0x8000), (-2**-24, 0x8001),
])
def test_rounding_edges(x, bits):
    assert f16_bits(np.array([x], np.float32))[0] == bits


@pytest.mark.parametrize("bad", [65520.0, float("inf"), float("nan")])
def test_unencodable_values_raise(bad):
    with pytest.raises(ValueError):
        f16_bits(np.array([bad], np.float32))


def test_scale_puts_the_largest_value_in_the_top_binade():
    for m in (1e-7, 3e-3, 0.5, 2**14, 2**15 - 1, 300.0):
        s = scale_exp(np.array([m, -m / 3], np.float32))
        assert 2**14 <= m * 2.0**s < 2**15
    assert scale_exp(np.zeros(4, np.float32)) == 0


def test_round_trip_is_close_and_scaled_back():
    x = np.random.default_rng(1).normal(0, 1e-4, 10_000).astype(np.float32)
    s = scale_exp(x)
    back = f16_values(f16_bits(x, s), s)
    assert np.all(np.abs(back - x) <= np.abs(x) * 2**-11 + 2.0 ** (-25 - s))  # half float16's subnormal step


def test_start_weights_and_sim_change():
    params = {"w": torch.tensor([0.1, -2.5, 1e-6])}
    start = start_weights(params)
    assert all(representable(t) for t in start.values())
    trained = {"w": start["w"] + torch.tensor([1e-3, -2e-3, 0.0])}
    change = sim_change(trained, start)
    assert torch.allclose(change["w"], trained["w"] - start["w"], rtol=2**-11, atol=0)
    with pytest.raises(ValueError, match="float16"):
        start_weights({"big": torch.tensor([7e4])})
```

```python
# tests/host/test_encoding.py (additions)
def test_half_sends_representable_floats_as_float16_and_keeps_others():  # Review Focus 1
    mask = torch.tensor([0.0, float("-inf")])
    w = start_weights({"w": torch.randn(5)})["w"]
    data = encode_tensor_set({"w": w, "mask": mask, "i": torch.tensor([3])}, half=True)
    header = json.loads(data[12:12 + struct.unpack_from("<I", data, 8)[0]])
    wire = {e["name"]: e["wire_dtype"] for e in header["tensors"]}
    assert wire == {"w": "float16", "mask": "float32", "i": "int32"}
    out = decode_tensor_set(data)
    assert torch.equal(out["w"], w) and torch.equal(out["mask"], mask)


def test_float32_sets_keep_version_1_and_their_bytes():
    t = {"w": torch.randn(7)}
    assert encode_tensor_set(t, half=False) == encode_tensor_set(t)
    assert struct.unpack_from("<I", encode_tensor_set(t), 4)[0] == 1


def test_change_sets_round_trip_with_their_scale():
    c = {"a": torch.randn(3) * 1e-5, "zero": torch.zeros(4), "odd": torch.randn(1)}
    out = decode_tensor_set(encode_change(c))
    for k in c:
        assert torch.allclose(out[k], c[k], rtol=2**-11, atol=0)


@pytest.mark.parametrize("edit", ["scale_on_float32", "shuffle_on_float16", "scale_not_int"])
def test_bad_float16_headers_are_refused(edit):
    ...  # build each from encode_change / encode_tensor_set bytes by rewriting the header JSON; expect EncodingError
```

The last test's body: write a helper `rewrite(data, fn)` that decodes the header JSON, applies `fn` to the entries,
and rebuilds the prefix (as other tests in this file do for malformed headers, if they do; otherwise build it here).

- [ ] **Step 2: Run them; expect failures** (`host.transfer` doesn't exist).
- [ ] **Step 3: Implement** `host/transfer.py`, the encoding changes, `scripts/make_f16_vectors.py`, the fixture,
  and `spec/encoding.md` version 2.
- [ ] **Step 4: Run the whole Python suite; expect all passing.** The existing encoding fixtures (version 1) still
  decode and encode to the same bytes.
- [ ] **Step 5: Commit** `feat(host): float16 wire dtype with per-tensor scale (encoding version 2)`

---

### Task 2: Float16 runs in the host engines, simulation, checks and replay

**Files:**
- Modify: `host/experiments/config.py`, `host/coordinator/sim.py`, `host/coordinator/engine.py`,
  `host/coordinator/async_engine.py`, `host/coordinator/verify.py`, `host/experiments/replay.py`
- Test: `tests/host/test_engine.py`, `tests/host/test_async.py`, `tests/host/test_experiments.py`

**Interfaces:**
- Consumes: `start_weights`, `sim_change` (Task 1).
- Produces:
  - `RunConfig.weights: str = "float32"`; TOML `[network] weights` (`SECTIONS["network"] = {"weights"}`); config
    check: `"float32"` or `"float16"`. Not in `RESUME_FREE`.
  - `TrainResult.change: dict[str, Tensor] | None = None`. In a float16 run every device returns `change` and
    `weights = start + change` (params; consts as received).
  - Device `train(rnd, chunk, hyper, change: bool = False)`: `SimDevice` with `change=True` returns
    `sim_change(trained, start)` and `start + change`; `NetDevice` (Task 3) asks for a change upload.
  - Engines: `start = {**start_weights(self.weights), **self.consts}` when `cfg.weights == "float16"` (sync `_round`;
    async `_hold`), else as today. `Coordinator.__init__` calls `start_weights` once, so too-large weights fail at
    construction with that `ValueError`. Sync results: `Result(did, {k: self.weights[k] + t.change[k]}, ...)` when
    `t.change`; async `_combine`: `g[k] + w * d.change[k]` when the job has a change (store `change` on `_Done`).
  - `full_check(ir, weights, probe, chunk, hyper, final, change: bool = False)`: with `change=True`, the reference is
    `start + sim_change(ref, start)` (params) before `round_err`.
  - `replay` and `replay_async`: when the run's config says float16, start each job from `start_weights` and combine
    `master + sim_change(...)`, exactly as the engines do.

- [ ] **Step 1: Write the failing tests**

```python
# test_engine.py
F16 = replace(BASE, weights="float16")


def test_float16_run_trains_from_float16_weights_and_replays_exactly(tmp_path):
    from host.experiments.replay import replay
    c = Coordinator(replace(F16, max_rounds=4, checkpoint_every=1), devices(), tmp_path)
    s = c.run()
    assert all(v["ok"] for v in (e for e in events(s) if e["event"] == "verify"))
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)
    assert not all(representable(t) for t in c.weights.values())  # the master keeps float32 bits


def test_float16_resume_and_fedopt_replay_exactly(tmp_path):
    # as test_fedopt_resume_equals_uninterrupted, with replace(ADAM, weights="float16"): resumed == uninterrupted,
    # and replay of the resumed run equals both


def test_resume_refuses_a_changed_weights_setting(tmp_path):  # Review Focus 4
    s = Coordinator(replace(F16, max_rounds=2), devices(), tmp_path).run()
    with pytest.raises(ValueError, match="weights"):
        Coordinator(replace(BASE, max_rounds=4), devices(), tmp_path, resume_from=s.run_dir)


def test_weights_too_big_for_float16_are_refused(tmp_path, monkeypatch):
    import host.coordinator.engine as engine
    real = engine.build_run

    def big(cfg):
        setup = real(cfg)
        k = next(iter(setup.weights))
        setup.weights[k] = setup.weights[k].clone().fill_(7e4)
        return setup
    monkeypatch.setattr(engine, "build_run", big)
    with pytest.raises(ValueError, match="float16"):
        Coordinator(F16, devices(), tmp_path)
```

```python
# test_async.py
def test_async_float16_replays_exactly(tmp_path):
    from host.experiments.replay import replay_async
    c, s, ev = run(replace(A, weights="float16", max_rounds=6), [dev("a"), dev("b")], tmp_path)
    replayed = replay_async(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)
```

```python
# test_experiments.py
def test_network_weights_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[network]\nweights = "float16"\n')
    assert load_config(p).weights == "float16"
    p.write_text('[network]\nweights = "int8"\n')
    with pytest.raises(ValueError, match="weights"):
        load_config(p)
```

Fill in the two outlined test bodies following the neighbouring tests named in their comments.

- [ ] **Step 2: Run them; expect failures** (`RunConfig` has no `weights`).
- [ ] **Step 3: Implement** the interfaces above. Every existing test (all float32) must pass unchanged.
- [ ] **Step 4: Run the whole Python suite; expect all passing.**
- [ ] **Step 5: Commit** `feat(host): float16 runs: devices train from float16 weights, the master adds their changes`

---

### Task 3: Protocol 4 on the host

**Files:**
- Modify: `host/coordinator/server.py`, `host/coordinator/netdevice.py`, `tests/host/netclient.py`, `spec/protocol.md`
- Test: `tests/host/test_net.py`, `tests/host/test_server.py` (where the protocol tests already are)

**Interfaces:**
- Consumes: `encode_tensor_set(..., half=True)`, `decode_tensor_set` with scaled float16 (Task 1); `TrainResult.change`
  and `train(..., change=)` (Task 2).
- Produces:
  - `PROTOCOL = 4`. `NetDevice.probe` encodes weights with `half=True` (float16 runs send rounded params, so they all
    qualify; float32 runs' params are float32 and stay so).
  - `NetDevice.train(rnd, chunk, hyper, change=False)`: the `job` message gains `"result_kind": "change"` when
    `change`; the uploaded set is then the change: `TrainResult(change=upload, weights=start + upload)`, where `start`
    is the weights this device was sent at probe time (kept on the NetDevice).
  - Error code `non_finite`: an `error` message with it fails the pending job (existing `_fail` path); logged as
    `device_error` as today.
  - `tests/host/netclient.py` (the Python test client) speaks protocol 4: on `result_kind: "change"` it uploads
    `encode_change(trained - start)`; a `diverge` option makes it send `non_finite` instead.
  - `spec/protocol.md`: version 4 (weights sets may hold float16 tensors; `job.result_kind`; uploads are change sets
    when it says so; error code `non_finite`; the version list at the end).

- [ ] **Step 1: Write the failing tests**
  - `test_float16_run_over_the_network`: a float16 run with two `netclient` devices (as the existing network-run test
    does): finishes `max_rounds`, every check passes, and the `sent` events' `bytes` for `probe` weights are fewer
    than in the same run with `weights="float32"` (the size ratio is Task 5's measurement: the spiral model's tensors
    are so small that the 256-byte alignment dominates).
  - `test_protocol_3_page_is_refused` (Review Focus 2): a `hello` with `protocol: 3` gets
    `{"accepted": false, "reason": "protocol_version"}`.
  - `test_diverged_device_is_dropped_and_the_run_continues` (Review Focus 3): one `netclient` with `diverge` in
    round 2: a `device_error` with code `non_finite`, its samples return to the pool (the existing drop test's
    assertion), and the run reaches `max_rounds` with the other device.
- [ ] **Step 2: Run them; expect failures.**
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run the whole Python suite; expect all passing.**
- [ ] **Step 5: Commit** `feat(host): protocol 4: float16 weights down, change uploads, non_finite`

---

### Task 4: The device: float16 decode, change encode, protocol 4

**Files:**
- Create: `device/transfer.js`, `device/tests/transfer.test.js`
- Modify: `device/encoding.js`, `device/runtime.js`, `device/agent/agent.js`, `device/agent/worker.js`,
  `device/tests/encoding.test.js`, `device/tests/agent.test.js`, `device/tests/cases.js`

**Interfaces:**
- Produces:
  - `device/encoding.js`: decodes wire `float16` (versions 1 and 2) to `{dtype: 'float32', wire: 'float16', shape,
    data: Uint16Array, scaleExp}`; `encodeTensorSet` writes such tensors as the host's `encode_change` does, byte for
    byte (version 2, `scale_exp` always present).
  - `device/transfer.js` (WGSL, `u32` integer arithmetic only, no `pack2x16float`):
    - `decodeF16(device, src: GPUBuffer, dst: GPUBuffer, n)`: float16 bits (two per word) -> float32, exact.
    - `encodeChanges(device, pairs: {trained, start, n}[]) -> Promise<{name -> {data: Uint16Array, scaleExp}}>`:
      per tensor, `change = trained - start`; `atomicMax` over the `u32` bits of `abs(change)` (for non-negative
      floats `u32` order is value order; bits above `0x7F800000` mean non-finite); then `s` from that maximum's
      exponent and RNE encoding with the spec's integer rule; one readback of all tensors' words plus the maxima.
      A non-finite maximum throws `Object.assign(new Error('non-finite change in <name>'), { code: 'non_finite' })`.
  - `Runtime.setWeights` takes float16 tensors (uploads the words, `decodeF16` into the param buffer) and copies every
    param to a `start` buffer (allocated once, for the life of the runtime).
  - `Runtime.readChanges() -> Map<state_dict, {dtype, wire: 'float16', shape, data, scaleExp}>` via `encodeChanges`.
  - Agent: a `job` with `result_kind: 'change'` uploads `encodeTensorSet(await runtime.readChanges())`; a
    `non_finite` error is reported with that code (agent's `#report`), the runtime is kept. `worker.js` says
    `protocol: 4`.
  - `cases.js`: `transferVectors()` runs `fixtures/transfer/f16_vectors.json` through the GPU encoder (and decoder)
    and returns `{ mismatches: [...] }` (empty when every bit matches); `transferTiming(fixture)` returns decode and
    encode milliseconds for a model's weights (median of 5), for bench `call` jobs on the phone.

- [ ] **Step 1: Write the failing tests**
  - `transfer.test.js` (headless Chrome, like the kernel tests):
    - `transferVectors()` returns no mismatches;
    - `decodeF16` of 1, 2, 3 and 1,025 values (odd counts: Review Focus 5) equals the host's `f16_values`;
    - `encodeChanges` of tensors of 1, 3 and 1,025 elements equals host `f16_bits` with `scale_exp` (vectors written
      by the fixture script);
    - a NaN in a change throws with `code === 'non_finite'`.
  - `encoding.test.js`: decoding host-written float16 and change sets (a small fixture written by
    `scripts/make_f16_vectors.py`) gives the host's bits and scales; re-encoding a change set gives identical bytes.
  - `agent.test.js` (fake runtime): `result_kind: 'change'` calls `readChanges`, not `readWeights`; a `non_finite`
    throw sends `{type: 'error', code: 'non_finite'}` and keeps the runtime.
  - `runtime-*.test.js` (pick the file with the spiral fixture runs): set float16 weights, run the fixture chunk,
    `readChanges`; decoded, it is within `round_tolerance` of the M3 fixture's `trained - start`.
- [ ] **Step 2: Run them; expect failures.**
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `npm test` (fast set) and `npm run test:all`; then a float16 end-to-end run: add an e2e
  config variant or test case alongside `configs/spiral-e2e.toml` with `[network] weights = "float16"` that the e2e
  suite runs; expect every live check to pass.
- [ ] **Step 5: Commit** `feat(device): float16 weights in, scaled float16 changes out (GPU kernels), protocol 4`

---

### Task 5: Measure, compare on the LAN, record

**Files:**
- Modify: `scripts/measure_network.py`, `docs/benchmarks.md`, `docs/assumptions.md`, `docs/future.md`, `CLAUDE.md`;
  `configs/nanogpt-baby-lan.toml`, `configs/nanogpt-char-lan.toml` (only if the spec's success holds)

- [ ] **Step 1: `scripts.measure_network` takes `--weights float32|float16`** (weights down with `half`, results up as
  `encode_change` of a real `trained - start`). Run Baby GPT (`nanogpt-baby 12 200`) and `nanogpt-char 64 54`, both
  settings. Expected: float16 job total at most 55% of float32's for both.
- [ ] **Step 2: Device timings.** `transferTiming` on the RTX and the Mac (headless Chrome via the bench runner) and on
  the iPhone (bench `call` job); also `transferVectors` on the iPhone (no mismatches). Ask the user to have the phone
  on the bench page first. Expected: decode + encode under 1% of a 15 s round (150 ms) on each.
- [ ] **Step 3: Ask the user who hosts the LAN series** (Windows or the Mac) and that all three devices are ready.
- [ ] **Step 4: LAN series:** `python -m scripts.lan_series configs/nanogpt-baby-lan.toml --variants sync
  "sync,weights=float16" --repeat 2 --seconds 480 --devices 3`. Expected: 4 runs, every check passing (bar the known
  long-job full checks).
- [ ] **Step 5: Decide** by the spec: float16's time to validation 1.45 and best validation loss within the float32
  runs' spread, plus Steps 1-2's numbers. If all hold, set `[network] weights = "float16"` in both configs.
- [ ] **Step 6: Record.** `docs/benchmarks.md`: "Float16 transfers (date)" with Steps 1, 2 and 4. `docs/assumptions.md`:
  replace the lossless-only decision with this one under Decided. `docs/future.md`: stage 2 (8-bit downloads as
  changes from the copy a device holds; brings it back: downloads still the limit after stage 1) and stage 3 (8-bit
  uploads with error feedback; brings it back: uploads still the limit after stage 2), replacing the "Further
  transfer savings" weights outline. `CLAUDE.md`: the network line.
- [ ] **Step 7: Run both suites; commit** `docs: float16 transfers measured and on the LAN`
