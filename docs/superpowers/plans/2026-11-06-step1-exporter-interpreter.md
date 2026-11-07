# Build Step 1: Exporter (M2) + Reference Interpreter (M3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export the spiral MLP's training step to an IR graph file, and run that graph in Python with results identical to the traced PyTorch graph, producing the fixtures every later module is tested against.

**Architecture:** One Python package `host/` with three parts: `encoding` (tensor sets ↔ bytes, spec/encoding.md), `exporter` (M2: `make_fx` trace → IR dict, spec/ir.md), `interp` (M3: validate and run an IR dict with `torch.ops.aten`). A script writes `fixtures/ir/spiral_mlp/`; tests regenerate it and require byte-identical output.

**Tech Stack:** Python 3.14, torch 2.13.0 (pinned), pytest 9. No other dependencies.

**Spec:** [spec/ir.md](../../../spec/ir.md), [spec/encoding.md](../../../spec/encoding.md); decisions in [docs/assumptions.md](../../assumptions.md).

## Global Constraints

- torch is pinned to `2.13.0`; the IR's `torch_version` is `"2.13.0"` (local build label like `+cu130` stripped).
- IR top level: `"format": "wgdt-ir"`, `"version": 1`. Tensor sets: magic `b"WGTS"`, version `1`, 256-byte alignment, little-endian, row-major.
- Logical dtypes allowed: `float32`, `int32`, `int64`, `bool`, `uint8`. Wire: int64 → int32 (fail outside [−2³¹, 2³¹−1]), bool → uint32 0/1.
- Batch size B = 8 for the spiral MLP; learning rate in fixtures `0.1`.
- Spiral model: `nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 3))`, loss `F.cross_entropy`, plain SGD inside the graph.
- Every random source is seeded (`torch.manual_seed(0)` and a seeded `torch.Generator`); fixture generation must be byte-for-byte reproducible.
- Run tests with `python -m pytest` from the repo root.

**Spec correction this plan makes (needs approval):** spec/ir.md's Tests section says M3 "matches eager PyTorch exactly". The tracing spike showed the decomposed graph differs from eager PyTorch by ~4e-9, because decompositions reorder arithmetic. This plan uses: **M3 matches the traced graph (`GraphModule`) exactly; eager PyTorch within 1e-6.** Task 6 updates the spec wording.

## Review Focus

1. **Nested module names** (`encoder.layers.0.weight`): params must be linked by `state_dict` name, never by position. Test in Task 3.
2. **IR must be strict JSON:** `json.dumps(ir, allow_nan=False)` must succeed (no bare `NaN`/`Infinity`). Test in Task 3.
3. **Weights that don't match the graph** (missing key, extra key, wrong shape): `run_step` must fail naming the key, not crash inside an ATen op. Test in Task 5.
4. **Chunk rows not a multiple of B** (e.g. 20 rows, B = 8): `run_chunk` must refuse with a clear message. Test in Task 5.
5. **Non-contiguous tensors** (e.g. a transposed weight): the encoder must write row-major bytes of the logical tensor. Test in Task 1.

---

## File structure

```
pyproject.toml                    package + pytest config, torch pin
.gitignore                        __pycache__/, .pytest_cache/, runs/
host/__init__.py
host/encoding.py                  tensor sets ↔ bytes, content IDs
host/models/__init__.py
host/models/spiral.py             spiral dataset + spiral MLP (used by fixtures and tests)
host/exporter/__init__.py         re-exports export, ExportResult, ExportError
host/exporter/trace.py            trace_step: make_fx over a functional SGD step
host/exporter/to_ir.py            graph_to_ir: fx GraphModule → IR dict, exporter rules
host/interp/__init__.py           re-exports validate_ir, run_step, run_chunk, IRError, InputError
host/interp/validate.py           validate_ir
host/interp/run.py                run_step, run_chunk
scripts/make_fixtures.py          writes fixtures/ir/spiral_mlp/
fixtures/ir/spiral_mlp/           graph.json, weights/probe/chunk/after_* .wgts, expected.json
tests/host/test_encoding.py
tests/host/test_exporter.py
tests/host/test_validate.py
tests/host/test_run.py
tests/host/test_fixtures.py
```

---

### Task 1: Project scaffold + tensor encoding

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `host/__init__.py`, `host/encoding.py`
- Test: `tests/host/test_encoding.py`

**Interfaces:**
- Produces:
  - `encode_tensor_set(tensors: Mapping[str, torch.Tensor]) -> bytes`. Tensor order = mapping order.
  - `decode_tensor_set(data: bytes) -> dict[str, torch.Tensor]`. Returns logical dtypes (int64 back as int64, bool as bool); tensors own their memory.
  - `content_id(data: bytes) -> str`. Lowercase hex SHA-256.
  - `class EncodingError(ValueError)`.

- [ ] **Step 1: Scaffold.** `pyproject.toml` with project name `wgdt-host`, `requires-python = ">=3.14"`, dependency `torch==2.13.0`, `[tool.pytest.ini_options] testpaths = ["tests"]`, packages `host*`. `.gitignore` with `__pycache__/`, `.pytest_cache/`, `runs/`.

- [ ] **Step 2: Write the failing tests**

```python
import json, struct, torch, pytest
from host.encoding import encode_tensor_set, decode_tensor_set, content_id, EncodingError

def probe():
    return {"x": torch.arange(16, dtype=torch.float32).reshape(8, 2), "y": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])}

def test_probe_layout():
    data = encode_tensor_set(probe())
    assert data[:4] == b"WGTS"
    assert struct.unpack_from("<I", data, 4)[0] == 1
    hlen = struct.unpack_from("<I", data, 8)[0]
    header = json.loads(data[12:12 + hlen])
    assert header == {"tensors": [
        {"dtype": "float32", "name": "x", "nbytes": 64, "offset": 0, "shape": [8, 2], "wire_dtype": "float32"},
        {"dtype": "int64", "name": "y", "nbytes": 32, "offset": 256, "shape": [8], "wire_dtype": "int32"}]}
    assert data[12:12 + hlen] == json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    assert len(data) == 256 + 256 + 32
    assert data[12 + hlen:256] == bytes(256 - 12 - hlen)          # zero padding

def test_round_trip_all_dtypes():
    ts = {"f": torch.randn(3, 4), "i32": torch.tensor([1, -2], dtype=torch.int32), "i64": torch.tensor([5, -7]),
          "b": torch.tensor([True, False, True]), "u8": torch.tensor([0, 255], dtype=torch.uint8),
          "scalar": torch.tensor(0.1), "empty": torch.zeros(0, 2)}
    out = decode_tensor_set(encode_tensor_set(ts))
    assert list(out) == list(ts)
    for k in ts:
        assert out[k].dtype == ts[k].dtype and torch.equal(out[k], ts[k])

def test_bool_wire_is_uint32():
    data = encode_tensor_set({"b": torch.tensor([True, False])})
    assert data[256:264] == struct.pack("<II", 1, 0)

def test_deterministic_and_content_id():
    a, b = encode_tensor_set(probe()), encode_tensor_set(probe())
    assert a == b and content_id(a) == content_id(b) and len(content_id(a)) == 64

def test_non_contiguous_is_row_major():
    w = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    assert encode_tensor_set({"w": w}) == encode_tensor_set({"w": w.contiguous()})

@pytest.mark.parametrize("t", [torch.tensor([2**31]), torch.tensor([-2**31 - 1]), torch.zeros(2, dtype=torch.float64)])
def test_encoder_rejects(t):
    with pytest.raises(EncodingError):
        encode_tensor_set({"t": t})
```

Plus one parametrized `test_decoder_rejects(corrupt, message)` that starts from `encode_tensor_set(probe())`, corrupts it, and asserts `EncodingError` whose message contains the given text. One case per decoder check in spec/encoding.md: bad magic (`"magic"`), version 2 (`"version"`), header_len past end (`"header"`), header not JSON (`"header"`), duplicate name (`"duplicate"`), dtype pair `int64`/`float32` (`"dtype"`), wrong `nbytes` (`"nbytes"`), offset 100 (`"offset"`), truncated data (`"past the end"`). Header edits are done by decoding the header JSON, changing it, and rebuilding the file with the original data region.

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/host/test_encoding.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'host.encoding'`

- [ ] **Step 4: Implement `host/encoding.py`** per spec/encoding.md. Keep one dtype table (logical name → torch dtype, wire torch dtype, wire name) and use it in both directions. Encode via `t.contiguous().to(wire_dtype).numpy().astype("<…").tobytes()` (range-check int64 before casting). Decode with `torch.frombuffer(bytearray(slice), dtype=wire)` then convert to the logical dtype (`!= 0` for bool).

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/host/test_encoding.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore host/__init__.py host/encoding.py tests/host/test_encoding.py
git commit -m "feat(host): tensor set encoding per spec/encoding.md"
```

---

### Task 2: Spiral model and dataset

**Files:**
- Create: `host/models/__init__.py`, `host/models/spiral.py`
- Test: `tests/host/test_exporter.py` (first test in that file)

**Interfaces:**
- Produces:
  - `make_spiral(n_per_class: int = 300, classes: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]`: x float32 `[n_per_class*classes, 2]`, y int64. Rows are shuffled with a `torch.Generator` seeded by `seed`.
  - `spiral_mlp(seed: int = 0) -> nn.Sequential`: `Linear(2,16) → Tanh → Linear(16,3)`, initialised under `torch.manual_seed(seed)`.
  - `spiral_loss(logits: Tensor, y: Tensor) -> Tensor`: `F.cross_entropy(logits, y)`.

- [ ] **Step 1: Write the failing test**

```python
from host.models.spiral import make_spiral, spiral_mlp

def test_spiral_shapes_and_determinism():
    x, y = make_spiral()
    assert x.shape == (900, 2) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and set(y.tolist()) == {0, 1, 2}
    x2, y2 = make_spiral()
    assert torch.equal(x, x2) and torch.equal(y, y2)
    m1, m2 = spiral_mlp(), spiral_mlp()
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
```

- [ ] **Step 2: Run to verify it fails.** Run: `python -m pytest tests/host/test_exporter.py -v`. Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement `host/models/spiral.py`.** Standard 3-arm spiral (class k: radius r ∈ [0,1], angle = 4·k + 4·r + noise·0.2, point = r·(sin θ, cos θ)), noise from the seeded generator.

- [ ] **Step 4: Run to verify it passes.** Same command, expected PASS.

- [ ] **Step 5: Commit**

```bash
git add host/models tests/host/test_exporter.py
git commit -m "feat(host): spiral dataset and MLP"
```

---

### Task 3: Exporter (M2)

**Files:**
- Create: `host/exporter/__init__.py`, `host/exporter/trace.py`, `host/exporter/to_ir.py`
- Test: `tests/host/test_exporter.py`

**Interfaces:**
- Consumes: `spiral_mlp`, `spiral_loss`, `make_spiral` (Task 2).
- Produces:
  - `trace_step(model: nn.Module, loss_fn: Callable[[Tensor, Tensor], Tensor], example_x: Tensor, example_y: Tensor) -> torch.fx.GraphModule`. Traces `step(params: dict[str, Tensor], x, y, lr) -> (dict[str, Tensor], Tensor)`, where `lr` is a 0-dim float32 tensor, with `make_fx(..., decomposition_table=core_aten_decompositions(), tracing_mode="fake")`. The step uses `torch.func.grad_and_value` and `functional_call`, and `new[k] = params[k] - lr * grads[k]`. Params are `dict(model.named_parameters())` in that order (detached).
  - `graph_to_ir(gm: torch.fx.GraphModule, param_names: list[str], batch_size: int) -> dict`. Placeholders map by position: params in `param_names` order, then `x`, `y`, `lr`. Outputs: new params in the same order, then loss.
  - `@dataclass class ExportResult: ir: dict; weights: dict[str, Tensor]` (weights = detached clones in `named_parameters` order).
  - `export(model, loss_fn, example_x, example_y) -> ExportResult`.
  - `class ExportError(Exception)`.

- [ ] **Step 1: Write the failing tests**

```python
import json, torch, torch.nn as nn, pytest
from host.exporter import export, ExportError
from host.models.spiral import spiral_mlp, spiral_loss, make_spiral

def spiral_export():
    x, y = make_spiral()
    return export(spiral_mlp(), spiral_loss, x[:8], y[:8])

def test_spiral_ir_structure():
    ir = spiral_export().ir
    assert (ir["format"], ir["version"], ir["torch_version"], ir["batch_size"]) == ("wgdt-ir", 1, "2.13.0", 8)
    roles = [(i["role"], i.get("state_dict") or i.get("batch_name") or i.get("hyper_name")) for i in ir["inputs"]]
    assert roles == [("param", "0.weight"), ("param", "0.bias"), ("param", "2.weight"), ("param", "2.bias"),
                     ("batch", "x"), ("batch", "y"), ("hyper", "lr")]
    assert ir["inputs"][5]["dtype"] == "int64" and ir["inputs"][6]["shape"] == []
    assert len(ir["nodes"]) == 62 and len(ir["ops"]) == 21            # pinned torch 2.13.0, from the spike
    assert ir["ops"] == sorted({n["op"] for n in ir["nodes"]})
    params = [i["name"] for i in ir["inputs"] if i["role"] == "param"]
    assert [o["replaces"] for o in ir["outputs"] if o["role"] == "param"] == params
    assert [o["role"] for o in ir["outputs"]].count("loss") == 1
    json.dumps(ir, allow_nan=False)                                     # strict JSON (Review Focus 2)

def test_values_are_tagged():
    nodes = {n["op"]: n for n in spiral_export().ir["nodes"]}
    assert nodes["aten.permute.default"]["args"][1] == [1, 0]
    assert nodes["aten._to_copy.default"]["kwargs"] == {"dtype": {"dtype": "float32"}}   # device kwarg dropped
    assert all(isinstance(a, dict) and "ref" in a for a in nodes["aten.addmm.default"]["args"])

def test_nested_names_link_by_state_dict():                            # Review Focus 1
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.encoder = nn.Sequential(nn.Linear(2, 4)); self.head = nn.Linear(4, 3)
        def forward(self, x): return self.head(torch.tanh(self.encoder(x)))
    net = Net()
    res = export(net, spiral_loss, torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))
    assert [i["state_dict"] for i in res.ir["inputs"] if i["role"] == "param"] == list(dict(net.named_parameters()))
    assert list(res.weights) == list(dict(net.named_parameters()))

@pytest.mark.parametrize("layer, word", [(nn.Dropout(0.5), "random"), (nn.BatchNorm1d(16), "in-place")])
def test_refused_layers(layer, word):
    model = nn.Sequential(nn.Linear(2, 16), layer, nn.Linear(16, 3)).train()
    with pytest.raises(ExportError, match=word):
        export(model, spiral_loss, torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))
```

- [ ] **Step 2: Run to verify they fail.** Run: `python -m pytest tests/host/test_exporter.py -v`. Expected: the new tests FAIL with `ModuleNotFoundError: host.exporter`.

- [ ] **Step 3: Implement `trace_step` in `host/exporter/trace.py`.**

- [ ] **Step 4: Implement `graph_to_ir` and `export`** in `host/exporter/to_ir.py`, re-exported from `host/exporter/__init__.py`. Rules from spec/ir.md, each raising `ExportError` with the word the tests match:
  - Value encoding: fx `Node` → `{"ref": name}`; int/bool as is (ints must fit int32); finite float as is; non-finite → `{"float": "inf" | "-inf" | "nan"}`; list/tuple → list; `None` → `null`; `torch.dtype` → `{"dtype": name}`; anything else → error.
  - Drop `device`, `layout`, `pin_memory`, `memory_format` kwargs only if they're `cpu` / `torch.strided` / `False` / `preserve_format` or `contiguous_format`.
  - Refuse: `node.target._schema.is_mutable` → `"in-place"`; `torch.Tag.nondeterministic_seeded in node.target.tags` → `"random"`; `operator.getitem` → `"multi-output"`; any `call_function` target that isn't a `torch._ops.OpOverload` → `"unsupported"`; dtype outside the allowed set → `"dtype"`.
  - `out` = `{"dtype", "shape"}` from `node.meta["val"]`; `op` = `str(node.target)`.
  - `torch_version` = `torch.__version__.split("+")[0]`.

- [ ] **Step 5: Run to verify they pass.** Run: `python -m pytest tests/host/test_exporter.py -v`. Expected: all PASS. If BatchNorm raises a different error, adjust the matched word only after confirming the exporter's error names the actual problem (buffer update).

- [ ] **Step 6: Commit**

```bash
git add host/exporter tests/host/test_exporter.py
git commit -m "feat(host): M2 exporter traces a training step to IR"
```

---

### Task 4: IR validation (M3)

**Files:**
- Create: `host/interp/__init__.py`, `host/interp/validate.py`
- Test: `tests/host/test_validate.py`

**Interfaces:**
- Consumes: `export` (Task 3) to get a valid IR in tests.
- Produces: `validate_ir(ir: dict) -> None`; `class IRError(ValueError)` with `.problems: list[str]`. All problems are collected and reported together.

- [ ] **Step 1: Write the failing tests.** A helper `spiral_ir()` returns `copy.deepcopy` of the exported spiral IR. `test_valid_spiral_passes` calls `validate_ir` with no error. Then one parametrized `test_rejects(mutate, message)`. Each case changes one thing and asserts `IRError` whose `str()` contains `message`:

| Mutation | message |
|---|---|
| `ir["format"] = "x"` | `format` |
| `ir["version"] = 2` | `version` |
| a node's `name` set equal to an input's name | `duplicate` |
| first node's first arg → `{"ref": "nope"}` | `unknown ref` |
| first node's first arg → ref to the last node | `unknown ref` |
| a node's `out.dtype = "float64"` | `dtype` |
| a node's `out.shape = [8, "B"]` | `shape` |
| remove one op from `ops` | `ops` |
| remove the `loss` output | `loss` |
| remove one `param` output | `replaces` |
| `x` input shape `[4, 2]` | `batch_size` |

Plus `test_reports_all_problems`: two mutations at once give `len(err.problems) == 2`.

- [ ] **Step 2: Run to verify they fail.** Run: `python -m pytest tests/host/test_validate.py -v`. Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement `validate_ir`** covering exactly the Validation section of spec/ir.md: format/version; unique names across inputs and nodes; refs only to inputs or earlier nodes (walk args/kwargs recursively); allowed dtypes; integer-only shapes; `ops` equals the sorted set of node ops; each param replaced exactly once with the same dtype/shape; exactly one `float32 []` loss; batch inputs' first dim equals `batch_size`.

- [ ] **Step 4: Run to verify they pass.** Same command, all PASS.

- [ ] **Step 5: Commit**

```bash
git add host/interp/__init__.py host/interp/validate.py tests/host/test_validate.py
git commit -m "feat(host): M3 validates IR graphs"
```

---

### Task 5: Running a graph (M3)

**Files:**
- Create: `host/interp/run.py` (re-export from `host/interp/__init__.py`)
- Test: `tests/host/test_run.py`

**Interfaces:**
- Consumes: `validate_ir`, `IRError` (Task 4); `trace_step`, `export` (Task 3); spiral helpers (Task 2).
- Produces:
  - `run_step(ir: dict, params: Mapping[str, Tensor], batch: Mapping[str, Tensor], hyper: Mapping[str, float]) -> tuple[dict[str, Tensor], Tensor]`. Keys: params by `state_dict` name, batch by `batch_name`, hyper by `hyper_name`. Returns new params by `state_dict` name, plus the loss.
  - `run_chunk(ir: dict, weights: Mapping[str, Tensor], chunk: Mapping[str, Tensor], hyper: Mapping[str, float]) -> tuple[dict[str, Tensor], list[float]]`. Steps = rows ÷ `batch_size`; step i uses rows `[i*B, (i+1)*B)`; each step's new params feed the next. A probe is a chunk of B rows (1 step).
  - `class InputError(ValueError)`.

- [ ] **Step 1: Write the failing tests**

```python
def spiral():
    x, y = make_spiral(); res = export(spiral_mlp(), spiral_loss, x[:8], y[:8])
    return res.ir, res.weights, x, y

def test_step_matches_traced_graph_exactly():
    x, y = make_spiral(); model = spiral_mlp(); res = export(model, spiral_loss, x[:8], y[:8])
    gm = trace_step(model, spiral_loss, x[:8], y[:8])   # retraced with real tensors for comparison
    new_g, loss_g = gm(dict(res.weights), x[:8], y[:8], torch.tensor(0.1))
    new_m, loss_m = run_step(res.ir, res.weights, {"x": x[:8], "y": y[:8]}, {"lr": 0.1})
    assert torch.equal(loss_m, loss_g) and all(torch.equal(new_m[k], new_g[k]) for k in res.weights)

def test_chunk_matches_eager_sgd():
    ir, w, x, y = spiral()
    w_m, losses = run_chunk(ir, w, {"x": x[:40], "y": y[:40]}, {"lr": 0.1})
    ref, eager = spiral_mlp(), []
    for i in range(5):
        loss = spiral_loss(ref(x[i*8:(i+1)*8]), y[i*8:(i+1)*8])
        ref.zero_grad(); loss.backward(); eager.append(loss.item())
        with torch.no_grad():
            for p in ref.parameters(): p -= 0.1 * p.grad
    assert len(losses) == 5 and max(abs(a - b) for a, b in zip(losses, eager)) < 1e-6
    assert all(torch.allclose(w_m[k], v, atol=1e-6) for k, v in ref.state_dict().items())

def test_chunk_rows_must_be_multiple_of_batch():                     # Review Focus 4
    ir, w, x, y = spiral()
    with pytest.raises(InputError, match="multiple of 8"):
        run_chunk(ir, w, {"x": x[:20], "y": y[:20]}, {"lr": 0.1})

@pytest.mark.parametrize("change, word", [
    (lambda w: w.pop("0.bias"), "missing"),
    (lambda w: w.__setitem__("extra", torch.zeros(1)), "unexpected"),
    (lambda w: w.__setitem__("0.weight", torch.zeros(2, 16)), "shape")])
def test_weights_must_match_graph(change, word):                      # Review Focus 3
    ir, w, x, y = spiral(); w = dict(w); change(w)
    with pytest.raises(InputError, match=word):
        run_step(ir, w, {"x": x[:8], "y": y[:8]}, {"lr": 0.1})
```

`trace_step` returns a GraphModule traced in fake mode; calling it with real tensors runs real ATen ops. If torch refuses to run a fake-traced module with real inputs, retrace with `tracing_mode="real"` in this test only (keep `trace_step`'s signature; add a `tracing_mode: str = "fake"` keyword).

- [ ] **Step 2: Run to verify they fail.** Run: `python -m pytest tests/host/test_run.py -v`. Expected: FAIL, `ImportError: cannot import name 'run_step'`.

- [ ] **Step 3: Implement `run_step` and `run_chunk`.** `run_step` validates the IR (`run_chunk` validates once, then calls an internal per-step function), checks the inputs against the graph (names, dtype, shape, raising `InputError`), binds them, then walks `nodes`: resolve `op` `"aten.<op>.<overload>"` to `getattr(getattr(torch.ops.aten, op), overload)`, decode values (`ref` → env, `{"float"}` → `float(...)`, `{"dtype"}` → `getattr(torch, name)`), and call it. Hypers become 0-dim tensors of the input's dtype.

- [ ] **Step 4: Run to verify they pass.** Same command, all PASS.

- [ ] **Step 5: Commit**

```bash
git add host/interp/run.py host/interp/__init__.py tests/host/test_run.py
git commit -m "feat(host): M3 runs IR graphs matching the traced graph exactly"
```

---

### Task 6: Spiral fixtures, training sanity check, spec correction

**Files:**
- Create: `scripts/make_fixtures.py`, `fixtures/ir/spiral_mlp/*` (generated), `tests/host/test_fixtures.py`
- Modify: `spec/ir.md` (Tests section), `docs/plans.md` (status checklist)

**Interfaces:**
- Consumes: everything above.
- Produces: `make_spiral_fixtures(out_dir: Path) -> None`, and the fixture files that build step 2 (M4/M5) tests against:

| File | Contents |
|---|---|
| `graph.json` | exported IR, `json.dumps(ir, indent=1, allow_nan=False)` + newline |
| `weights.wgts` | initial weights (`spiral_mlp(seed=0)`) |
| `probe.wgts` | `x`, `y`: rows 0–7 of `make_spiral()` |
| `chunk.wgts` | `x`, `y`: rows 8–47 (5 steps) |
| `after_probe.wgts` | M3 weights after the probe, from `weights.wgts` |
| `after_chunk.wgts` | M3 weights after the chunk, continuing from `after_probe` (the real round flow) |
| `expected.json` | `{"lr": 0.1, "probe_loss": float, "chunk_losses": [5 floats]}` |

- [ ] **Step 1: Write the failing tests**

```python
FIX = Path("fixtures/ir/spiral_mlp")

def test_fixtures_regenerate_byte_identical(tmp_path):
    make_spiral_fixtures(tmp_path)
    for f in sorted(FIX.iterdir()):
        assert (tmp_path / f.name).read_bytes() == f.read_bytes(), f.name

def test_m3_reproduces_fixtures_exactly():
    ir = json.loads((FIX / "graph.json").read_text()); load = lambda n: decode_tensor_set((FIX / n).read_bytes())
    exp = json.loads((FIX / "expected.json").read_text())
    w1, l1 = run_chunk(ir, load("weights.wgts"), load("probe.wgts"), {"lr": exp["lr"]})
    w2, l2 = run_chunk(ir, w1, load("chunk.wgts"), {"lr": exp["lr"]})
    assert l1 == [exp["probe_loss"]] and l2 == exp["chunk_losses"]
    for got, name in ((w1, "after_probe.wgts"), (w2, "after_chunk.wgts")):
        assert all(torch.equal(got[k], v) for k, v in load(name).items())

def test_training_reduces_loss():
    # 10 epochs over make_spiral() with B=8, lr=0.5 via run_chunk (one chunk per epoch):
    # mean loss of the last epoch < 0.5 * mean loss of the first epoch
    ...
```

- [ ] **Step 2: Run to verify they fail.** Run: `python -m pytest tests/host/test_fixtures.py -v`. Expected: FAIL, `ModuleNotFoundError: scripts.make_fixtures` (add an empty `scripts/__init__.py`).

- [ ] **Step 3: Implement `scripts/make_fixtures.py`.** `make_spiral_fixtures(out_dir)` builds the table above with `encode_tensor_set`; `if __name__ == "__main__":` writes to `fixtures/ir/spiral_mlp`. Write files with `write_bytes` (no newline translation).

- [ ] **Step 4: Generate the fixtures.** Run: `python -m scripts.make_fixtures`. Expected: 7 files in `fixtures/ir/spiral_mlp/`. Add `fixtures/**/*.wgts binary` to a new `.gitattributes`, so git never rewrites line endings in them.

- [ ] **Step 5: Run the whole suite.** Run: `python -m pytest -v`. Expected: all PASS.

- [ ] **Step 6: Correct the spec and status.** In `spec/ir.md` → Tests, replace "M3 loads and validates the graph and matches eager PyTorch exactly." with "M3 loads and validates the graph, matches the traced graph exactly, and matches eager PyTorch within 1e-6 (decompositions reorder arithmetic)." and "produced by eager PyTorch" with "produced by M3". In `docs/plans.md` Status, tick "Build step 1".

- [ ] **Step 7: Commit**

```bash
git add scripts fixtures .gitattributes tests/host/test_fixtures.py spec/ir.md docs/plans.md
git commit -m "feat(host): spiral fixtures for M4/M5; correct M3 exactness wording in IR spec"
```
