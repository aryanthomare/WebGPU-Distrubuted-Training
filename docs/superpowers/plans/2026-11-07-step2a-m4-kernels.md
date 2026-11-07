# Build Step 2a: M4 Kernels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** WGSL kernels for all 21 ATen ops in the spiral graph, each verified on a real GPU against the exact tensors M3 produced for that node.

**Architecture:** A `device/` JavaScript package (plain ES modules, no build step, so the same files later run in the browser worker). Each op maps to a *generator* that takes the node and the shapes of its inputs and returns WGSL source with those shapes baked in as constants. Tests run headless in Node through the `webgpu` package (Dawn, Chrome's engine). Test data comes from one fixture: every intermediate tensor of the spiral probe step, recorded by M3, so each of the 62 nodes is a test case with real inputs and its real expected output.

**Tech Stack:** Node 20, `webgpu@0.6.2` (dev dependency), `node:test` + `node:assert` (built in). Python side: torch 2.13.0 (already in place).

**Spec:** [spec/ir.md](../../../spec/ir.md) (op semantics are PyTorch's), [spec/encoding.md](../../../spec/encoding.md); decisions in [docs/assumptions.md](../../assumptions.md).

## Global Constraints

- **GPU only.** The Node harness refuses a fallback (software) adapter.
- **GPU storage types:** float32 → `f32`; int64 and int32 → `i32`; bool → `u32` (0/1). A 0-d tensor is a 1-element buffer.
- **One thread per output element,** `@workgroup_size(64)`, dispatched as `ceil(numel / 64)` workgroups on x. Skip the dispatch when numel is 0.
- **Shapes are constants baked into the WGSL.** No uniforms, no runtime shape arguments.
- **Bindings:** `@group(0)`; inputs at bindings `0..k-1` in the order the generator lists in `refs`; output at binding `k`. Inputs are `var<storage, read>`, the output `var<storage, read_write>`.
- **Comparison against M3:** int and bool outputs must be exactly equal; float32 outputs need `|gpu − ref| ≤ 1e-5 + 1e-5·|ref|` elementwise, with no NaN/Inf where ref is finite.
- **No new runtime dependencies.** `webgpu` is a dev dependency, used only for Node tests.
- Run JS tests with `npm test` inside `device/` (it runs `node --test tests/`).

**Design choices this plan makes (review at handoff):**
1. Plain JavaScript ES modules, not TypeScript, so there's no build step and the files run as-is in Node and in a browser worker.
2. Kernels are *generated per node* with shapes baked in, since shapes are fixed per graph. Each pipeline is compiled once, at graph load.
3. Simple loops per output element (naive matmul, reductions as loops). Fast enough for the proof of concept; tiling and shared memory belong to the performance sub-project.
4. Kernel test data is recorded from M3 running the real graph, not invented, so indices are valid and every op is tested with the exact shapes and arguments it really gets.

## Review Focus

1. **Extreme values:** `tanh(±100)` must be exactly ±1 and `exp(-100)` must be 0 (no NaN; some backends compute tanh via exp and overflow). `_log_softmax` on logits around ±1000 must be finite (subtract the row max). Test in Tasks 3 and 5.
2. **The ignore value in labels:** `ne.Scalar(y, -100)` on an int64 tensor that *contains* -100 must give 0 there. Real data never has -100. Test in Task 3.
3. **Empty tensors:** a node whose output has 0 elements must not dispatch and must return an empty tensor. Test in Task 3.
4. **Fallback adapter:** `requireRealAdapter` must reject an adapter whose `info.isFallbackAdapter` is true. Test in Task 2.
5. **Broadcast where neither side is a scalar:** `[8,3] * [8,1]`, `[16] + [8,16]` (addmm's bias). Covered by real cases; the elementwise generator must compute broadcast strides generally, not special-case scalars.

Known limit (comment in code as `shortcut:`): 1-D dispatch supports up to 65,535 × 64 ≈ 4.2M output elements per node. Upgrade to 2-D dispatch when a model exceeds it.

---

## File structure

```
host/interp/run.py              + optional `record` argument (Task 1)
scripts/make_kernel_cases.py    writes fixtures/kernels/spiral_probe/env.wgts (Task 1)
fixtures/kernels/spiral_probe/env.wgts   every input + node output of one probe step
tests/host/test_kernel_cases.py
device/package.json             type: module; devDependency webgpu@0.6.2; "test": "node --test tests/"
device/encoding.js              decodeTensorSet (JS side of spec/encoding.md)
device/gpu.js                   requireRealAdapter, getDevice (Node), runNode (single-node runner used by tests and later M5)
device/kernels/index.js         KERNELS registry: op name → generator
device/kernels/wgsl.js          shared helpers: storage type names, index/broadcast snippets, literal formatting
device/kernels/elementwise.js   tanh exp neg mul sub div ne where _to_copy full_like scalar_tensor
device/kernels/layout.js        permute view squeeze unsqueeze
device/kernels/reduce.js        sum _log_softmax
device/kernels/matrix.js        mm addmm
device/kernels/indexing.js      gather scatter
device/tests/encoding.test.js
device/tests/kernels.test.js    real-node cases + the Review Focus synthetic cases
device/tests/helpers.js         loadEnvCases(), close(), tensor builders
```

**Shared JS types (used by every task):**
```js
// Tensor: { dtype: 'float32'|'int32'|'int64'|'bool'|'uint8', shape: number[], data: Float32Array|Int32Array|Uint32Array|Uint8Array }
//   data holds the *wire/GPU* representation: int64 → Int32Array, bool → Uint32Array.
// Meta:   { dtype, shape }
// Generator: (node, metaOf: (refName) => Meta) => { code: string, refs: string[], numel: number }
//   refs: tensor input names in binding order (may omit inputs the op doesn't read, e.g. full_like).
```

---

### Task 1: Record every node's output in M3, and write the kernel-case fixture

**Files:**
- Modify: `host/interp/run.py` (`run_step`, `_execute`)
- Create: `scripts/make_kernel_cases.py`, `fixtures/kernels/spiral_probe/env.wgts`
- Test: `tests/host/test_kernel_cases.py`

**Interfaces:**
- Produces:
  - `run_step(ir, params, batch, hyper, record: dict[str, torch.Tensor] | None = None)`. When given, `record` is filled with every input (by graph name) and every node output (by node name).
  - `make_kernel_cases(out_dir: Path) -> None`: writes `env.wgts`, a tensor set of `record` for the probe step from `fixtures/ir/spiral_mlp` (`weights.wgts`, `probe.wgts`, lr from `expected.json`), in graph order: inputs, then nodes.

- [ ] **Step 1: Write the failing test**

```python
def test_record_has_every_node_and_matches_outputs():
    ir = json.loads((FIX / "graph.json").read_text())
    rec = {}
    new, loss = run_step(ir, load("weights.wgts"), load("probe.wgts"), {"lr": 0.1}, record=rec)
    assert list(rec) == [i["name"] for i in ir["inputs"]] + [n["name"] for n in ir["nodes"]]
    assert torch.equal(rec[next(o["ref"] for o in ir["outputs"] if o["role"] == "loss")], loss)

def test_env_fixture_matches_record(tmp_path):
    make_kernel_cases(tmp_path)
    got = decode_tensor_set((tmp_path / "env.wgts").read_bytes())
    want = decode_tensor_set((ENV / "env.wgts").read_bytes())
    assert list(got) == list(want) and all(torch.allclose(got[k].double(), want[k].double(), atol=1e-6) for k in got)
```
(`FIX = fixtures/ir/spiral_mlp`, `ENV = fixtures/kernels/spiral_probe`, `load` decodes a fixture tensor set.)

- [ ] **Step 2: Run to verify it fails.** Run: `python -m pytest tests/host/test_kernel_cases.py -q -p no:logging`. Expected: FAIL, `unexpected keyword argument 'record'`.
- [ ] **Step 3: Implement** the `record` argument (`_execute` gets `record=None` and writes `env` entries into it), and `scripts/make_kernel_cases.py` with a `__main__` that writes to `fixtures/kernels/spiral_probe`. Call `torch.set_num_threads(1)` as `make_fixtures` does.
- [ ] **Step 4: Generate.** Run: `python -m scripts.make_kernel_cases`. Expected: `fixtures/kernels/spiral_probe/env.wgts` exists.
- [ ] **Step 5: Run to verify it passes,** then the whole Python suite. Run: `python -m pytest -q -p no:logging`. Expected: all pass (55 + 2).
- [ ] **Step 6: Commit**

```bash
git add host/interp/run.py scripts/make_kernel_cases.py fixtures/kernels tests/host/test_kernel_cases.py
git commit -m "feat(host): M3 records intermediates; kernel-case fixture for M4"
```

---

### Task 2: JS package, tensor-set decoder, GPU harness

**Files:**
- Create: `device/package.json`, `device/encoding.js`, `device/gpu.js`, `device/kernels/index.js` (empty `KERNELS = {}`), `device/kernels/wgsl.js`, `device/tests/helpers.js`, `device/tests/encoding.test.js`
- Modify: `.gitignore` (add `node_modules/`)

**Interfaces:**
- Produces:
  - `decodeTensorSet(buf: ArrayBuffer | Uint8Array) -> Map<string, Tensor>`. Same checks and error words as the Python decoder; throws `Error`.
  - `requireRealAdapter(adapter) -> adapter`. Throws `Error` containing `"fallback"` if `adapter?.info?.isFallbackAdapter`, and `"no WebGPU adapter"` if falsy.
  - `getDevice() -> Promise<GPUDevice>` (Node only: `import { create, globals } from 'webgpu'`, assign `globals` to `globalThis`, high-performance adapter, `requireRealAdapter`; cached).
  - `runNode(device, node, inputs: Map<string, Tensor>, metaOf) -> Promise<Tensor>`. Looks up `KERNELS[node.op]`, generates WGSL, uploads `refs` from `inputs`, dispatches, reads back the output as a `Tensor` with `node.out` dtype/shape. Throws `Error` containing `"no kernel"` if the op is missing.
  - `helpers.js`: `loadEnvCases() -> { ir, env: Map<string, Tensor>, metaOf }` (reads `../fixtures/ir/spiral_mlp/graph.json` and `../fixtures/kernels/spiral_probe/env.wgts`); `assertClose(got: Tensor, want: Tensor, label)` implementing the Global Constraints rule; `tensor(dtype, shape, values)` builder.

- [ ] **Step 1: Scaffold** `device/package.json` (`"type": "module"`, `"private": true`, `"scripts": {"test": "node --test tests/"}`, `"devDependencies": {"webgpu": "0.6.2"}`), then run `npm install` in `device/`. Add `node_modules/` to `.gitignore`.
- [ ] **Step 2: Write failing tests** in `encoding.test.js`:
  - `decodes the probe fixture`: `probe.wgts` → keys `['x','y']`; `x.dtype==='float32'`, shape `[8,2]`, `Float32Array`; `y.dtype==='int64'`, `Int32Array`, values equal to the first 8 labels read from `env.wgts`'s `y_1`.
  - `rejects bad magic`: the first byte changed → throws `/magic/`.
  - `requireRealAdapter rejects fallback`: `{info:{isFallbackAdapter:true}}` → throws `/fallback/`; `null` → throws `/no WebGPU adapter/`.
  - `runNode reports missing kernel`: on a real device, a node with `op: 'aten.bogus.default'` → rejects `/no kernel/`.
- [ ] **Step 3: Run to verify they fail.** Run: `npm test` in `device/`. Expected: FAIL, cannot find `../encoding.js`.
- [ ] **Step 4: Implement** `encoding.js`, `gpu.js`, `kernels/index.js`, `kernels/wgsl.js` (`storageType(dtype)` → `'f32'|'i32'|'u32'`, and a helper emitting `fn idx_to_multi(...)` / broadcast-offset code from baked shapes), and `helpers.js`.
- [ ] **Step 5: Run to verify they pass.** Run: `npm test`. Expected: 4 pass.
- [ ] **Step 6: Commit**

```bash
git add .gitignore device/package.json device/package-lock.json device/encoding.js device/gpu.js device/kernels device/tests
git commit -m "feat(device): JS tensor-set decoder and Node GPU harness"
```

---

### Task 3: Elementwise kernels

**Files:**
- Create: `device/kernels/elementwise.js`; register in `device/kernels/index.js`
- Test: `device/tests/kernels.test.js`

**Interfaces:**
- Consumes: `runNode`, `loadEnvCases`, `assertClose`, `tensor` (Task 2).
- Produces: generators for `aten.tanh.default`, `aten.exp.default`, `aten.neg.default`, `aten.mul.Tensor`, `aten.sub.Tensor`, `aten.div.Tensor`, `aten.ne.Scalar`, `aten.where.self`, `aten._to_copy.default`, `aten.full_like.default`, `aten.scalar_tensor.default`. Also a helper `testOps(opNames)` in `kernels.test.js`, reused by later tasks: for every graph node whose op is in `opNames`, `runNode` with its inputs from `env` and `assertClose` against `env.get(node.name)`.

- [ ] **Step 1: Write failing tests**
  - `real nodes: elementwise`: `testOps([...the 11 ops])` (35 nodes).
  - `tanh and exp at extreme values` (Review Focus 1): synthetic node `tanh` on `float32[4] = [-100, -20, 20, 100]` → exactly `[-1, -1, 1, 1]`; `exp` on `[-100, 0, 1, 80]` → `[0, 1, e, exp(80)]` within tolerance, no NaN.
  - `ne with the ignore value present` (Review Focus 2): `ne.Scalar(int64[4] = [0, -100, 2, -100], -100)` → bool `[1, 0, 1, 0]`.
  - `empty output does not dispatch` (Review Focus 3): `full_like(float32[0,3], 0)` → tensor with shape `[0,3]` and `data.length === 0`.
- [ ] **Step 2: Run to verify they fail.** Run: `npm test`. Expected: the new tests FAIL with `no kernel`.
- [ ] **Step 3: Implement `elementwise.js`.** One generic generator: operands are tensor refs or literal scalars (`sub(1, x)`, `ne(x, -100)`, `full_like(x, v)`, `scalar_tensor(v)`). Each tensor operand gets broadcast strides computed against the output shape (stride 0 where the operand's dim is 1 or missing), baked into the WGSL. Per-op expressions: `tanh` → `tanh(clamp(a, -15.0, 15.0))` (Review Focus 1), `exp`, `-a`, `a*b`, `a-b`, `a/b`, `ne` → `select(0u, 1u, a != b)`, `where(c,a,b)` → `select(b, a, c != 0u)`, `_to_copy` → cast to the output storage type, `full_like`/`scalar_tensor` → the literal, cast to the output type (no inputs bound). Literals are emitted with the output's WGSL type (`1.0`, `-100i`).
- [ ] **Step 4: Run to verify they pass.** Run: `npm test`. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add device/kernels device/tests/kernels.test.js
git commit -m "feat(device): elementwise kernels with broadcasting"
```

---

### Task 4: Layout kernels

**Files:** Create `device/kernels/layout.js`; register; extend `device/tests/kernels.test.js`.

**Interfaces:** Produces generators for `aten.permute.default`, `aten.view.default`, `aten.squeeze.dims`, `aten.unsqueeze.default`.

- [ ] **Step 1: Write failing test** `real nodes: layout`: `testOps([...the 4 ops])` (14 nodes). Plus `permute on a 3-d tensor`: `float32[2,3,4]` with values 0..23 and dims `[2,0,1]`, against the expected output written out by hand in the test (computed in JS from the definition `out[i,j,k] = in[j,k,i]`).
- [ ] **Step 2: Run to verify it fails** (`no kernel`).
- [ ] **Step 3: Implement.** `permute`: gather from the input using permuted input strides. `view`/`squeeze`/`unsqueeze`: a straight element copy (`out[i] = in[i]`), since tensors are always packed. All copies, per the decision in assumptions.md.
- [ ] **Step 4: Run to verify it passes.**
- [ ] **Step 5: Commit** `feat(device): layout kernels (copies)`.

---

### Task 5: Reductions

**Files:** Create `device/kernels/reduce.js`; register; extend tests.

**Interfaces:** Produces generators for `aten.sum.dim_IntList`, `aten._log_softmax.default`.

- [ ] **Step 1: Write failing tests**
  - `real nodes: reductions`: `testOps(['aten.sum.dim_IntList', 'aten._log_softmax.default'])` (6 nodes, including `sum` of `bool[8]` → `int64[]`).
  - `log_softmax stays finite on huge logits` (Review Focus 1): `float32[2,3] = [[1000, 0, -1000], [5, 5, 5]]`, dim 1 → row 0 ≈ `[0, -1000, -2000]`, row 1 ≈ `[-ln 3]×3`, all finite.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.** `sum`: args `(x, dims, keepdim=false)`. `dims == []` means all dims. Each output element loops over the reduced dims with baked bounds and strides; bool input accumulates as `i32` count, float as `f32`. `_log_softmax(x, dim, half_to_float=false)`: each output element computes its row's max, then `log(Σ exp(x − max))`, then `x − max − logsum`. Per element is O(row length), which is fine for the proof of concept.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(device): sum and log_softmax kernels`.

---

### Task 6: Matrix multiply

**Files:** Create `device/kernels/matrix.js`; register; extend tests.

**Interfaces:** Produces generators for `aten.mm.default` (`a[M,K] @ b[K,N]`) and `aten.addmm.default` (`bias + a @ b`, bias broadcast to `[M,N]`; the default `beta = alpha = 1`; the spiral graph passes no beta/alpha kwargs; any other value → generator throws `"unsupported"`).

- [ ] **Step 1: Write failing test** `real nodes: matrix`: `testOps(['aten.mm.default', 'aten.addmm.default'])` (5 nodes).
- [ ] **Step 2: Run to verify it fails.**
- [ ] **Step 3: Implement.** One thread per output element `(m, n)`, loop `k` from 0 to K, accumulating in `f32`.
- [ ] **Step 4: Run to verify it passes.**
- [ ] **Step 5: Commit** `feat(device): mm and addmm kernels`.

---

### Task 7: Gather/scatter, and full coverage

**Files:** Create `device/kernels/indexing.js`; register; extend tests.

**Interfaces:** Produces generators for `aten.gather.default` (`out[...i_d...] = x[... index[...] at dim d ...]`) and `aten.scatter.value` (`out = copy of x`; `out[... index[...] at dim d ...] = value`).

- [ ] **Step 1: Write failing tests**
  - `real nodes: indexing`: `testOps(['aten.gather.default', 'aten.scatter.value'])` (2 nodes).
  - `every op in the graph has a kernel`: `ir.ops.every(op => op in KERNELS)` (21 ops).
  - `all 62 nodes match M3`: `testOps(ir.ops)`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.** `gather`: one thread per output element; read the index at the same position, then read `x` with that index on `dim`. `scatter.value`: one thread per element of `x` (= output). Each thread copies `x`, then checks whether any index row targets it along `dim`; with `index` of shape `[8,1]` that's a loop of length `index.shape[dim]`. Avoids write races, and the spiral sizes are tiny.
- [ ] **Step 4: Run to verify they pass.** Run: `npm test` in `device/`, then `python -m pytest -q -p no:logging` at the root. Expected: all pass.
- [ ] **Step 5: Update status** in `docs/plans.md`: under Status, add `- [x] M4: kernels for all 21 spiral ops, verified on GPU against M3 (Node + Dawn)`.
- [ ] **Step 6: Commit** `feat(device): gather/scatter kernels; all 21 spiral ops verified on GPU`.
