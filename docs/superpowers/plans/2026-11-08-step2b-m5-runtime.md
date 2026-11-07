# Build Step 2b: M5 Runtime + M10 Device Half Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the whole training graph on the GPU: load a graph once, keep the weights on the GPU, train N steps per chunk (probe, then chunk, continuing), and read the weights back once. Results match M3 within the verification tolerance, including over a full epoch.

**Architecture:** `device/runtime.js` compiles one pipeline per node at load time (shapes are fixed) and allocates one persistent GPU buffer per graph value. A chunk is uploaded to the GPU once (`device/data.js`, the M10 device half). Each step copies the next B rows into the batch-input buffers, dispatches all nodes in one compute pass, copies the loss into a losses buffer, and copies the new params back into the param-input buffers. All steps of a chunk go into one command buffer: one submit, one readback of the losses. Weights are read only when asked.

**Tech Stack:** Plain JS ES modules in `device/` (no build step), tests in headless Chrome via the existing harness (`device/tests/browser.js`, `cases.js`). Python side: torch 2.13.0 for one new fixture.

**Spec:** [spec/ir.md](../../../spec/ir.md) ("Running a graph"), [spec/encoding.md](../../../spec/encoding.md), [spec/protocol.md](../../../spec/protocol.md) (probe then job, continuing from probe weights); decisions in [docs/assumptions.md](../../assumptions.md).

## Global Constraints

- **GPU only;** the device comes from `getDevice()` (browser WebGPU). The runtime must not touch the DOM, because M8 runs it in a web worker.
- **Shapes are fixed per graph:** compile every node's pipeline once in `loadGraph`, never per step.
- **Weights stay on the GPU between `runChunk` calls.** A probe followed by a chunk continues from the probe's weights (protocol round flow).
- **A chunk's rows must be a positive multiple of `ir.batch_size`;** steps = rows ÷ B. Step i uses rows `[i·B, (i+1)·B)`.
- **One submit per `runChunk`,** with losses read back once at the end. Weights are read back only by `readWeights()`.
- **Tolerance vs M3:** `|gpu − ref| ≤ 1e-4 · (1 + |ref|)` elementwise for weights and losses (the decided verification tolerance). Kernel-level tests keep their tighter 1e-5 rule.
- **Error messages mirror M3's `InputError` words:** `missing`, `unexpected`, `shape`, `dtype`, `multiple of`.
- Tests: `npm test` in `device/`; `python -m pytest -q -p no:logging` at the root.

## Review Focus

1. **Continuation:** `runChunk(probe)` then `runChunk(chunk)` must equal M3's probe-then-chunk (`after_chunk.wgts`). This proves weights carry over and the chunk buffer is replaced correctly between calls of different sizes (8 rows, then 40). Task 4.
2. **Error accumulation over many steps:** a full epoch (112 steps) must stay within tolerance of M3. Task 5.
3. **Bad chunks:** 20 rows (not a multiple of 8) and 0 rows are both refused with clear errors; neither silently trains nothing. Task 4.
4. **Weights that don't match the graph:** a missing, extra or wrong-shape weight is refused by `setWeights`, naming the key. Task 3.
5. **Device lost:** after the GPU device is lost, `runChunk` and `readWeights` reject with `"device lost"` instead of hanging or returning garbage. Task 6.

---

## File structure

```
scripts/make_fixtures.py          + epoch.wgts, after_epoch.wgts, epoch_losses in expected.json (Task 1)
tests/host/test_fixtures.py       + the epoch files in the tolerance checks
fixtures/ir/spiral_mlp/           + epoch.wgts, after_epoch.wgts (regenerated expected.json)
device/gpu.js                     + compileNode (extracted from runNode); runNode reuses it (Task 2)
device/data.js                    M10 device half: uploadChunk (Task 4)
device/runtime.js                 loadGraph -> Runtime { setWeights, runChunk, readWeights, destroy } (Tasks 3–6)
device/tests/cases.js             + page-side runtime helpers (loadFixture, runtime scenarios)
device/tests/runtime.test.js
```

**Interfaces (used across tasks):**
```js
// gpu.js
compileNode(device, node, metaOf) -> { pipeline: GPUComputePipeline, refs: string[], numel: number, code: string }
// data.js
uploadChunk(device, ir, chunk: Map<batchName, Tensor>) -> { buffers: Map<batchName, GPUBuffer>, rows: number, rowBytes: Map<batchName, number> }
// runtime.js
loadGraph(device, ir) -> Promise<Runtime>          // throws listing every unsupported op
class Runtime {
  setWeights(weights: Map<stateDictName, Tensor>): void
  runChunk(chunk: Map<batchName, Tensor>, hyper: { [hyperName]: number }) -> Promise<{ losses: number[], steps: number, gpuMs: number }>
  readWeights() -> Promise<Map<stateDictName, Tensor>>   // in state_dict order
  destroy(): void
}
```

---

### Task 1: An epoch-long fixture from M3

**Files:** Modify `scripts/make_fixtures.py`, `tests/host/test_fixtures.py`; regenerate `fixtures/ir/spiral_mlp/`.

**Interfaces:** Produces `epoch.wgts` (`x`, `y`: the first 896 rows of `make_spiral()`, i.e. 112 steps of B = 8), `after_epoch.wgts` (M3 weights after running `epoch.wgts` from `weights.wgts` at lr 0.1), and `"epoch_losses"` (112 floats) in `expected.json`.

- [ ] **Step 1: Write the failing test.** Add `"epoch.wgts"` and `"after_epoch.wgts"` to `TENSOR_FILES` in `test_fixtures.py`, and extend `test_m3_reproduces_fixtures` with: `w3, l3 = run_chunk(ir, load("weights.wgts"), load("epoch.wgts"), {"lr": exp["lr"]})`, then `len(l3) == 112`, the losses within `TOL` of `exp["epoch_losses"]`, and `_close(w3, load("after_epoch.wgts"))`.
- [ ] **Step 2: Run to verify it fails.** Run: `python -m pytest tests/host/test_fixtures.py -q -p no:logging`. Expected: FAIL (file list mismatch / missing `epoch.wgts`).
- [ ] **Step 3: Implement** the three additions in `make_spiral_fixtures`, then regenerate: `python -m scripts.make_fixtures`. Also regenerate the kernel cases (`python -m scripts.make_kernel_cases`), which must be unchanged.
- [ ] **Step 4: Run to verify it passes.** Run: `python -m pytest -q -p no:logging`. Expected: all pass. `git status` shows only the new files plus `expected.json` changed under `fixtures/ir/spiral_mlp/`, with the existing `.wgts` files byte-identical.
- [ ] **Step 5: Commit** `feat(host): epoch-long M3 fixture for the M5 runtime`.

---

### Task 2: Extract `compileNode`

**Files:** Modify `device/gpu.js`; test in `device/tests/encoding.test.js`.

**Interfaces:** Produces `compileNode(device, node, metaOf)`, which does the kernel lookup (`"no kernel for <op>"`), generation, and `createShaderModule` + `createComputePipeline` inside a validation error scope that is always popped. It throws with the node name, op, error and WGSL on a compile error. `runNode` calls it and keeps its behaviour.

- [ ] **Step 1: Write the failing test** `compileNode returns a pipeline and reports bad WGSL`: in the page, `compileNode` on the real `tanh` node returns `{ pipeline, refs: ['addmm'], numel: 128 }`. A registry entry temporarily added for a test op (`KERNELS['test.bad'] = () => ({ code: 'not wgsl', refs: [], numel: 1 })`, removed afterwards) makes it reject with `/test.bad/`.
- [ ] **Step 2: Run to verify it fails** (`compileNode` is not exported).
- [ ] **Step 3: Implement,** and switch `runNode` to use it.
- [ ] **Step 4: Run the whole JS suite.** Expected: all pass (the existing 21 + 1).
- [ ] **Step 5: Commit** `refactor(device): compileNode shared by runNode and the runtime`.

---

### Task 3: Runtime core: load, set weights, one step, read weights

**Files:** Create `device/runtime.js`; extend `device/tests/cases.js`; create `device/tests/runtime.test.js`.

**Interfaces:**
- Consumes: `compileNode` (Task 2), `getDevice`, `decodeTensorSet`, `DTYPES`.
- Produces: `loadGraph`, `Runtime.setWeights`, a first `Runtime.runChunk` (a chunk of exactly B rows is enough for this task's test), `Runtime.readWeights`, `Runtime.destroy`. In `cases.js`: `loadSpiralFixture()` (graph + every `.wgts` + `expected.json`), `runtimeScenario(name)`, which runs a named scenario in the page and returns plain JSON `{ losses, weights: {name: number[]}, steps }`, and a `compareToFixture(result, weightsFile, expectedLosses)` returning a list of mismatch messages under the Global Constraints tolerance.

- [ ] **Step 1: Write failing tests** in `runtime.test.js`:
  - `probe step matches M3`: scenario `probe`, meaning `setWeights(weights.wgts)`, then `runChunk(probe.wgts, {lr})`, then `readWeights()`. Expect `steps === 1`, `losses` ≈ `[probe_loss]`, weights ≈ `after_probe.wgts`, no mismatches.
  - `loadGraph lists every unsupported op`: a copy of the spiral graph with two node ops renamed to `aten.foo.default` and `aten.bar.default` (and `ops` updated) rejects with a message containing both names.
  - `setWeights refuses weights that don't match the graph` (Review Focus 4): drop `0.bias` → `/missing/`; add `extra` → `/unexpected/`; `0.weight` as `[2,16]` → `/shape/`.
- [ ] **Step 2: Run to verify they fail** (`runtime.js` is missing).
- [ ] **Step 3: Implement.**
  - `loadGraph`: collect ops with no entry in `KERNELS` and throw once listing them all. Build `metaOf`, then call `compileNode` for every node. Create a STORAGE buffer for every input and node output, sized `max(4, numel·4)`, with usage `STORAGE | COPY_SRC | COPY_DST`. Create a bind group per node from its `refs` plus its output buffer.
  - `setWeights`: check keys, dtypes and shapes against the param inputs (by `state_dict`), then `writeBuffer` each.
  - `runChunk`: write the hyper scalars, encode the step (below), submit, and read the loss.
  - `readWeights`: copy every param-input buffer into one MAP_READ staging buffer, map it once, and slice it into Tensors.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(device): M5 runtime core — load graph, weights on GPU, one step`.

---

### Task 4: Chunks of many steps, continuation, M10 device half

**Files:** Create `device/data.js`; modify `device/runtime.js`; extend tests.

**Interfaces:**
- Produces: `uploadChunk(device, ir, chunk)`, which checks that every batch input is present with the graph's dtype and per-row shape, that all batch tensors have the same row count, and that the row count is a positive multiple of B (`"multiple of <B>"`; 0 rows → `"no rows"`). It uploads each batch tensor into its own STORAGE | COPY_SRC buffer.
- `runChunk` for any number of steps: per step, `copyBufferToBuffer(chunkBuf[name], i·rowBytes·B, inputBuf[name], 0, rowBytes·B)` for each batch input; one compute pass dispatching every node in order; copy the loss output to `lossesBuf` at offset `i·4`; copy each new param output into its param-input buffer. All steps go into one encoder and one submit, with losses read back once. Chunk buffers are destroyed after the run.

- [ ] **Step 1: Write failing tests:**
  - `probe then chunk continues from the probe weights` (Review Focus 1): scenario `probe+chunk` → losses ≈ `[probe_loss, ...chunk_losses]`, steps 1 then 5, final weights ≈ `after_chunk.wgts`.
  - `bad chunks are refused` (Review Focus 3): 20 rows → `/multiple of 8/`; 0 rows → `/no rows/`; a chunk missing `y` → `/missing/`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** `data.js` and the multi-step `runChunk`.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(device): multi-step chunks on the GPU; M10 device half uploads chunks`.

---

### Task 5: A full epoch on the GPU, and training actually works

**Files:** Extend tests (and `runtime.js` only if needed).

**Interfaces:** `runChunk` returns `gpuMs`: wall time from submit to losses read back (`performance.now()`), for M11 logging later.

- [ ] **Step 1: Write failing tests:**
  - `a full epoch matches M3` (Review Focus 2): scenario `epoch`, meaning `setWeights(weights.wgts)`, `runChunk(epoch.wgts)` → 112 losses ≈ `epoch_losses`, weights ≈ `after_epoch.wgts`.
  - `training on the GPU reduces the loss`: 10 epochs of `epoch.wgts` at lr 0.5 → the mean loss of the last epoch < 0.5 × the first, and `gpuMs > 0` on every run.
- [ ] **Step 2: Run to verify they fail** (the epoch scenario and `gpuMs` don't exist yet).
- [ ] **Step 3: Implement** the scenarios in `cases.js` and `gpuMs` in `runChunk`.
- [ ] **Step 4: Run to verify they pass.** If the epoch exceeds the tolerance, investigate the cause with superpowers:systematic-debugging. Never loosen the tolerance.
- [ ] **Step 5: Commit** `feat(device): full-epoch GPU training matches M3`.

---

### Task 6: Device lost

**Files:** Modify `device/runtime.js`, `device/gpu.js` (`getDevice` must stop caching a lost device); extend tests.

**Interfaces:** `Runtime` watches `device.lost`. Once it resolves, `runChunk`/`readWeights`/`setWeights` throw `Error` containing `"device lost"`. `getDevice()` resets its cache when its device is lost, so the next call gets a fresh device.

- [ ] **Step 1: Write the failing test** `a lost device fails clearly, and getDevice recovers` (Review Focus 5): load the runtime with the fixture weights, call `device.destroy()`, then `runChunk(probe)` rejects `/device lost/` and `readWeights()` rejects `/device lost/`. A new `await getDevice()` returns a different, working device: `loadGraph` plus the probe scenario on it matches `after_probe.wgts`.
- [ ] **Step 2: Run to verify it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the whole JS and Python suites.** Expected: all pass.
- [ ] **Step 5: Update** `docs/plans.md` Status: tick "Build step 2 (rest): M5 Runtime + device half of M10" and note "full-epoch GPU training matches M3".
- [ ] **Step 6: Commit** `feat(device): runtime fails clearly on device loss; build step 2 complete`.
