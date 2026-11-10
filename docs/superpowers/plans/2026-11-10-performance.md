# Performance (sub-project 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the device's training path fast enough for a `shakespeare_char`-sized transformer: ≥ 400 GFLOP/s on the
Apple M4 for the benchmark step.

**Architecture:** Everything happens inside the device runtime when a graph loads. A pure "lowering" pass
(`device/lower.js`) rewrites the node list (transposed reads, dead nodes, fused element-wise chains); a pure planner
(`device/plan.js`) assigns reusable buffers; kernels get 2-D dispatch and a tiled matmul. The host gets a benchmark
model and a first-round sizing rule. No spec (IR, protocol, encoding) changes.

**Tech Stack:** WGSL / WebGPU in Chrome (playwright-core test page), Node 20 test runner, Python 3.14 + PyTorch, pytest.

**Spec:** `docs/superpowers/specs/2026-11-10-performance-design.md`

## Global Constraints
- No change to `spec/ir.md`, `spec/protocol.md`, `spec/encoding.md`.
- Every existing suite stays green: `python -m pytest -q -p no:logging` (root), `npm test` (`device/`).
- Default WebGPU limits only for kernels: ≤ 256 invocations per workgroup, ≤ 16 KB workgroup storage, ≤ 8 storage
  buffers per kernel. No optional features (`timestamp-query`, `shader-f16`).
- Kernel results match M3 within the existing tolerances (`tests/compare.js`: 1e-5 + 1e-5·|ref|; runtime: 1e-4).
- GPU only; commits on branch `perf`; never push.

## Review Focus
1. A reused buffer read after it was overwritten (wrong values, no crash): planner must never give a node's output
   a buffer that a still-needed value holds, including the node's own inputs and multi-output siblings.
2. Fusing a value that something else still reads (a graph output, a value used twice, a multi-output value).
3. Tiled matmul edges: M, N, K not multiples of 64/16, 1×1, K = 1, transposed operands with non-square shapes.
4. 2-D dispatch: threads past `numel` in the last row must not write; kernels with their own dispatch (matmul).
5. First-round sizing with a missing, zero or absurd GPU time must fall back, not divide by zero or size to the cap.

---

### Task 1: Benchmark model, fixture and `npm run bench`

**Files:**
- Create: `host/models/bench.py`, `scripts/make_bench.py`, `device/bench.js`, `device/bench/page.js`,
  `tests/host/test_bench.py`, `docs/benchmarks.md`
- Modify: `scripts/make_fixtures.py`, `scripts/make_kernel_cases.py`, `device/tests/cases.js` (PROBE, SETS),
  `device/tests/runtime.test.js`, `device/tests/kernels.test.js`, `device/package.json`, `device/runtime.js`
  (step labels), `.gitignore` (`fixtures/bench/`)

**Interfaces:**
- Produces: `bench_mlp(seed=0, width=384, hidden=1536, classes=65, blocks=2) -> nn.Module`;
  `make_bench(model: str, batch: int, out_dir: Path) -> Path` writing `fixtures/bench/<model>_b<batch>.json` (graph
  only; `model` in `bench_mlp`, `lenet5`, `mnist-mlp`); fixtures `fixtures/ir/bench_mlp/` and
  `fixtures/kernels/bench_mlp_probe/` at width 24, hidden 96, batch 64; `rt.steps[k].label` (node name) and
  `rt.steps[k].op`; page function `bench({ graph, steps, perKernel }) -> { stepMs, gflops, flops, kernels,
  plannedBytes, top: [{ label, op, ms }] }`.
- CLI: `npm run bench -- [--graph <file under fixtures/bench>] [--steps 4] [--headed]`.

- [ ] **Step 1: failing host test** `tests/host/test_bench.py`:
  `test_bench_mlp_has_2_39m_weights` (sum of param numel == 2 * (384*1536 + 1536 + 1536*384 + 384) + 384*65 + 65);
  `test_bench_mlp_exports_and_matches_torch` (width 24, hidden 96, batch 64: `export`, `validate_ir`, one
  `run_step` loss equals `spiral_loss(model(x), y)` to 1e-6);
  `test_make_bench_writes_a_graph` (tmp_path, `make_bench("bench_mlp", 128, tmp_path)`: file exists,
  `batch_size == 128`).
- [ ] **Step 2:** run, expect ImportError.
- [ ] **Step 3:** implement `bench.py`, `make_bench.py`; generalize `make_mnist_fixtures` to take
  `in_features=784, classes=10, batch=8` and add the `bench_mlp` fixture (`batch=64`, 6 batches of rows); add it to
  `make_kernel_cases`. Regenerate only the new fixture dirs.
- [ ] **Step 4:** host tests pass.
- [ ] **Step 5: failing device tests:** `runtime.test.js` "bench_mlp: probe then chunk in parts match M3"
  (`runtimeScenario('probe+parts', 'bench_mlp')`, parts split at 2 batches; generalize `part()` to batch units);
  `kernels.test.js` "real nodes: bench_mlp, every node" (`runRealNodes(all ops, 'bench_mlp')`, count === node count).
- [ ] **Step 6:** add the fixture to `PROBE` / `SETS`; tests pass (ops already exist).
- [ ] **Step 7:** `bench/page.js` + `bench.js`: random weights (uniform ±0.02) and random batches generated in the
  page; `flops` = Σ 2·M·K·N over `aten.mm.default` / `aten.addmm.default`; timed = `runChunk` of `steps` steps after
  one warm-up chunk, `stepMs = gpuMs / steps`; per-kernel = each `rt.steps[k]` dispatched 20× in one submit, timed
  with `onSubmittedWorkDone`. Print a table and append nothing automatically.
- [ ] **Step 8:** `make_bench bench_mlp 2048` (fits today's 1-D dispatch), `npm run bench -- --graph bench_mlp_b2048.json`;
  record the baseline (RTX 5080) in `docs/benchmarks.md`.
- [ ] **Step 9:** commit.

### Task 2: 2-D dispatch and the adapter's real limits

**Files:** Modify `device/kernels/wgsl.js`, `device/gpu.js`, `device/runtime.js`, `device/tests/cases.js`,
`device/tests/kernels.test.js`.

**Interfaces:**
- Produces: `dispatch(numel) -> [x, y]` in `wgsl.js` (x ≤ 32768 workgroups; y = 1 when it fits); `kernel()` computes
  `i = gid.x + gid.y * <x * WORKGROUP>u`; a generator part may carry `workgroups: [x, y]` to override it (Task 4).
  `getDevice()` requests `maxStorageBufferBindingSize` and `maxBufferSize` from `adapter.limits`.

- [ ] **Step 1: failing test** `kernels.test.js` "a kernel with more than 4.19M elements": page case
  `bigKernel(n = 5_000_000)` runs `aten.mul.Tensor(x, 2.0)` on `x[i] = i % 1000` and returns the count of wrong
  elements plus the last element; expect 0 wrong. Also unit test `dispatch`: `dispatch(64) → [1, 1]`,
  `dispatch(65535 * 64) → [65535, 1]`, `dispatch(5e6)` has `y > 1` and `x * y * 64 ≥ 5e6`.
- [ ] **Step 2:** run, expect a validation error (dispatch too large) and a missing export.
- [ ] **Step 3:** implement; `runPart` and `Runtime.#build` use `part.workgroups ?? dispatch(numel)`.
- [ ] **Step 4:** `npm test` green.
- [ ] **Step 5:** commit.

### Task 3: Buffer reuse

**Files:** Create `device/plan.js`, `device/tests/plan.test.js`. Modify `device/runtime.js`, `device/bench/page.js`.

**Interfaces:**
- Produces: `planBuffers(parts, bytesOf, pinned) -> { slotOf: Map<name, number>, slotBytes: number[] }` where
  `parts = [{ refs: string[], out: string }]` in execution order, `bytesOf(name) -> number`, `pinned: Set<name>`
  (never shared: inputs, graph outputs, zero-size values); `checkSizes(metas, limits)` throwing
  `value <name> is <n> bytes, more than this GPU's limit (<limit>)`; `rt.plannedBytes`, `rt.valueBytes`.
- Rule: allocate a part's output first (a free slot of the same byte size, else a new one), then free the refs whose
  last use is this part. A value nothing reads is freed right after its own part.

- [ ] **Step 1: failing tests** `plan.test.js` (pure Node, no GPU):
  "a chain reuses buffers" (a→b→c→d, same size: 2 slots; `slotOf(b) !== slotOf(a)`);
  "an output never shares a buffer with a live value" (simulate: for every fixture graph in `fixtures/ir/*`, build
  parts with the real generators, walk the plan, assert no part writes a slot holding a value with a later use, and
  no part's out slot equals any of its refs' slots);
  "pinned values keep their own slot"; "different sizes do not share";
  "planned bytes are below the sum of all values" for `bench_mlp`;
  "checkSizes names the value and the limit".
- [ ] **Step 2:** run, expect module not found.
- [ ] **Step 3:** implement `plan.js`; `Runtime.#build` generates all parts first, plans, creates one buffer per
  slot / pinned value, keeps `this.buffers` as name → buffer (shared entries allowed); `checkSizes` runs before any
  buffer is created.
- [ ] **Step 4:** `npm test` green (all runtime scenarios match M3 with reuse on).
- [ ] **Step 5:** bench prints planned vs total bytes; record in `docs/benchmarks.md`; commit.

### Task 4: Tiled matmul, transposed reads, dead nodes

**Files:** Create `device/lower.js`, `device/tests/lower.test.js`. Modify `device/kernels/matrix.js`,
`device/runtime.js`, `device/tests/kernels.test.js`, `device/tests/cases.js`.

**Interfaces:**
- Produces: `lower(ir, { fuse = true } = {}) -> node[]`: same node objects where unchanged; a 2-D
  `permute([1, 0])` of a 2-D `permute([1, 0])` is replaced by its source everywhere; an `mm` / `addmm` matrix
  operand that is a `permute([1, 0])` becomes `{ ref: <source>, t: true }`; nodes whose values nothing reads (and
  that aren't graph outputs) are dropped. `Runtime` compiles `lower(ir)`; `runNode` (kernel tests) is unchanged and
  accepts `t` operands.
- Matmul kernel: `@workgroup_size(16, 16)`, 64×64 output tile per workgroup, 4×4 outputs per thread, K in blocks of
  16 through two `var<workgroup>` arrays of 1,024 f32; out-of-range loads are zero, out-of-range stores skipped;
  `workgroups: [ceil(N / 64), ceil(M / 64)]`. Constants `TILE = 64`, `KBLOCK = 16` at the top of `matrix.js`.

- [ ] **Step 1: failing kernel tests** (synthetic, checked against a JS reference computed in the page:
  `matmulCase({ M, K, N, ta, tb, bias })` returns max |got − want| / (1 + |want|)):
  sizes (1,1,1), (3,5,7), (64,16,64), (65,17,130), (8,1,10), (130,300,65); each with ta/tb in all four
  combinations; `addmm` with a row bias `[N]`; K = 16,384 with M = N = 4. Expect ≤ 1e-5.
  `lower.test.js` (pure Node): on `fixtures/ir/bench_mlp/graph.json`, no `mm`/`addmm` operand refers to a permute;
  no remaining node is a permute of a permute; every graph output is still produced; fewer nodes than the original;
  on `spiral_mlp` the outputs are unchanged names.
- [ ] **Step 2:** run, expect failures (`t` ignored → wrong values; `lower` missing).
- [ ] **Step 3:** implement kernel and `lower.js`; wire `Runtime` to compile the lowered list.
- [ ] **Step 4:** `npm test` green (real-node tests still pass through `runNode` with the tiled kernel).
- [ ] **Step 5:** `make_bench bench_mlp 16384`; run the bench at 2,048 and 16,384 rows; record; commit.

### Task 5: Fusing element-wise chains

**Files:** Modify `device/lower.js`, `device/kernels/elementwise.js`, `device/runtime.js`, `device/tests/lower.test.js`,
`device/tests/cases.js`, `device/tests/runtime.test.js`.

**Interfaces:**
- Produces: in `lower`, an element-wise node E is inlined into its reader R as an operand `{ fused: E }` when: E's
  op is in `ELEMENTWISE`; E's value is referenced exactly once in the whole lowered graph and isn't a graph output;
  R's op is in `ELEMENTWISE`; `E.out.shape` equals `R.out.shape`; and R's distinct leaf refs stay ≤ 7.
  `elementwise.js` `generate` emits one `let v<k> = <expr>;` per fused node (so a repeated operand isn't
  recomputed), dedupes leaf refs, and includes each helper once. `loadGraph(device, ir, { fuse: false })` and
  `new Runtime(device, ir, { fuse })` turn it off. `rt.steps.length` is the kernel count.

- [ ] **Step 1: failing tests:** `lower.test.js`: "fusion inlines single-reader element-wise chains" (bench_mlp:
  fewer nodes with `fuse: true` than `fuse: false`; no `fused` operand has a second reader; no fused node is a graph
  output; every remaining element-wise node has ≤ 7 distinct leaves); "a value read twice is not fused" (hand-built
  graph); "a chain stops at 7 leaves" (hand-built: add of 9 distinct inputs chained).
  `runtime.test.js`: "fused and unfused runtimes agree" (page case `fuseCompare(fixture)` for `bench_mlp` and
  `cnn_zoo`: same losses and weights within 1e-6·(1 + |w|), and `kernels.fused < kernels.unfused`).
- [ ] **Step 2:** run, expect failures.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** `npm test` green.
- [ ] **Step 5:** bench (kernels per step, score); record; commit.

### Task 6: First-round sizing from GPU time

**Files:** Modify `host/coordinator/sizing.py`, `host/coordinator/engine.py`, `tests/host/test_sizing.py`,
`docs/assumptions.md`, `docs/issues.md`.

**Interfaces:**
- Produces: `first_round(probe_n: int, gpu_ms: float | None, target_s: float) -> tuple[float, float, float] | None`
  returning `(fixed_s, per_sample_s, budget_s) = (0.0, gpu_ms / 1000 / probe_n, target_s / 2)`, or `None` when
  `gpu_ms` is `None`, not finite or ≤ 0. The engine uses it when a device has no previous chunk and
  `timing_override` is off; otherwise today's path.

- [ ] **Step 1: failing tests:** `test_first_round_sizes_from_gpu_time` (Mac: `first_round(8, 4.9, 2.0)` then
  `chunk_rows(fixed, per, budget, 8) == 1632`; iPhone 13.0 ms → 608);
  `test_first_round_falls_back_without_gpu_time` (`None`, `0`, `nan`, `-1` → `None`).
- [ ] **Step 2:** run, expect ImportError.
- [ ] **Step 3:** implement; engine wiring; fix any engine test that pinned the old first-round size.
- [ ] **Step 4:** full host suite green.
- [ ] **Step 5:** update `docs/assumptions.md` (first-round rule, user confirmed 2026-11-10) and trim the warm-up
  item in `docs/issues.md`; commit.

### Task 7: Batch-size measurements and docs

**Files:** Modify `docs/benchmarks.md`, `docs/plans.md`, `docs/assumptions.md`, `docs/future.md`, `docs/issues.md`,
`CLAUDE.md`; maybe `configs/lenet5-lan.toml`, `configs/mnist-lan.toml`.

- [ ] **Step 1:** bench `bench_mlp` at 4,096 / 8,192 / 16,384 rows and `lenet5` / `mnist-mlp` at batch 8 / 32 / 64;
  record images (or rows) per second.
- [ ] **Step 2:** simulate LeNet-5 at batch 8 / 32 / 64 with lr scaled (0.1 / 0.2 / 0.4) to the 98% target; record
  rounds and samples. Change a config only if a bigger batch reaches 98% in no more samples-time than batch 8.
- [ ] **Step 3:** docs: `plans.md` status line; `assumptions.md` Decided entry "Performance" (what was built, the
  measured numbers, what the M4 still has to confirm); `issues.md` (drop the direct-kernels item's matmul part;
  add "M4 benchmark not yet run" if so); `CLAUDE.md` phase line + `npm run bench`.
- [ ] **Step 4:** both suites green; commit.
