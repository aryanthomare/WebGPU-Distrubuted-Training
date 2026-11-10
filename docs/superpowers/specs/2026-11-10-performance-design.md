# Performance (sub-project 4): design

Date: 2026-11-10. Status: written, awaiting review.

## Goal
Make the training path fast enough for a transformer of nanoGPT `shakespeare_char`'s size (10.7M weights,
6 layers, 384 wide, 256-character context), which comes next. The design stays the same: one kernel per graph node,
checked against M3. What changes is how the device's GPU time is spent, plus how quickly sizing reaches full chunks.

**Done when:** the benchmark step (below) trains on the Apple M4 at **≥ 400 GFLOP/s**, about 10% of its fp32 peak and
roughly 20x today's ~19 GFLOP/s on LeNet-5. Other devices are measured and recorded but have no target.

Why 400: one `shakespeare_char` step (64 sequences × 256 characters) is ~1.2 TFLOP including attention, and nanoGPT
trains 5,000 steps. Four devices at ~10% of peak finish that in about 2-3 hours; at today's <1% it takes days.

## What the LAN runs showed (2026-11-09)
- GPU work runs for 75-90% of each round but uses <1% of peak. A LeNet-5 step is ~90 dependent dispatches, most with a
  few hundred to a few thousand threads (batch 8), at ~10 µs each on the M4: step time is set by the dispatch count, not
  by arithmetic. Steps are already grouped 64 per submit with one readback per chunk, so the CPU side isn't the cost.
- The kernels are direct: one thread per output, every input read from GPU memory (`device/kernels/matrix.js`).
- Sizing takes 2-4 rounds to reach full chunks after a device joins.

## 1. Benchmark and measurement
- **Model `bench_mlp`** (`host/models/`), shaped like one `shakespeare_char` layer's MLP:
  rows (16,384, 384) → 2 × [Linear(384→1536) → GELU → Linear(1536→384), plus a residual add] → Linear(384→65) →
  cross-entropy over 65 classes. 2.39M weights. Random inputs and labels: it measures speed, not learning.
  Exported and checked against M3 like every other model.
- **Score:** 2·M·K·N for every `mm` / `addmm` node in the exported graph, divided by the time for one training step.
  Other nodes count no operations but their time counts, so overheads lower the score. One step ≈ 0.234 TFLOP, so
  400 GFLOP/s means ≈ 0.59 s per step.
- **Tool: `npm run bench`** in `device/`. Loads the benchmark graph in Chrome (via the test browser helper), runs warm-up
  steps, then timed steps, and prints step time, score, kernels per step, peak planned GPU memory, and a table of
  the kernels taking the most time. Per-kernel time comes from running that kernel alone many times in one submit and
  timing the batch. That avoids `timestamp-query`, which Chrome quantizes and some devices lack.
  Options: `--batch <sequences>` and `--graph <fixture>` (LeNet-5 and the MNIST MLP too).
  Runs on this PC (RTX 5080) and the Mac (M4).
- **Record:** each result goes in `docs/benchmarks.md` (date, device, commit, change, score), so every change shows
  its speedup.

## 2. Making it fit
- **2-D dispatch.** The shared template in `kernels/wgsl.js` launches a 2-D grid of workgroups (x ≤ 65,535) and turns
  each thread's position into one flat index, skipping any index ≥ numel. Every kernel uses the template, so all of
  them get it. This lifts today's 1-D cap of ~4.19M elements; the benchmark's hidden values have 25.2M.
- **Buffer reuse.** At graph load, the runtime computes each value's last use in node order and assigns buffers from
  pools keyed by byte size. When a value's last reader has run, its buffer is free for later values. Weights, batch
  inputs, hyper inputs and graph outputs keep their own buffers. A node's output never shares a buffer with that
  node's inputs. The step replays the same plan, so the plan is fixed at load and costs nothing per step. WebGPU
  orders a dispatch's storage writes before later dispatches' reads, so a reused buffer can't be read early.
- **Real limits.** `requestDevice` asks for the adapter's `maxStorageBufferBindingSize` and `maxBufferSize` instead
  of the defaults (128 MiB / 256 MiB). If a value still doesn't fit, loading fails with a clear error naming the
  value, its size and the device's limit. The host then sees a normal load error, not a failure partway through a step.
- Expected peak for the benchmark: ~0.5 GB. Backward keeps each block's 100 MB hidden values.

## 3. Tiled matrix multiply
- **Kernel** for `mm` and `addmm`. A workgroup of 16×16 = 256 threads computes a 64×64 output tile, each thread 4×4.
  K is processed 16 at a time through workgroup memory (2 × 64×16 floats = 8 KB). That fits WebGPU's default limits
  (256 invocations, 16 KB of workgroup storage), so no optional features are needed. Out-of-range loads read as zero
  and out-of-range stores are skipped, so any M, K, N works (65 classes, a 1×1 output). Tile sizes are constants in
  one place.
- **Transposes without copies.** At load, if an `mm` / `addmm` operand is produced by a 2-D `permute([1, 0])`, the
  matmul reads that permute's input with swapped indexes. A node whose output then has no readers, and isn't a graph
  output, is skipped (it uses the liveness from section 2).
- `bmm` (attention) uses the same kernel with a batch dimension. It's added with nanoGPT, not here.
- **Numerics:** the summation order changes, so results differ from M3 by rounding only. The device tests' tolerance
  and live verification (1e-4) still apply.

## 4. Fusing element-wise chains
- At load, an element-wise node is inlined into the node that reads it when it has exactly one reader, that reader
  is element-wise too, both have the same output shape, and the node isn't a graph output. The fused kernel computes
  the whole expression per element. It builds on `kernels/elementwise.js`, which already composes WGSL expressions
  from operand expressions: a fused operand passes its expression where a buffer read would have been. Leaf inputs
  keep their broadcasting and casting. A fused kernel stops growing at 7 leaf buffers (8 storage buffers minus the
  output). Helpers such as `erf_` are included once.
- **Not fused:** values with more than one reader (forward values kept for backward); reductions; layout ops; and a
  matmul followed by GELU (the matmul's output is kept for GELU's backward). The last one is possible later if the
  benchmark shows it's worth it.
- A runtime option turns fusion off (`new Runtime(..., { fuse: false })`), so a wrong result can be bisected quickly.
- Measured by kernels per step and time, before and after.

## 5. Batch size and the sizing warm-up
- **Batch size is measured, not built.** Run `npm run bench --batch` for 16, 32 and 64 sequences, and LeNet-5 and the
  MNIST MLP at 8, 32 and 64 images. Then the simulator checks rounds-to-98% for LeNet-5 and the MNIST MLP at each size,
  with the learning rate scaled. If a bigger batch wins, update `configs/lenet5-lan.toml` and `configs/mnist-lan.toml`.
  The results go in `docs/benchmarks.md`.
- **First-round sizing from GPU time** (changes the decided rule "the first chunk is sized from the probe alone").
  For a device's first round, when it has no previous chunk:
  per-sample cost = probe GPU ms / probe samples, fixed cost = 0, chunk budget = target_seconds / 2.
  - The probe's wall time includes downloading and compiling the graph (0.2-3 s), which a chunk doesn't pay again,
    so it's left out.
  - One-batch GPU time per sample overstates a long chunk's cost (per-dispatch overhead dominates a single batch),
    which errs toward too few rows.
  - The half budget covers what GPU time leaves out, such as downloading samples.
  - From round 2, the existing fit plus the growth cap takes over.
  - A probe reporting no GPU time (0 or missing) falls back to today's rule.
  - From the LeNet-5 LAN run's round-1 probes: Mac 8 rows in 4.9 GPU ms → 1,632 rows; iPhone 13 ms → 615 rows,
    against 16 rows each today.
  - Expected: full chunks by round 3 instead of rounds 4-5.

## Contracts
No change to `spec/ir.md`, `spec/protocol.md` or `spec/encoding.md`. Buffer planning, transposed reads and fusion all
happen inside the device runtime at load. The sizing change is host-only.

## Testing
Every change keeps the existing suites green: host pytest, device kernel and runtime tests, the per-node checks of
real traced graphs (spiral, MNIST MLP, MNIST CNN, CNN zoo) against M3, and the end-to-end run. New tests:
- **Dispatch:** a kernel with > 4.19M elements matches M3.
- **Buffer reuse:** a graph where a freed buffer is reused gives M3's values; planned peak memory is below the sum of all
  values; a value larger than the device limit fails at load with the clear error.
- **Tiled matmul:** M, K, N not multiples of 64; every transposed-operand combination; K = 16,384; a 1×1 output; `addmm`
  with a row bias. Each against M3.
- **Transposes:** a skipped permute isn't dispatched (kernels per step drops) and results don't change.
- **Fusion:** fused vs unfused agree on GELU's backward chain, a chain cut at the 7-leaf limit, and a broadcasting
  chain. `fuse: false` reproduces today's kernel count.
- **Benchmark graph:** `bench_mlp` at a small size (64 rows) matches M3 node by node and step by step.
- **Sizing:** the first-round rule on the LAN run's real probe numbers; the fallback when a probe reports no GPU time.

## Out of scope
- **float16** (compute or transfer). It changes the encoding spec and verification tolerances, and `shader-f16` is
  optional. Parked in `docs/future.md`.
- **Variable batch size per device** (for example, so the iPhone fits). Parked in `docs/future.md`. If the iPhone can't
  fit the benchmark, it's left out; the target is the M4.
- **Compressed weight transfer.** At 10.7M weights each device moves ~43 MB down and ~43 MB up per round. Quantized
  upload deltas and float16 downloads are noted in `docs/future.md` as a sub-project to do before nanoGPT.
- **nanoGPT ops** (embedding, layernorm, softmax, causal mask, `bmm`, AdamW). They come with the nanoGPT sub-project.

## Risks
- Headless Chrome on the Mac must use the real GPU. If it reports a fallback adapter, run the benchmark in a visible
  window (same page).
- Tile sizes tuned on one GPU may be poor on another. The constants are in one place and the benchmark runs on each
  device.
- Buffer reuse bugs show up as wrong values, not crashes. The per-node checks against M3 on every real graph are
  the guard.

## Later, for nanoGPT (noted, not built here)
One `shakespeare_char` step is ~3 s at 400 GFLOP/s, so its runs need `target_seconds` of roughly 30-60 s
(a config value, no code).
