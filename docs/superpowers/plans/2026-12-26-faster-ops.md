# Faster Index Writes, Running Sums and Reductions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Remove the three slowest patterns among the new kernels, on the RTX 5080 and the Mac M4.

**Architecture:** Kernel generators may return parts that write scratch values. Index writes use a linked list per target; long
running sums and reductions run in blocks.

**Tech Stack:** WGSL, Node 20, headless Chrome.

**Spec:** docs/superpowers/specs/2026-12-26-faster-ops-design.md

## Global Constraints
- Graph format, protocol, exporter and M3 don't change; no fixture changes.
- A kernel has at most 8 storage buffers; no new dependency.
- Both devices are benchmarked once, after all three changes.

## Review Focus
1. An index out of range writes nothing; a negative `index_put` index counts from the end.
2. Repeated entries: plain writes keep the last; `include_self=false` leaves the old value out.
3. Row lengths and reduced sizes that don't divide into blocks, and dims that aren't the last or the first.
4. NaN and infinities pass through blocks as they do in one pass.
5. A scratch buffer reused by a later node or the next step starts clean.

### Task 1: scratch values
**Files:** `device/gpu.js`, `device/plan.js`, `device/runtime.js`, `device/kernels/wgsl.js`; tests `device/tests/plan.test.js`
**Produces:** a part may have `scratch: { name, dtype, shape }` (it then writes that value; no `out`). `generateNode` sets
`out = scratch.name`. `bindings` / `kernel`: an `out` meta with `atomic: true` is `array<atomic<T>>`.
- [ ] Test: `planBuffers` keeps one slot for a value two parts write, and frees it after its last reader. See it fail.
- [ ] Guard `slotOf.has(p.out)` in `planBuffers`; the runtime adds scratch metas before `checkSizes`; `runNode` keeps one buffer per
  value between the parts of a node. See it pass. Commit.

### Task 2: index writes
**Files:** `device/kernels/indexing.js`; tests `device/tests/ops.test.js`
**Produces:** `linkParts(name, targets, entries, refs, metas, targetOf)` -> the two scratch parts, and WGSL to walk a list.
- [ ] Tests: `index_put` and each `scatter` form on 200 rows with 3,000 random entries (repeats, some negative or out of range)
  against float64 sums; the generator returns 3 parts. See the part count fail.
- [ ] Implement; the whole of `ops.test.js` and `transformer.test.js` pass. Commit.

### Task 3: running sums
**Files:** `device/kernels/scan.js`; tests `device/tests/ops.test.js`
- [ ] Tests: rows of 256 (one part) and 1,000 / 1,031 / 5,000 (two parts), along the last and the first dim, with a NaN and an infinity in one
  row, int64 and float32; `logcumsumexp` of 1,031. See the part count fail.
- [ ] Implement: blocks of `ceil(sqrt(len))` for `len > 256`. Pass. Commit.

### Task 4: reductions
**Files:** `device/kernels/reduce.js`, `device/lower.js` (remove `splitSums`), `device/runtime.js` (doc comment); tests `ops.test.js`,
`lower.test.js`, `kernels.test.js`, `cases.js`
- [ ] Tests: `sum`, `mean`, `amax`, `amin` over dims `[]`, `[0]`, `[1]`, `[0, 2, 3]`, `[1, 3]` of shapes with 257 to 100,000 reduced values,
  keepdim both ways, a NaN in one; two parts when reduced >= 256 and outputs <= 4,096. See the part count fail.
- [ ] Implement: blocks = `min(ceil(sqrt(R)), ceil(65536 / outputs))`, spread over the merged reduced dims, longest first. Remove the old split and
  its tests. Pass. Commit.

### Task 5: devices and docs
- [ ] Both full suites on the PC; kernel tests on the Mac.
- [ ] Profile the 17 steps and `bench_mlp`, `nanogpt-baby`, `mnist-resnet` before and after on both. Tune only the thresholds above.
- [ ] `docs/benchmarks.md`, `plans.md`, `issues.md` (`index_put`, BatchNorm's sums), `future.md`, `assumptions.md`, `CLAUDE.md`. Review the branch.
