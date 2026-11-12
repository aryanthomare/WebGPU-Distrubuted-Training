# No-op Expands and Split Long Sums Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two lowering changes, measured together:
- an `expand` that doesn't change the shape stops copying;
- a `sum` with few outputs over a long reduction (bias gradients, the loss) runs as two short, well-parallelised
  sums.

**Architecture:** Both changes are in `device/lower.js`.
- A same-shape `expand` becomes an alias, like clones.
- A qualifying `sum` becomes three nodes:
  - a free view of its input as `[S, R/S, ...kept]`;
  - a `sum` over dim 1 into `[S, ...kept]` partials;
  - a `sum` over dim 0 that keeps the original name.

No kernel, IR, protocol or host change. `runtime.js` already registers values that `lower.js` creates.

**Tech Stack:** JavaScript (ES modules), WGSL, node:test, headless Chrome via playwright-core (`npm test` in `device/`).

**Spec:** the in-chat design approved 2026-11-11, recorded in `docs/improvement-ideas.md`, ideas 5 and 6 (no spec file:
bounded change).

## Global Constraints

- **Branch and commits:**
  - Branch `expand-sum` from `main`.
  - Commit after each task; every commit message ends with
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Don't push except `git push mac:WebGPU-Distrubuted-Inference expand-sum` for Task 3. Don't merge.
- **Expand rule:** an `aten.expand.default` whose output shape equals its input's shape is an alias of its input,
  unless it is a graph output (same rule as `COPIES`). An `expand` that changes the shape is untouched.
- **Split-sum rule.** Split an `aten.sum.dim_IntList` when **all** of the following hold:
  - its dtype is `float32`;
  - `keepdim` is false;
  - its reduced dims, normalized (an empty list means every dim), are exactly `0..k-1`, a leading prefix;
  - with R = the product of the reduced dims and N = the product of the kept dims (1 when none are kept):
    N ≤ 4096 and R ≥ 256;
  - S ≥ 2, where S is the largest divisor of R with S ≤ min(ceil(16384 / N), floor(R / 16)).
- **Nodes the split makes:**
  - `${name}_sumview`: `aten.view.default`, args `[{ ref: x }, [S, R / S, ...kept]]`, `view: true` when the
    `views` option is on (otherwise a copy kernel);
  - `${name}_sumparts`: sum over dim `[1]`, keepdim false, out `[S, ...kept]`;
  - `${name}`: sum of `{ ref: parts }` over `[0]`, keepdim false, out = the original `node.out`.
- **Option:** `splitSum: false` turns the split off. `splitSum: { maxOutputs, minReduce, targetThreads, minChunk }`
  overrides the defaults `{ 4096, 256, 16384, 16 }`. The pass runs after split-K and before fusion.
- **Name collisions:** check the new names against every value's metadata (inputs and all IR node outputs), not only
  the surviving nodes. This is the split-K review's lesson; split-K itself is not changed here.
- **Results:** may differ from today by rounding only; every M3 comparison keeps its tolerance.
- **Measuring:** device benchmarks run once, after both changes (Task 3), on the RTX, the Mac and the iPhone.

## Review Focus

1. **A split sum whose input is itself a free view** (a reshape of a graph value): the new view must chain to the
   real source buffer. Task 2 GPU test uses a view input.
2. **R with few divisors** (R prime, or 2 × prime) must either split with a valid S that divides R, or not split. It
   must never produce `R / S` that isn't an integer. Task 2 Node test: R = 1000 (S = 50) and R = 257 (no split).
3. **The loss sum `[N] -> []`** (kept dims empty, N = 1) must give a scalar equal to the unsplit one. Task 2 GPU test.
4. **A graph-output `expand`** keeps its copy and its own buffer. Task 1 Node test.
5. **`views: false` with split sums** (the view becomes a copy kernel) still gives the right sum. Task 2 Node test
   checks the node; the runtime fixtures run with default options.

---

### Task 1: Same-shape expands are aliases

**Files:**
- Modify: `device/lower.js` (the first pass in `lower()`, the comment at the top of the file)
- Test: `device/tests/lower.test.js`

**Interfaces:**
- Produces: no same-shape `aten.expand.default` survives lowering unless it is a graph output; its readers read its
  source.

- [ ] **Step 1: Write the failing Node test** in `device/tests/lower.test.js`, after the views tests. It uses the
  file's `ew`, `graph` and `f32` helpers.

```js
test('an expand that keeps the shape is an alias; a broadcast or a graph output keeps its node', () => {
  const ex = (name, src, shape) => ({ name, op: 'aten.expand.default', args: [{ ref: src }, shape], kwargs: {}, out: f32(shape) });
  const same = graph(['x'], [ex('e', 'x', [4]), ew('y', 'aten.neg.default', [{ ref: 'e' }])], 'y');
  const lowered = lower(same);
  assert.deepEqual(lowered.map((n) => n.name), ['y']);
  assert.deepEqual(lowered[0].args, [{ ref: 'x' }]);
  const broadcast = graph(['x'], [ex('e', 'x', [3, 4]), ew('y', 'aten.neg.default', [{ ref: 'e' }], [3, 4])], 'y');
  assert.deepEqual(lower(broadcast).map((n) => n.name), ['e', 'y']);
  const output = graph(['x'], [ex('e', 'x', [4]), ew('y', 'aten.neg.default', [{ ref: 'e' }])], 'y');
  output.outputs.push({ ref: 'e', role: 'state' });
  assert.ok(lower(output).some((n) => n.name === 'e'));
});
```

- [ ] **Step 2: Run** `node --test tests/lower.test.js` (in `device/`). Expected: the new test FAILS (`e` survives).

- [ ] **Step 3: Implement** in `lower()`'s first pass: next to the `COPIES` alias line, alias an
  `aten.expand.default` whose `node.out.shape` equals its source's shape (from `made` / the IR metas) when it is not
  a graph output. Add one line to the top comment: "an expand to the same shape is its source".

- [ ] **Step 4: Run** `node --test tests/lower.test.js`. Expected: PASS.

- [ ] **Step 5: Run** `npm test` in `device/`. Expected: all pass (221 + 1). The runtime tests against M3 on the GPT
  fixtures run graphs that have same-shape expands.

- [ ] **Step 6: Commit:** `perf(device): an expand to the same shape reads its source (no copy)`.

### Task 2: Split long sums

**Files:**
- Modify: `device/lower.js` (new `splitSums(nodes, metaOf, rule, views)`, called in `lower()`; option `splitSum`; the
  top comment), `device/runtime.js` (the `loadGraph` doc comment: mention `splitSum`)
- Test: `device/tests/lower.test.js`, `device/tests/cases.js` (new `splitSumCase`), `device/tests/kernels.test.js`

**Interfaces:**
- Consumes: Task 1's `lower()`, unchanged in signature.
- Produces: `lower(ir, { fuse, views, splitK, splitSum })`; split nodes named as in Global Constraints.

- [ ] **Step 1: Write the failing Node tests** in `device/tests/lower.test.js`.
  - Helper:
    `const sumGraph = (shape, dims, out, keepdim = false) => ({ inputs: [{ name: 'x', ...f32(shape) }], nodes: [{ name: 's', op: 'aten.sum.dim_IntList', args: [{ ref: 'x' }, dims, keepdim], kwargs: {}, out: f32(out) }], outputs: [{ ref: 's', role: 'loss' }] })`.
  - `test('splitSum: a bias-gradient sum runs as a view, partial sums and a sum keeping the name')`:
    - `lower(sumGraph([48, 64, 128], [0, 1], [128]))` gives names `['s_sumview', 's_sumparts', 's']`;
    - the view's args are `[{ ref: 'x' }, [128, 24, 128]]` with `view: true` (R = 3072, N = 128: S ≤ min(128, 192),
      largest divisor of 3072 ≤ 128 is 128);
    - the parts' out shape is `[128, 128]`;
    - `s` keeps the original `out` object.
  - `test('splitSum: the loss sum over every dim and an R with few divisors')`:
    - `sumGraph([3072], [], [])` splits with S = 192 (≤ min(16384, 192));
    - `sumGraph([1000, 7], [0], [7])` splits with S = 50 (≤ min(2341, 62));
    - `sumGraph([257, 7], [0], [7])` doesn't split (257 is prime).
  - `test('splitSum leaves alone: many outputs, short reductions, trailing dims, keepdim, splitSum: false')`. None of
    these split:
    - `[48, 64, 128] -> [64, 128]` over `[0]` (R = 48);
    - `[3072, 8192] -> [8192]` over `[0]` (N > 4096);
    - `[128, 3072] -> [128]` over `[1]` (trailing dims);
    - `[3072, 128]` over `[0]` with keepdim true (`[1, 128]`);
    - the first test's graph with `{ splitSum: false }`.
  - `test('splitSum with views: false copies the view')`: the view node has no `view` flag.

- [ ] **Step 2: Run** `node --test tests/lower.test.js`. Expected: the four new tests FAIL (no split nodes).

- [ ] **Step 3: Implement** `splitSums` in `device/lower.js` per Global Constraints.
  - Move the metas map (built today inside `if (splitK)`) before both passes, so `splitSums` and `splitMatmuls`
    share it.
  - Call `splitSums` after `splitMatmuls` when `splitSum` is not false.
  - Update the top comment and the `loadGraph` doc comment in `runtime.js`.

- [ ] **Step 4: Run** `node --test tests/lower.test.js`. Expected: PASS (all tests, including the split-K and fusion
  ones).

- [ ] **Step 5: GPU test.**
  - `cases.js`: add `splitSumCase({ shape, dims, viewInput })`:
    - Build a one-sum IR on input `x` (when `viewInput`, `x` is a view node of an input `x0` of the same element
      count; the split view then chains through it) and `lower()` it.
    - Run every lowered node in order with `runNode` (from `../gpu.js`), keeping each result in the env.
    - Return `{ nodes: lowered.length, err }`, where `err` is the largest error against a float64 sum, relative to
      `1 + |want|`.
    - Inputs: seeded random values in [-1, 1].
  - `kernels.test.js`: `test('a split sum equals the float64 sum')` over
    - `{ shape: [48, 64, 128], dims: [0, 1] }`
    - `{ shape: [3072], dims: [] }`
    - `{ shape: [1000, 7], dims: [0] }`
    - `{ shape: [96, 32, 64], dims: [0, 1], viewInput: true }`

    Assert `nodes >= 3` (it split; a `viewInput` case has one more) and `err <= 1e-5`.

- [ ] **Step 6: Run** `npm test` in `device/`. Expected: all pass. The runtime tests against M3 on the GPT fixtures
  now run split bias-gradient and loss sums.

- [ ] **Step 7: Count kernels** with the bench graphs (`fixtures/bench/`). Expected:
  - Baby GPT b12: 440 → 435 (−16 expands, +11 split sums: 9 bias gradients `[12,64,128] -> [128]` and 2 losses
    `[768] -> []`);
  - `nanogpt-char` b64: 612 → 603 (−24, +15).

  Explain any other count before committing.

- [ ] **Step 8: Commit:** `perf(device): sums with few outputs over a long reduction run as two short sums`.

### Task 3: Measure both changes together and record

**Files:**
- Modify:
  - `docs/benchmarks.md` (new section "No-op expands and split sums");
  - `docs/plans.md` (checklist);
  - `docs/improvement-ideas.md` (ideas 5 and 6 marked done with results);
  - `CLAUDE.md` (the `nanogpt-char` figure, only if it changes by more than run-to-run noise, ~2%).

**Interfaces:**
- Consumes: Tasks 1-2 (both changes are in `device/lower.js` only). "Before" is `main` at the branch point. Compare
  by swapping `device/lower.js` between `main` and `expand-sum`, alternating runs, then restore it from the branch
  and check `git status` is clean.

- [ ] **Step 1: RTX 5080.**
  - Graphs: Baby GPT b12 and b48 (200 steps), `nanogpt-char` b64 (20 steps).
  - Two alternating pairs each, `--matmul tiled`, plus one by-op run (`--no-kernels`) of each on the branch.

- [ ] **Step 2: Mac M4.**
  - Push the branch with `git push mac:WebGPU-Distrubuted-Inference expand-sum` and check it out over `ssh mac`. Use
    `bash -s` with `export PATH=/opt/homebrew/bin:$PATH`.
  - Same runs, with `nanogpt-char` at 5 steps.

- [ ] **Step 3: iPhone.**
  - Queue Baby GPT b12 and b48 jobs (200 steps, `"matmul": "reg8"`, `"device": "iphone"`) through
    `/bench/queue`. Alternate `lower.js` versions between jobs, waiting for each result line in
    `runs/bench/<date>.jsonl` before swapping.
  - Check each result's `kernels` count matches the version served (b12: 440 before, 435 after). If not, the phone
    ran stale code; redo it.
  - If the phone goes offline, rule on it in the ledger and report without it.

- [ ] **Step 4: Write it up.**
  - `docs/benchmarks.md`: a "No-op expands and split sums (2026-11-11)" section with:
    - kernels per step before and after;
    - a table of device, model, before (ms) and after (ms);
    - the `sum` and `expand` by-op shares before and after.
  - Tick `docs/plans.md`.
  - Mark ideas 5 and 6 done in `docs/improvement-ideas.md` with the measured result.

- [ ] **Step 5: Commit:** `docs: no-op expand and split-sum results on the RTX, Mac and iPhone`.
