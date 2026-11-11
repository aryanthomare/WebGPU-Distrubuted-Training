# Scalar Fusion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One-element element-wise nodes (AdamW's bias corrections, the loss-gradient scalars) are computed inside
their reader's kernel instead of a kernel of their own: 87 fewer kernels per Baby GPT b12 step, 123 for `nanogpt-char`.

**Architecture:** One rule in `fuseElementwise` (`device/lower.js`): an operand may also fuse when it has exactly one
element, not only when its shape equals the reader's. `device/kernels/elementwise.js` already indexes a fused node's
operands against that node's own shape, so every index of a one-element node is `0u` and no kernel change is
expected. No IR, protocol or host change.

**Tech Stack:** JavaScript (ES modules), WGSL, node:test, headless Chrome via playwright-core (`npm test` in `device/`).

**Spec:** the in-chat design approved 2026-11-11, recorded in `docs/improvement-ideas.md`, idea 1 (no spec file:
bounded change).

## Global Constraints

- Branch `scalar-fusion` from `main`; commit after each task; every commit message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't push or merge.
- Fuse an operand when **all** of the following hold:
  - it is element-wise;
  - it has one reader, and that reader is element-wise;
  - it is not a graph output;
  - the reader stays within 7 leaf buffers (`MAX_LEAVES`);
  - **and** either its shape equals the reader's (as today) or the product of its shape is 1 (`[]`, `[1]`,
    `[1, 1]`, ...).
- Out of scope: a scalar with two or more readers (copying the expression into each), any other broadcast shape (for
  example a `[N]` bias fusing into `[M, N]`).
- Results equal to unfused within `fuseCompare`'s tolerance (1e-6 relative); M3 comparisons keep their tolerances.

## Review Focus

1. A one-element operand that is not rank 0 (`[1, 1]`) fusing into a `[3, 4]` reader must give the same value at
   every element: Task 1 tests this on the GPU (`fusedScalarCase`).
2. A scalar whose own operands have another dtype (the int step count in `pow(0.9, step)`) must match unfused: Task 1
   `fuseCompare` on `gpt_tiny_adamw`.
3. Scalars that each add leaves (lr, the step count) must not push a reader past 7 buffers: Task 1 Node test.
4. A scalar read twice or a scalar graph output stays a kernel of its own: Task 1 Node test.
5. Muon's graph (Newton-Schulz coefficients, scalar lr terms) runs the same fused and unfused: Task 1 `fuseCompare`
   on `gpt_tiny_muon`.

---

### Task 1: Fuse one-element operands

**Files:**
- Modify: `device/lower.js` (`fuseElementwise`, the comment at the top of the file)
- Test: `device/tests/lower.test.js`, `device/tests/cases.js` (new `fusedScalarCase`), `device/tests/kernels.test.js`,
  `device/tests/runtime.test.js`

**Interfaces:**
- Produces: a lowered element-wise node may carry `{ fused: e }` operands whose `e.out.shape` has product 1 while the
  reader's shape differs. `refsOf`, node names and the `{ fused }` format are unchanged.

- [ ] **Step 1: Write the failing Node tests** in `device/tests/lower.test.js`, after "a fused kernel stops growing at
  7 input buffers". They use the file's `ew`, `graph`, `f32`, `fusedOf` and `leaves` helpers.

```js
test('a one-element operand fuses into a reader of any shape', () => {
  for (const shape of [[], [1], [1, 1]]) {
    const g = graph(['x'], [ew('s', 'aten.mul.Scalar', [{ ref: 'lr' }, 0.1], shape),
      ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }], [4])], 'y');
    g.inputs.push({ name: 'lr', ...f32(shape) });
    const lowered = lower(g);
    assert.deepEqual(lowered.map((n) => n.name), ['y'], JSON.stringify(shape));
    assert.deepEqual(fusedOf(lowered[0].args).map((e) => e.name), ['s']);
  }
});

test('a one-element operand read twice or a graph output is not fused', () => {
  const twice = graph(['x'], [ew('s', 'aten.neg.default', [{ ref: 'lr' }], []),
    ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }]), ew('z', 'aten.add.Tensor', [{ ref: 'y' }, { ref: 's' }])], 'z');
  twice.inputs.push({ name: 'lr', ...f32([]) });
  assert.ok(lower(twice).some((n) => n.name === 's'));
  const output = graph(['x'], [ew('s', 'aten.neg.default', [{ ref: 'lr' }], []),
    ew('y', 'aten.mul.Tensor', [{ ref: 'x' }, { ref: 's' }])], 'y');
  output.inputs.push({ name: 'lr', ...f32([]) });
  output.outputs.push({ ref: 's', role: 'state' });
  assert.ok(lower(output).some((n) => n.name === 's'));
});

test('one-element operands still respect the 7-buffer limit', () => {
  // y = x0 * s1 * ... * s8, each s_k = neg(l_k): every fused scalar adds a leaf
  const nodes = [];
  for (let k = 1; k <= 8; k++) nodes.push(ew(`s${k}`, 'aten.neg.default', [{ ref: `l${k}` }], []));
  for (let k = 1; k <= 8; k++) nodes.push(ew(`y${k}`, 'aten.mul.Tensor', [{ ref: k === 1 ? 'x0' : `y${k - 1}` }, { ref: `s${k}` }]));
  const g = graph(['x0'], nodes, 'y8');
  for (let k = 1; k <= 8; k++) g.inputs.push({ name: `l${k}`, ...f32([]) });
  for (const n of lower(g)) assert.ok(leaves(n).size <= 7, `${n.name} reads ${leaves(n).size} buffers`);
});
```

  Also change the shape check in "fusion inlines single-reader element-wise chains": a fused node's shape equals its
  reader's **or** has product 1.

- [ ] **Step 2: Run** `node --test tests/lower.test.js` (in `device/`). Expected: the first new test FAILS (`s` stays a
  node of its own); the other two pass already (they pin today's limits).

- [ ] **Step 3: Implement** in `fuseElementwise` (`device/lower.js`): the shape check that returns `a` unchanged when
  `e.out.shape` differs from `n.out.shape` lets a one-element `e` through. Update the file's top comment: "of the same
  shape, or with one element".

- [ ] **Step 4: Run** `node --test tests/lower.test.js`. Expected: PASS.

- [ ] **Step 5: GPU tests.**
  - `cases.js`: add `fusedScalarCase()`. It runs `runNode` (from `../gpu.js`) on the node
    `y = mul(x, { fused: add(neg(lr), 3) })`, with `x` `[3, 4]` holding 1..12, `lr` `[1, 1]` = 0.5 and the fused node
    shape `[1, 1]`. It returns the largest `|y[i] - x[i] * 2.5|`.
  - `kernels.test.js`: `test('a fused one-element operand gives the same value at every element')`, asserting
    `err <= 1e-6`.
  - `runtime.test.js`: add `'gpt_tiny_adamw'` and `'gpt_tiny_muon'` to the `fuseCompare` loop (today
    `['bench_mlp', 'cnn_zoo']`).

- [ ] **Step 6: Run** `npm test` in `device/`. Expected: all pass (215 + 6 new tests). If `fuseCompare` reports a
  mismatch on an optimizer fixture, debug it (superpowers:systematic-debugging) before loosening anything.

- [ ] **Step 7: Count kernels** with the bench graphs (`fixtures/bench/`, not in git): lower them and count kernels
  per step. Expected:
  - Baby GPT b12: 527 → about 440;
  - `nanogpt-char` b64: 735 → about 612.

  A count well short of that means some scalars still didn't fuse; find out why before committing.

- [ ] **Step 8: Commit:** `perf(device): fuse one-element element-wise nodes into their readers`.

### Task 2: Measure and record

**Files:**
- Modify: `docs/benchmarks.md` (new section "Scalar fusion"), `docs/plans.md` (checklist), `docs/improvement-ideas.md`
  (idea 1 marked done with the result), `CLAUDE.md` (the `nanogpt-char` ms/step figure, only if it changes)

**Interfaces:**
- Consumes: Task 1's lowering. The bench's `?nofuse` / `--no-fuse` turns off all fusion, so it is not a before/after
  comparison for this change alone. "Before" is `main` at the branch point.

- [ ] **Step 1: RTX 5080.**
  - Run `npm run bench -- nanogpt-baby_b12.json` and `nanogpt-char_b64.json` (200 steps, `matmul` auto) on the
    branch and at `main`.
  - Expected: Baby GPT b12 a few percent faster; the by-op table shows fewer "optimizer" kernels.

- [ ] **Step 2: Mac M4.**
  - Push the branch with `git push mac:WebGPU-Distrubuted-Inference scalar-fusion`.
  - Run the same two benches over `ssh mac` (bash -s), on the branch and at `main`.

- [ ] **Step 3: iPhone.**
  - Queue Baby GPT b12 jobs, 200 steps, on the bench agent page. Use `matmul` `reg8` for both runs: a fixed kernel
    keeps the phone's unstable `auto` choice out of the comparison.
  - Compare against a `main` run with the same settings. The host must serve each code version in turn.

- [ ] **Step 4: Write it up.**
  - `docs/benchmarks.md`: a "Scalar fusion (2026-11-11)" section with a table of device, model, before (ms) and
    after (ms), plus kernels per step before and after.
  - Tick `docs/plans.md`.
  - Mark idea 1 done in `docs/improvement-ideas.md` with the measured result.

- [ ] **Step 5: Commit:** `docs: scalar fusion results on the RTX, Mac and iPhone`.
