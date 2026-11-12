# Robust Matmul Choice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `matmul: 'auto'` picks the same kernel run after run on a phone (reg8 on the iPhone, where it is 12-25%
faster) and still picks tiled on the RTX and the Mac.

**Architecture:** `device/autotune.js` gets two pieces:
- `timePairs`: warm the GPU up, then time tiled and reg8 back to back in alternating order, with n steps per submit;
- `pickMatmul`: decide from those pairs by a median speedup plus a majority of wins.

`device/runtime.js` `#chooseSteps` uses them. `timeCandidates` stays as it is (the bench's time by op uses it). No
IR, protocol or host change.

**Tech Stack:** JavaScript (ES modules), node:test, headless Chrome via playwright-core (`npm test` in `device/`).

**Spec:** the in-chat design approved 2026-11-12 (no spec file: bounded change). Evidence: the iPhone's `auto`
results in `runs/bench/` jobs 7-10. Timed values were whole milliseconds, 5-10 ms off the real step times, and
picked tiled twice when reg8 was faster.

## Global Constraints

- **Branch and commits:**
  - Branch `matmul-choice` from `main`.
  - Commit after each task; every commit message ends with
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Don't push except `git push mac:WebGPU-Distrubuted-Inference matmul-choice` for Task 3. Don't merge.
- **Constants in `autotune.js`:** `WARM_MS = 300`, `SAMPLE_MS = 50`, `PAIRS = 10`, `MIN_PAIRS = 6`,
  `BUDGET_MS = 8000`, `MARGIN = 0.05`, `MAJORITY = 0.7`.
- **Steps per sample (n):** n starts at 1 and doubles while 2n ≤ maxReps and a submit of n tiled steps takes less
  than `SAMPLE_MS`. This is settled during the warm-up, which keeps submitting tiled steps until `WARM_MS` of them
  have run.
- **Pairs:**
  - Pair i times both candidates with the same n: tiled first when i is even, reg8 first when i is odd.
  - Each time is one submit (`submit` + `onSubmittedWorkDone`) divided by n.
  - Take `PAIRS` pairs, but stop after `MIN_PAIRS` once the timing (warm-up included) has passed `BUDGET_MS`. That
    keeps `nanogpt-char` on the Mac, at 1 s a step, from adding 20 s to its load.
- **Decision:** `reg8` only if the median of (tiled − reg8) / tiled over the pairs is ≥ `MARGIN` **and** reg8 is
  faster in ≥ ceil(`MAJORITY` × pairs) pairs. Otherwise `tiled`, and also `tiled` when there are no pairs or any
  reg8 time is null.
- **Reporting:** `matmulChoice` keeps the shape `{ kernel, ms: { tiled, reg8 } }`, each ms the median per-step time
  over the pairs. When reg8 doesn't compile it is `{ kernel: 'tiled', ms: null }`, as today.
- **Measuring:** device runs happen once, in Task 3, on all three devices.

## Review Focus

1. **Clock drift** (the GPU speeding up while it is timed) must not make reg8 win when the kernels are equal: Task 1's
   fake-device test drifts strongly.
2. **A device whose step is longer than `SAMPLE_MS`** (n = 1) must still time correctly and respect `BUDGET_MS`:
   Task 1's fake device runs with 1 s steps.
3. **maxReps of 1** (a huge graph) means n = 1 and no doubling: Task 1 test.
4. **A validation error while timing** must still surface, as `#chooseSteps` reports it today: unchanged error-scope
   code. The existing runtime tests cover a clean run only (reviewer: read it).
5. **The bench's time by op** keeps using `timeCandidates` unchanged: Task 2 Step 5 runs the bench.

---

### Task 1: Paired timing and the decision rule

**Files:**
- Modify: `device/autotune.js` (new `timePairs`, `pickMatmul` takes pairs, the header comment)
- Test: `device/tests/matmul.test.js` (Node)

**Interfaces:**
- Produces:
  - `pickMatmul(pairs: Array<{ tiled: number, reg8: number | null }>, margin = MARGIN): 'tiled' | 'reg8'`;
  - `timePairs(device, { tiled, reg8 }: { [name]: (pass) => void }, maxReps: number, clock = () => performance.now()): Promise<Array<{ tiled: number, reg8: number }>>`,
    with ms per step;
  - `median(xs: number[]): number`, exported for runtime.js.

- [ ] **Step 1: Write the failing Node tests** in `device/tests/matmul.test.js`. Replace the old `pickMatmul` test.

```js
const pairs = (ratios) => ratios.map((r) => ({ tiled: 10, reg8: 10 * r }));
test('pickMatmul: reg8 needs a 5% median speedup and wins in 7 of 10 pairs', () => {
  assert.equal(pickMatmul(pairs(Array(10).fill(0.75))), 'reg8');
  assert.equal(pickMatmul(pairs(Array(10).fill(0.97))), 'tiled'); // within noise
  assert.equal(pickMatmul(pairs([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.1, 1.1, 1.1, 1.1])), 'tiled'); // 6 of 10 wins
  assert.equal(pickMatmul(pairs([0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.1, 1.1, 1.1])), 'reg8'); // 7 of 10
  assert.equal(pickMatmul(pairs(Array(10).fill(1.3))), 'tiled');
  assert.equal(pickMatmul([{ tiled: 10, reg8: null }]), 'tiled'); // reg8 did not compile
  assert.equal(pickMatmul([]), 'tiled');
});
```

  Then a fake device for `timePairs`.
  - `fakeDevice({ cost: { tiled, reg8 }, drift })`:
    - each encode function called with a pass adds its candidate's per-step `cost` (ms) to the pending submit;
    - `queue.onSubmittedWorkDone()` advances a fake clock by pending × `drift(t)`;
    - `drift(t)` is the speed factor at fake time t;
    - it records which candidate each submit ran.
  - Tests:
    - `test('timePairs: warm-up, then pairs in alternating order with n steps per submit')`:
      - costs 35 / 26, no drift, maxReps 18;
      - expect n = 2 (35 ms < 50 → 70 ms);
      - 10 pairs, submits alternating `tiled,reg8` then `reg8,tiled`;
      - every pair `{ tiled: 35, reg8: 26 }`;
      - `pickMatmul` gives `'reg8'`.
    - `test('timePairs: a GPU speeding up while timed does not make equal kernels differ')`:
      - costs 35 / 35, with `drift = (t) => (t < 600 ? 2 - t / 600 : 1)`;
      - `pickMatmul` gives `'tiled'`.
    - `test('timePairs: 1 s steps stop at 6 pairs past the budget; maxReps 1 means one step per submit')`:
      - costs 1000 / 900 with maxReps 1;
      - 6 pairs, each submit one step.

- [ ] **Step 2: Run** `node --test tests/matmul.test.js` (in `device/`). Expected: FAIL (`timePairs` is not
  exported; `pickMatmul` takes the old shape).

- [ ] **Step 3: Implement** `median`, `pickMatmul` and `timePairs` in `device/autotune.js` per Global Constraints.
  - `timePairs` takes `clock` so the fake device's time is used.
  - Rewrite the header comment: why pairs and warm-up (the phone's ~1 ms timer and clock ramp-up; jobs 7-10).

- [ ] **Step 4: Run** `node --test tests/matmul.test.js`. Expected: PASS.

- [ ] **Step 5: Commit:** `perf(device): matmul choice from warmed-up, paired timing with a majority rule`.

### Task 2: The runtime uses it

**Files:**
- Modify: `device/runtime.js` (`#chooseSteps`, the import line)
- Test: `device/tests/runtime.test.js` (existing `auto` test), run the bench

**Interfaces:**
- Consumes: Task 1's `timePairs`, `pickMatmul`, `median`.
- Produces: `rt.matmulChoice = { kernel, ms: { tiled: median, reg8: median } }` (shape unchanged).

- [ ] **Step 1: Strengthen the runtime test** at `device/tests/runtime.test.js:148-151` so it fails today.
  - `cases.js` `runtimeScenario` also returns `choice.pairs`: the number of timed pairs, a new field
    `matmulChoice.pairs`.
  - Assert `choice.pairs >= 6`.

- [ ] **Step 2: Run** `npm test` in `device/`. Expected: the `auto` test FAILS (`pairs` is undefined).

- [ ] **Step 3: Implement** in `#chooseSteps`:
  - `const pairs = await timePairs(this.device, { tiled: encode(this.steps), reg8: encode(alt) }, stepsPerSubmit(this.steps.length))`
    inside the same validation error scope;
  - `kernel = pickMatmul(pairs)`;
  - return `{ kernel, ms: { tiled: median(...), reg8: median(...) }, pairs: pairs.length }`.
  - Update the `matmulChoice` comment in `#build`.

- [ ] **Step 4: Run** `npm test` in `device/`. Expected: all pass.

- [ ] **Step 5: RTX smoke check:**
  - `npm run bench -- --graph nanogpt-baby_b12.json --steps 50 --no-kernels`. Expected: `matmul kernel: tiled`, the
    time-by-op table still prints, and `load` within ~1 s of today's (~0.8-2.5 s).

- [ ] **Step 6: Commit:** `perf(device): the runtime picks the matmul kernel from paired timing`.

### Task 3: Measure on all devices and record

**Files:**
- Modify:
  - `docs/benchmarks.md` (new section "Robust matmul choice");
  - `docs/issues.md` (the "Unstable matmul choice on the phone" item: close it, or narrow it if the iPhone still
    flips);
  - `docs/plans.md` (checklist);
  - `docs/improvement-ideas.md` (idea 4 marked done with the result).

**Interfaces:**
- Consumes: Tasks 1-2. No `lower.js` swapping: this compares choices and load times, not step times. "Before" for the
  phone is jobs 7-10 in `runs/bench/`.

- [ ] **Step 1: iPhone.**
  - Queue 6 `auto` jobs (no `matmul` field), 200 steps, `"device": "iphone"`: 3 × Baby GPT b12 and 3 × b48.
  - Queue them one at a time and match results by job id (the queue response gives the id).
  - Record for each job `matmulChoice` (kernel, ms, pairs), `stepMs` and `loadMs`.
  - Expected: reg8 every time, and the timed reg8 ms within ~15% of `stepMs`.

- [ ] **Step 2: RTX and Mac.**
  - Three `auto` bench runs each of Baby GPT b12 and `nanogpt-char` b64 (char at 5 steps on the Mac).
  - Expected: tiled every time.
  - Record load time against a run of `main`.

- [ ] **Step 3: Write it up.**
  - `docs/benchmarks.md`: a table of device, model, choices (e.g. "reg8 6/6"), timed vs real ms, and load time before
    and after.
  - Update `docs/issues.md`, tick `docs/plans.md`, and mark idea 4 done in `docs/improvement-ideas.md`.
  - If the phone still flips, say so in all three, and don't mark idea 4 done.

- [ ] **Step 4: Commit:** `docs: matmul choice results on the iPhone, RTX and Mac`.
