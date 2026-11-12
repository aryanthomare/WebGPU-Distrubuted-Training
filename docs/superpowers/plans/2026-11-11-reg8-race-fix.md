# reg8 Workgroup Race Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `reg8` gives the right answer on the iPhone (Chrome on iOS = WebKit's WGSL compiler), so phone runs pass M3's
checks again, and a phone can run the kernel checks itself.

**Architecture:**
- `reg8` fills workgroup memory by writing one lane of a shared `vec4f` per thread (`ta[i][li % 4u] = v`). WGSL lets a
  lane write touch the whole vector, and WebKit does: four threads race and the matmul is wrong (error 0.83 on a
  64x16x64 product). The fix: each thread builds whole `vec4f`s in a local variable and writes them whole.
- A bench job `{ call: { fn, args } }` runs a function from `device/tests/cases.js` on the device. The host serves the
  M3 fixtures (`/fixtures/ir/`, `/fixtures/kernels/`) it reads.
- No IR, protocol or spec change. The remembered matmul choice re-times by itself: its key hashes the matmul WGSL.

**Tech Stack:** JavaScript (ES modules), node:test, headless Chrome via playwright-core (`npm test` in `device/`);
Python/aiohttp host, pytest.

**Spec:** the in-chat design approved 2026-11-11 (no spec file: a bounded fix). Evidence (iPhone, bench jobs on
branch `iphone-verify`, `runs/bench/20261111.jsonl`):
- reg8 `matmulCase` errors 0.83-0.93; tiled 2e-7 to 2e-6;
- the whole-vec4 variant: 2e-7 to 2e-6, and passes `runtimeScenario('probe+chunk', 'gpt_tiny_adamw', { matmul: 'reg8' })`;
- reg8 fails the same with split-K or split sums off, so neither is involved.

The tested variant is saved at `$TEMP/claude/.../scratchpad/reg8v-experiment.patch` (throwaway; Task 1 rewrites it
into `reg8Code`).

## Global Constraints

- **Branch and commits:**
  - Branch `iphone-verify` (already exists, from `main`; it holds the uncommitted job-worker and server changes
    Task 2 commits).
  - Commit after each task; every message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Don't push except `git push mac:WebGPU-Distrubuted-Inference iphone-verify` in Task 3. Don't merge.
- **The load (reg8 only; tiled is untouched):**
  - Each 16-k x 64 piece of `a` and `b` is 256 `vec4f`s; thread `li` (0-63) writes entries `idx = li + 64p`,
    p = 0..3, with `s = idx / 16u` (k in block) and `w = idx % 16u` (which 4 rows, or 4 columns).
  - Lane c of entry idx is row (column) `4w + c` at `k = k0 + s`, zero past M (N) or `kEnd`, as today.
  - The vec4 is built in a function variable and stored with one whole write: `ta[idx] = v`.
  - The layout `[k in block][row / 4]` is unchanged, so the inner loop and the stores stay as they are.
- **Comment:** one line at the load: a lane write to a shared vector may touch the whole vector (WGSL); WebKit's
  compiler does, and four threads raced (iPhone, 2026-11-11).
- **Device runs:** once, in Task 3, as one group (memory: benchmark once per group of changes).

## Review Focus

1. **Edge tiles** (M, N not multiples of 64, K not a multiple of 16) must still load zeros past the edge: the existing
   browser matmul cases with odd shapes cover it (reviewer: confirm they run reg8).
2. **Split-K** (`kBegin`/`kEnd` per workgroup layer) must bound the new load by `kEnd`, not K: the existing split
   cases (`split: 3`) with reg8.
3. **Transposed operands** (`a.t`, `b.t`) use `aAt`/`bAt` with the loop's `m`, `n`, `k`: the names the new load
   defines must match: the existing `ta`/`tb` cases.
4. **The guard test must fail on today's code**, so it really pins the race: Task 1 Step 2 watches it fail.
5. **The fixture routes** serve test data only, read-only, under `fixtures/`: a path outside it must not be served
   (aiohttp's static route refuses `..`): Task 2's test checks one `..` request.

---

### Task 1: reg8 writes whole vec4s to workgroup memory

**Files:**
- Modify: `device/kernels/matrix.js` (`reg8Code`, its load loop, lines 86-101; the doc comment above it)
- Test: `device/tests/matmul.test.js` (Node)

**Interfaces:**
- Produces: `generateNode` for a reg8 node: same `refs`, `numel`, `workgroups`, `out` as today; code changes only in
  the load.

- [ ] **Step 1: Write the failing guard test** in `device/tests/matmul.test.js`:

```js
test('reg8 writes workgroup memory only as whole vec4s (a lane write raced on the iPhone)', () => {
  for (const node of [mm({ matmul: 'reg8' }), mm({ matmul: 'reg8', split: 3, out: f32([3, 70, 65]) })]) {
    const { code } = generateNode(node, (r) => metas.get(r))[0];
    assert.doesNotMatch(code, /\bt[ab]\[[^\]\n]*\]\[[^\]\n]*\]\s*=/); // ta[i][lane] = ...
    assert.match(code, /\bta\[idx\] = v;/);
    assert.match(code, /\btb\[idx\] = v;/);
  }
});
```

- [ ] **Step 2: Run** `node --test tests/matmul.test.js` (in `device/`). Expected: FAIL on `doesNotMatch` (today's
  `ta[s * 16u + li / 4u][li % 4u] = v`).

- [ ] **Step 3: Implement** the load per Global Constraints in `reg8Code`, plus the comment. Update the doc comment of
  `reg8Code` (it says how the pieces are loaded).

- [ ] **Step 4: Run** `node --test tests/matmul.test.js`, then `npm test` in `device/`. Expected: all pass (the
  browser matmul cases run reg8 on the RTX: same answers).

- [ ] **Step 5: Commit:** `fix(device): reg8 writes whole vec4s to workgroup memory (a lane write raced on the iPhone)`.

### Task 2: A phone runs the kernel checks

**Files:**
- Modify: `host/coordinator/server.py` (the `/fixtures/ir/` and `/fixtures/kernels/` static routes; already in the
  working tree), `device/bench/job-worker.js` (the `call` job; already in the working tree), `CLAUDE.md` (the
  benchmark paragraph: one sentence with the `call` job example)
- Test: `tests/host/test_dashboard.py` (beside `test_join_qr_and_dashboard_page`)

**Interfaces:**
- Produces: a bench job `{ "graph": "<label>", "device": "iphone", "call": { "fn": "<cases.js export>", "args": [...] } }`;
  its result line is `{ job, value }` with what the function returned.

- [ ] **Step 1: Write the failing test** `test_m3_fixtures_are_served_for_phone_checks(tmp_path)`, using `start(NET, tmp_path)`:
  - GET `fixtures/ir/spiral_mlp/graph.json` → 200, JSON with `"nodes"`;
  - GET `fixtures/kernels/spiral_probe/env.wgts` → 200;
  - GET `fixtures/ir/../../host/serve.py` → not 200.

- [ ] **Step 2: Run** the test on `main`'s server code (`git stash` the server change, run, `git stash pop`).
  Expected: FAIL (404). Then with the change: PASS.

- [ ] **Step 3: Write the CLAUDE.md sentence:** a phone's kernel check, e.g.
  `[{"graph": "check reg8", "device": "iphone", "call": {"fn": "runtimeScenario", "args": ["probe+chunk", "gpt_tiny_adamw", {"matmul": "reg8"}]}}]`;
  `value.mismatches` is empty when it matches M3.

- [ ] **Step 4: Run** `python -m pytest -q -p no:logging` at the root. Expected: all pass.

- [ ] **Step 5: Commit:** `bench agent: a job can run a kernel check from tests/cases.js on the device; the host serves the M3 fixtures`.

### Task 3: Check on all devices and record

**Files:**
- Modify:
  - `docs/benchmarks.md` (new section "reg8 race on the iPhone"; a note on every earlier iPhone reg8 table: it
    timed the racing kernel);
  - `docs/issues.md` (new item under Live verification: runs from 2026-11-11 with the iPhone on reg8 trained on
    wrong matmuls; closed by this fix);
  - `CLAUDE.md` (the matmul line: the "12-25%" figure replaced by the re-measured one);
  - `docs/improvement-ideas.md` (idea 4's result: the phone's reg8 was the racing kernel; re-measured gain);
  - `docs/plans.md` (checklist).

**Interfaces:**
- Consumes: Task 1's kernel, Task 2's `call` job.

- [ ] **Step 1: iPhone correctness** (host running; one queue, match results by job id):
  - `matmulCase` with reg8 on `{M:64,K:16,N:64}`, `{M:128,K:96,N:192}`, `{M:70,K:33,N:50,ta:true,tb:true}`,
    `{M:65,K:17,N:130,bias:true}`, `{M:70,K:200,N:65,split:3}`. Expected: each ≤ 1e-5.
  - `runtimeScenario('probe+chunk', 'gpt_tiny_adamw', {matmul})` for tiled and reg8. Expected: `mismatches` empty.

- [ ] **Step 2: iPhone speed.**
  - Let the phone cool for a few minutes first.
  - Baby GPT b12 and b48, 200 steps, forced tiled and reg8 alternating, 2 pairs each.
  - Then 2 `auto` jobs of b12. Record `matmulChoice` (expect reg8 if it is still ≥ 5% faster).

- [ ] **Step 3: RTX and Mac.**
  - `npm test` in `device/` on the PC (done in Task 1).
  - On the Mac: push the branch, then `npm test` in `device/` there. Expected: all pass.

- [ ] **Step 4: A LAN run with the iPhone:**
  - the 3-device config (`min_devices 3`, Baby GPT);
  - every iPhone `verify` event `ok: True`.

- [ ] **Step 5: Write it up** in the files above, then commit: `docs: the reg8 race on the iPhone, its fix, re-measured`.
