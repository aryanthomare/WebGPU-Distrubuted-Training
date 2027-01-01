# A third matmul kernel (`reg8x4`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the fastest variant found in the 2026-12-30 sweep as a third matmul kernel. A device's `auto` choice takes it only
where it is faster, so the RTX 5080 gains 7-11% on its big models and keeps `tiled` on Baby GPT.

**Architecture:** `reg8x4` is one more generator in `device/kernels/matrix.js` behind the same `tiles()` interface, so mm, addmm, bmm,
split-K and convolutions that run as matmuls all get it. `auto` (`device/autotune.js`, `device/runtime.js`) times the three kernels in
rounds of whole steps instead of two in pairs, and keeps `tiled` unless another kernel is clearly and consistently faster. The device
reports the new kernel's time in `probe_result.matmul`; the host records it.

**Tech Stack:** WGSL, JavaScript (Node test runner, headless Chrome), Python (host), pytest.

**Spec:** the design is approved in chat (2027-01-01); the measurements are in docs/benchmarks.md, "Matmul tile shapes (2026-12-30)". Whole
steps, ms, with each kernel forced:

| Step | RTX `tiled` | RTX `reg8x4` | RTX `reg8` | Mac `tiled` | Mac `reg8x4` | Mac `reg8` |
|---|---|---|---|---|---|---|
| Baby GPT b12 | 1.77 | 1.85 (+4.5%) | 2.24 | 5.94 | 5.45 (-8.2%) | 5.73 |
| `mnist-resnet` b32 | 1.68 | 1.61 (-4.1%) | 1.97 | 6.29 | 5.63 (-10.5%) | 6.07 |
| `bench_mlp` b16384 | 22.18 | 19.78 (-10.8%) | 23.71 | 168.7 | 145.6 (-13.7%) | 145.5 |
| `nanogpt-char` b64 | 119.0 | 110.8 (-6.9%) | 137.3 | 1,040 | 905 (-13.0%) | 908 |

The kernel: a 64x64 output tile, 16 x 8 threads (`@workgroup_size(16, 8)`: 16 across the columns, 8 down the rows), each thread 8 rows
by 4 columns of outputs (8 `vec4f` accumulators), K in blocks of 16. Both pieces sit in workgroup memory as `vec4f` along the outputs:
`ta[k * 16 + r / 4]` holds rows r..r+3 and `tb[k * 16 + c / 4]` columns c..c+3, 256 `vec4f` each (8 KB together). Each thread loads its own
rows (columns). For `a`, thread (x, y) loads block row k = x, its 8 rows as 2 `vec4f`. For `b`, it loads block rows k = y and y + 8, its
4 columns as 1 `vec4f` each. Past an edge, values load as zero. The inner loop over the block is not unrolled. The prototype
(`g64x64_8x16_k16_v`) matched `tiled` bit for bit on every shape checked: each output is summed over k in the same order.

**Approaches:** (1, chosen) a third kernel that `auto` times with the other two; (2) replace `reg8` with it: `reg8x4` equals or beats `reg8`
on the RTX and the Mac, but the iPhone picks `reg8` (16-29% faster than `tiled` there) and `reg8x4` is unmeasured on it, which can't
be done now; (3) replace `tiled` with it: 4.5% slower on Baby GPT on the RTX.

## Global Constraints

- **Spec change (needs the user's confirmation before Task 2):** `probe_result.matmul.kernel` may be `"reg8x4"`, and `matmul` gains an
  optional `reg8x4_ms` (median ms per step, or `null`). No protocol version bump: the host only records the field, and devices that
  don't send it (the Swift app) stay valid.
- Every workgroup-memory write in `reg8x4` is a whole `vec4f` (a lane write raced on WebKit, docs/issues.md).
- `tiled` stays the default and the fallback: a kernel that fails to compile on a device is left out of the choice, never an error.
- The choice rule stays the same for each candidate: a median gain over `tiled` of at least 2% (`MARGIN`) and faster in at least 70% of
  the rounds (`MAJORITY`). Among candidates that qualify, the one with the largest median gain wins.
- The Swift runtime (`ios/WGDT`) is out of scope: it keeps timing `tiled` against `reg8` and calls `autotune.js` `pickMatmul` with
  two-kernel pairs, which must give the same answers as today.

## Review Focus

- Shapes off the tile (M or N under 8, K under 16, sizes not multiples of 64), every transposed-operand combination, split-K with
  empty chunks, bmm batches: the existing loops in `kernels.test.js`, `transformer.test.js` and `conv.test.js` gain `reg8x4` (Task 1).
- A remembered choice from the two-kernel code must be timed again: `matmulCodes` includes the `reg8x4` shaders, so the key changes (Task 3).
- `reg8x4` or `reg8` fails to compile: the choice is made among the rest (Task 3, `pickMatmul` with a `null` candidate).
- A device that sends the old four keys (the Swift app) and one that sends five are both recorded; a bad `reg8x4_ms` drops only the
  record (Task 2).
- Load time grows by about half (three kernels per round instead of two); measured in Task 4, not capped here.

---

### Task 1: The `reg8x4` kernel

**Files:** Modify `device/kernels/matrix.js`; Test `device/tests/matmul.test.js`, `device/tests/kernels.test.js`,
`device/tests/transformer.test.js`, `device/tests/conv.test.js`

**Interfaces:** Produces `node.matmul === 'reg8x4'` accepted by `tiles()` (same `workgroups`, `refs`, `numel` as `tiled`).

- [ ] **Step 1: Write the failing tests**
  - `matmul.test.js`: extend `node.matmul picks the kernel`: `generateNode(mm({ matmul: 'reg8x4' }))` has `@workgroup_size(16, 8)`, and the
    same `refs`, `numel`, `workgroups`, `out` as `tiled`. Extend `reg8 writes workgroup memory only as whole vec4s` to `reg8x4` (plain and
    split 3): no `ta[..][..] =`, and `ta[...] = v;` / `tb[...] = v;` are present.
  - `kernels.test.js` (line 260), `transformer.test.js` (77) and `conv.test.js` (60): the kernel loops become
    `['tiled', 'reg8', 'reg8x4']`, with their existing sizes and tolerances (1e-5; 1e-4 for the 16,384-long K).
- [ ] **Step 2: Run** `npm test` in `device/`. Expected: the `reg8x4` cases fail with `unknown matmul kernel "reg8x4"`.
- [ ] **Step 3: Implement** `reg8x4Code({ head, M, N, prologue, a, b, store })` in `matrix.js` (layout under Spec above), add it to `CODE`,
  and update the file's header comment.
- [ ] **Step 4: Run** `npm test` in `device/`. Expected: all pass.
- [ ] **Step 5: Commit**

### Task 2: The spec and the host

**Files:** Modify `spec/protocol.md` (`probe_result`), `host/coordinator/netdevice.py` (`_matmul`); Test `tests/host/test_server.py`

- [ ] **Step 1: Spec.** `probe_result` example and text: `kernel` is `tiled`, `reg8` or `reg8x4`; `reg8x4_ms` is optional, a median like the
  others, `null` when that kernel wasn't timed. Commit the spec change alone.
- [ ] **Step 2: Write the failing test** `test_probe_matmul_may_carry_a_third_kernel` in `test_server.py`:
  `_matmul({"matmul": {**good, "kernel": "reg8x4", "reg8x4_ms": 30.0}})` returns that dict; `{**good, "reg8x4_ms": None}` is kept;
  `reg8x4_ms` of `-1` or `nan`, `kernel: "wide"`, or an unknown sixth key gives `None`; the old four-key dicts are unchanged.
- [ ] **Step 3: Run** `python -m pytest -q -p no:logging -n 0 tests/host/test_server.py -k matmul`. Expected: the new test fails.
- [ ] **Step 4: Implement** in `_matmul`: keys are the four, optionally plus `reg8x4_ms`; kernel one of the three; the result carries
  `reg8x4_ms` only when the device sent it.
- [ ] **Step 5: Run** the same command. Expected: pass. **Commit.**

### Task 3: `auto` chooses among three

**Files:** Modify `device/autotune.js` (`MATMUL_SETTINGS`, `matmulCodes`, `pickMatmul`, `timePairs`), `device/runtime.js` (`#build`,
`#chooseSteps`), `device/prepare.js` (`matmul` option), `device/agent/agent.js` (`probe_result.matmul`), `device/bench/page.js`
(`compareKernels`, `choiceLines`), `device/bench.js` (usage line); Test `device/tests/matmul.test.js`, `device/tests/runtime-matmul.test.js`,
`device/tests/agent.test.js`, `device/tests/prepare.test.js`, `device/e2e/e2e.test.js` (kernel list, line 123)

**Interfaces:**
- `MATMUL_SETTINGS = ['auto', 'tiled', 'reg8', 'reg8x4']`; `KERNEL_NAMES = ['tiled', 'reg8', 'reg8x4']` (exported).
- `timePairs(device, candidates, maxReps, clock)`: `candidates` is `{ tiled, ...others }` (any count, `tiled` first); round i times them
  starting at candidate `i % n` in key order, so two candidates alternate exactly as today. It returns `Array<{ [name]: ms per step }>`.
- `pickMatmul(rounds, margin = MARGIN)`: the candidates are the keys of the rounds other than `tiled`, and one with a `null` in any round is
  left out. Returns `'tiled'` or the qualifying candidate with the largest median gain.
- `matmulChoice`: `{ kernel, ms: { tiled, reg8, reg8x4 } (median ms, null for a kernel that didn't compile), pairs, remembered }`.
- `probe_result.matmul` gains `reg8x4_ms: c.ms?.reg8x4 ?? null`.

- [ ] **Step 1: Write the failing tests** (`matmul.test.js` unless named)
  - `pickMatmul: the largest qualifying gain wins among three`: tiled 10, reg8 9, reg8x4 8.5 in every round → `'reg8x4'`; reg8x4 `null` →
    `'reg8'`; both at 9.85 → `'tiled'`; reg8x4 8.5 in 6 of 10 rounds and 11 in the rest → `'reg8'` (reg8x4 misses the majority). The
    existing two-kernel assertions stay unchanged (the Swift runtime's calls).
  - `timePairs: three candidates rotate their order`: fake device costs `{ tiled: 35, reg8: 26, reg8x4: 30 }`: 10 rounds, the first three
    ordered `[t, r, w]`, `[r, w, t]`, `[w, t, r]`, every value equal to its cost. The existing two-kernel tests stay unchanged.
  - `matmulCodes`: the codes of all three kernels (length 3 for an mm), so a two-kernel remembered key can't match.
  - `runtime-matmul.test.js`: the forced, split-K and `probe+parts` loops gain `'reg8x4'`; the `auto` test asserts
    `choice.ms.reg8x4 > 0` and `KERNEL_NAMES.includes(choice.kernel)`; the convolution test's forced list gains `'reg8x4'`.
  - `agent.test.js`: a choice `{ kernel: 'reg8x4', ms: { tiled: 44, reg8: 40, reg8x4: 34 } }` is sent as
    `{ kernel: 'reg8x4', tiled_ms: 44, reg8_ms: 40, reg8x4_ms: 34, remembered: false }`; a remembered one carries `reg8x4_ms: null`.
  - `prepare.test.js`: `prepareGraph(ir, { matmul: 'reg8x4' })` changes only the matmul parts, and they carry `matmul: 'reg8x4'`.
- [ ] **Step 2: Run** `npm test` in `device/`. Expected: those tests fail, everything else passes.
- [ ] **Step 3: Implement.** `#build` compiles one alternate step list per non-`tiled` kernel (a list becomes `null` when its kernel fails
  to compile) and times `tiled` plus every non-null list. `prepare.js` takes any name in `KERNEL_NAMES` other than `auto`.
  `compareKernels` alternates all three, and `choiceLines` prints each timed kernel.
- [ ] **Step 4: Run** `npm test` in `device/`, then the host suite. Expected: all pass. **Commit.**

### Task 4: On the PC and the Mac; docs

- [ ] **Kernel checks on the Mac M4's Chrome** (in `~/wgdt-ios`, node_modules linked): `node --test tests/kernels.test.js tests/conv.test.js
  tests/transformer.test.js tests/runtime-matmul.test.js`. Expected: every `reg8x4` case passes. The known Mac-only failures
  (docs/issues.md) stay the same.
- [ ] **Swift suite on the Mac**, after `bash ios/sync-to-mac.sh`: `swift test --no-parallel`. Expected: 73 of 73 (its two-kernel `pickMatmul`
  calls are unchanged).
- [ ] **Speed:** each kernel forced, alternated, whole steps of Baby GPT b12, `mnist-resnet` b32, `bench_mlp` b16384 and `nanogpt-char` b64
  on the RTX and the Mac, then 3 `auto` loads each: which kernel `auto` picks and the load time. Expected: `auto` picks the fastest kernel
  or one within 2% of it. The RTX keeps `tiled` on Baby GPT and `reg8x4` roughly matches the table above.
- [ ] **One live run** of `nanogpt-char` (PC Chrome + Mac Chrome, 4 rounds of 15 s). Expected: the reported kernels in the `probe` events,
  PC ms/step about 7% lower than 112-116, every check passes.
- [ ] **Docs:** `docs/benchmarks.md` (new section), `docs/issues.md` ("Matmul tile size per GPU" entry), `docs/plans.md`, `CLAUDE.md` (the
  "Matmul kernel per device" line). Add to `docs/future.md`: `reg8x4` in the Swift runtime, and timing fewer rounds when a step is long.
- [ ] **Before merging:** the full host suite, then `npm run test:all` in `device/`. Commit.

**Not in this plan:** the iPhone. Its Safari page will time `reg8x4` too once this ships. Run a `check reg8x4` call job on the phone
(`runtimeScenario`, `probe+chunk`, `gpt_tiny_adamw`, `{ matmul: 'reg8x4' }`) when it is available, as CLAUDE.md asks after a kernel
change. Until then its join check against M3 is the safety net.
