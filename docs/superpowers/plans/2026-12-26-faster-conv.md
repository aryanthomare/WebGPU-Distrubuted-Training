# Faster Convolutions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run convolutions, forward and backward, as tiled matmuls where that is faster, on every device.

**Architecture:** `matrix.js` exposes its two tile kernels with any WGSL expression as a load. `conv.js` describes each part of a
convolution as such a matmul, or cuts the direct weight gradient into blocks. `runtime.js` times `tiled` against `reg8` for them too.

**Tech Stack:** WGSL, Node 20, headless Chrome.

**Spec:** docs/superpowers/specs/2026-12-26-faster-conv-design.md

## Global Constraints
- Graph format, protocol, exporter and M3 don't change; no fixture changes; no new dependency.
- The code generated for `mm`, `addmm` and `bmm` stays byte for byte the same (devices remember their choice by it).
- The scratch values of a node are the same with `tiled` and `reg8` (the runtime allocates them once).
- Both devices are benchmarked once, after all the changes.

## Review Focus
1. Height and width that differ in size, kernel, stride, padding and dilation: no part may swap them.
2. A size the stride doesn't divide, and pixels no window reaches (1x1 kernel, stride 2): their gradient is 0.
3. Dilation and stride with a common factor (2 and 2; 2 and 4): some phases have no kernel value at all.
4. An output mask that leaves out any part; a bias.
5. More than 65,535 tiles on one side: the direct kernel, not an invalid dispatch.

### Task 1: matmul tiles with any load
**Files:** `device/kernels/matrix.js`, `device/kernels/reduce.js` (export `sum`); test `device/tests/matmul.test.js`
**Produces:** `tiles(node, { refs, metas, out, B = 1, M, N, K, S = 1, a, b, at, fits, plus, head })` -> a kernel part `{ code, refs, numel,
workgroups }`. `a` / `b`: WGSL expressions of `q` (0..B-1), `m` / `n` and `k`; `at`: the flat output index of (q, m, n); `fits`: an extra condition on
writing; `plus`: WGSL added to a value (`+ ` included); `head`: extra functions. With S > 1 the output is `[S, B, M, N]`. `canTile({ B, M, N, S })`.
- [ ] Record the SHA-256 of the code of `mm`, `addmm`, `bmm`, with and without split, for both kernels, before the change; the same after.
- [ ] Move `matmul`'s code generation into `tiles`. `matmul.test.js` and `kernels.test.js` pass. Commit.

### Task 2: convolutions as matmuls
**Files:** `device/kernels/conv.js`; tests `device/tests/conv.test.js` (new), `device/tests/cases.js`
- [ ] Tests: `convCase(shape)` runs forward and backward with random values against float64 loops, relative error below 1e-5, for `tiled` and
  `reg8`: a grid over Review Focus 1-4, groups 1, 2 and depthwise, channels below and above 16. The generator returns the expected
  parts: forward 1; backward 16 -> 32 input 1 + weight 2 + bias; tile code (`var<workgroup>`) only where the rule says so. See the part checks fail.
- [ ] Implement forward, input gradient with phases, weight gradient (split-K or blocks), bias by `sum`. Pass. Commit.

Phases (one per direction): kernel values that reach a pixel `x = p * S + ph` solve `k * D = ph + P (mod S)`. With `g = gcd(S, D)`: none unless
`g` divides `ph + P`; else `k = first + j * S / g`, `first = ((ph + P) / g * inverse(D / g mod S / g)) mod (S / g)`; at most `ceil(K g / S)` of them.

### Task 3: the choice per device
**Files:** `device/runtime.js`, `device/autotune.js`; test `device/tests/runtime-matmul.test.js`, `matmul.test.js`
**Produces:** `hasMatmul(node, metaOf)` in `autotune.js`: whether the node's code depends on `node.matmul`.
- [ ] Tests: true for `mm` and a 16 -> 16 convolution, false for a depthwise one; `cnn_zoo` and `mnist_resnet` match M3 with
  `tiled`, `reg8` and `auto`. See it fail.
- [ ] Implement; `matmulKey` covers these nodes. Pass. Commit.

### Task 4: devices and docs
- [ ] Both full suites on the PC; kernel, runtime and convolution tests on the Mac.
- [ ] Profile before and after on both: `mnist-resnet`, `mnist-vae`, LeNet-5, Conv3d, `nanogpt-baby`. Tune only the thresholds.
- [ ] `docs/benchmarks.md`, `plans.md`, `issues.md`, `assumptions.md`, `CLAUDE.md`. Review the branch.
