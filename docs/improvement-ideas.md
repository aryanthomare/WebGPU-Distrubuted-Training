# Kernel improvement ideas (review, 2026-11-11)

Ideas from a review of `device/kernels/`, `device/lower.js`, `device/runtime.js` and `device/autotune.js`, after
split-K. Nothing here is built or measured yet. Each idea needs a design and the user's approval before work starts
(CLAUDE.md, "Adding a new feature"). Kernel counts come from lowering the bench graphs in `fixtures/bench/`.

## Where the time goes
- A Baby GPT b12 step runs **527 kernels**; `nanogpt-char` b64 runs **735**. Matmuls are 75 of the 527 (51 mm, 24 bmm).
- The ~450 non-matmul kernels together take about 40% of a step. Most of them are tiny, so dispatch overhead counts:
  - RTX 5080: ~2 µs per dispatch;
  - iPhone: ~30 µs per dispatch.
- Kernels per op, Baby GPT b12: add 73, sum 64, mul 50, sub 46, permute 40, div 38, layer norm 27 (×3 parts),
  sqrt 27, bmm 24, expand 16, scalar_tensor 14, split 12.
- **Fewer kernels per step is the main lever**, more than faster single kernels.

## Ranked ideas

| # | Idea | Expected gain | Size |
|---|---|---|---|
| 1 | ~~Fuse scalar-shaped nodes into their readers~~ **done** | −87 kernels (b12), −123 (char); RTX −6.5%, Mac −1.7% at b12 | small (`lower.js`) |
| 2 | Cache compiled pipelines by shader text | ~4× fewer compiles at load; no step-time change | small (`gpu.js`) |
| 3 | Multi-output fused kernels (optimizer update, layer norm) | −54 (optimizer) and −18 (layer norm) kernels at b12 | medium; new feature |
| 4 | Make the phone's `auto` matmul choice stable | up to 25% on the iPhone when it picks wrong | small; needs a design |

### 1. Fuse scalar-shaped nodes into their readers (done 2026-11-11)
- **Result:** 527 → 440 kernels at b12 (735 → 612 for char); Baby GPT b12 6.5% faster on the RTX, 1.7% on the
  Mac; `nanogpt-char` unchanged (docs/benchmarks.md, "Scalar fusion"). iPhone not measured yet.
- **Problem:** AdamW computes three one-element values per parameter, each as its own kernel. Fusion skips them
  because their shape (`[]`) differs from the reader's (`fuseElementwise` in `device/lower.js` requires equal shapes).
  - `sub(1, mul(lr, 0.1))` (weight decay)
  - `div(lr, sub(1, pow(0.9, step)))` (bias correction 1)
  - `sqrt(sub(1, pow(0.99, step)))` (bias correction 2)
- **Fix:** allow a one-element node to fuse into any element-wise reader. Broadcasting already reads index 0, so the
  inlined expression is the same for every element.
- **Gain:** 81 of 527 kernels at b12, 117 of 735 for char.
- **Cost:** each element of the reader recomputes a scalar expression (a few flops), far cheaper than a dispatch.

### 2. Cache compiled pipelines by shader text
- **Problem:** at b12 the 527 kernels are only **121 distinct shaders**. Layers repeat the same shapes, yet every one
  is compiled again, and `auto` compiles every matmul twice (tiled and reg8).
- **Fix:** a `Map<code, pipeline>` in `compileNode` (`device/gpu.js`). Bind groups stay per node.
- **Gain:** load time only (docs/issues.md, "M5 load time"); step time is unchanged.

### 3. Multi-output fused kernels
- **Optimizer:** each parameter update is three kernels: m, v and the new weight. m and v can't be inlined into the
  update because they are graph outputs (state). One kernel could write all three.
  - Gain: −54 kernels at b12 (27 params × 2).
  - Option: a dedicated `adamw` pattern in `lower.js`.
- **Layer norm:** each `native_layer_norm` runs three kernels: mean, rstd and y (`device/kernels/norm.js`). The mean
  kernel and the rstd kernel each compute *both* statistics, so the row is read four times.
  - Fix: one row-parallel kernel (like `rowwise` in `reduce.js`) writing all three.
  - Gain: −18 kernels and ~half the layer norm reads at b12.
- **Needs:** generators whose one kernel writes several output bindings. Today a multi-output node returns one part
  per output.

### 4. Make the phone's `auto` matmul choice stable
- **Problem:** with split-K, `reg8` is 25% faster on the iPhone, but `auto` picked `tiled` in one of two runs
  (docs/issues.md, "Unstable matmul choice on the phone").
- **Options:**
  - more timing rounds, or a longer TARGET_MS, on slow devices (`device/autotune.js`);
  - remember the choice per device (for example in local storage, keyed by adapter info and graph hash);
  - report the chosen kernel to the host so run logs show it (a protocol change: needs approval).

## Smaller ideas
- **Read permuted heads in place:** 32 head split/merge permutes per step at b12 (`[0,2,1,3]` on
  `[12,64,4,32]`↔`[12,4,64,32]`) are real copies. bmm could read that layout directly with strides, as it already
  reads transposes (`t: true`).
- **Row-parallel `sum`:** one thread per output loops serially over every token. A bias gradient `[64,256,384]→[384]`
  is 16,384 strided reads per thread. A workgroup-per-output tree, like softmax's, would parallelise it.
  - The `sum` group is 4-7% of a step, and it grew on the Mac with split-K (0.26 → 0.64 ms).
- **Align split-K chunks to the 16-wide K block:** use `Kc = ceil(K / S / 16) * 16`. Today K 16384 with S 3 gives
  Kc 5462, which starts chunks mid-block. A tiny gain, but free. Note the change in the split-K spec.
- **Faster forward linears with K = 128:** 24-tile forward shapes (768×128) still run at ~2.5 TFLOP/s on the RTX.
  Split-K doesn't apply because K is short. Options:
  - smaller tiles (32×32) as an `auto` candidate;
  - fusing the following bias `add` into the matmul's store (the graph has `mm` + `add`, not `addmm`).
- **Embedding gradient (`index_put`):** every output thread scans every token index (a `shortcut:` comment in
  `device/kernels/indexing.js`). For char, the 65×384 output with 16,384 indices is ~409M iterations a step. Check
  its share in the by-op table before acting; for character vocabularies it may already be small.

## Split-K review follow-ups (deferred minors)
From the final split-K review (all Minor):
- **Collision check:** the `_splitk` name check should use every value's metadata, not only the nodes left after
  dead-code removal.
- **Leading dimension:** `matmul()` should assert `node.out.shape[0] === split`.
- **Missing tests:**
  - a `lower.js` test with a transposed operand (a weight gradient; K comes from `shape.at(-2)`);
  - `gpt_tiny_muon` in the forced split-K runtime loop;
  - a test that separates `minK` from `minChunk`.

## Suggested order
1. **Ideas 1 and 2:** small and independent of each other; idea 1 helps every device.
2. **Idea 4:** the iPhone's 25% swing is the biggest single-device gap.
3. **Idea 3:** a larger change to how kernels are generated.
4. **The smaller ideas**, chosen from the by-op table on each device.
