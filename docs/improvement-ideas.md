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
| 4 | ~~Make the phone's `auto` matmul choice stable~~ **done** | iPhone reg8 6/6 (was 2/4); RTX, Mac tiled 6/6 | small (`autotune.js`) |
| 5 | ~~Drop no-op `expand` copies~~ **done** | measured together with 6 | small (`lower.js`) |
| 6 | ~~Parallel `sum` for few outputs over a long reduction~~ **done** (as split sums in `lower.js`) | 5 + 6: RTX −4 to −9%, Mac −2 to −3%, iPhone 0 to −6% (noisy) | small (`lower.js`) |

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
- **Re-measured after scalar fusion (2026-11-11):** the optimizer group is now 2-6% of a step (11% only on the RTX at
  b12) and layer norm 1-4% (9% on the RTX at b12), so this idea ranks below 5 and 6.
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

### 4. Make the phone's `auto` matmul choice stable (done 2026-11-12)
- **Result:** warmed-up paired timing with a majority rule; iPhone picks reg8 6/6 (it picked tiled in 2 of 4 before),
  RTX and Mac tiled 6/6; ~2 s of load on the phone against a forced kernel, about the same as the old `auto` (docs/benchmarks.md, "Robust
  matmul choice").
- **Later (2026-11-11):** the iPhone's reg8 was then a racing kernel (wrong results; docs/benchmarks.md, "reg8 race on
  the iPhone"). Fixed, it is 16-29% faster than tiled on the phone and `auto` still picks it.
- **Problem:** with split-K, `reg8` is 25% faster on the iPhone, but `auto` picked `tiled` in one of two runs
  (docs/issues.md, "Unstable matmul choice on the phone").
- **Options:**
  - more timing rounds, or a longer TARGET_MS, on slow devices (`device/autotune.js`);
  - remember the choice per device (for example in local storage, keyed by adapter info and graph hash);
  - report the chosen kernel to the host so run logs show it (a protocol change: needs approval).

### 5. Drop no-op `expand` copies (done 2026-11-11, with 6)
- **Result:** see docs/benchmarks.md, "No-op expands and split sums".
- **Problem:** every `expand` in the GPT graphs has an output shape equal to its input shape, so it is a plain copy.
  There are 16 per step at Baby GPT b12 and 24 at `nanogpt-char`; six of char's copy a `[64,6,256,256]` attention
  tensor (100 MB) every step.
- **Fix:** in `lower.js`, treat an `expand` whose shape equals its input's like a clone: readers read the source, and
  the node goes (a graph output keeps its copy, as clones do).
- **Gain:** the `expand` group is 2-3% of a step on the RTX and the Mac (2.7 ms of 125 on the RTX, 20.8 ms of 1,066
  on the Mac, for char).

### 6. Parallel `sum` for few outputs over a long reduction (done 2026-11-11, as split sums)
- **Result:** built as a lowering (view + two existing sums), not a new kernel. The `sum` group fell 40-50% on the
  RTX but only ~10% on the Mac. Left open: the layer-norm-backward row sums (last-dim reductions), which need a
  workgroup-per-row kernel like `rowwise`; they are most of the Mac's remaining `sum` time.
- **Problem:** `sum` runs one thread per output, looping over the reduced elements. Bias gradients have few outputs
  and a long reduction:
  - `[48,64,128] -> [128]`: 128 threads (two workgroups on the whole GPU), 3,072 reads each, 9 per step at b48;
  - `[64,256,384] -> [384]`: 384 threads, 16,384 reads each, 13 per step for char;
  - the loss's `[N] -> []`: one thread.
- **Fix:** when outputs are few and the reduction is long, give each output a workgroup that splits the reduction and
  combines in workgroup memory (like `rowwise` in `reduce.js`), or reduce in two passes.
- **Also:** layer-norm-backward row sums (`[48,64,128] -> [48,64,1]`, 18 per step, 128 reads per thread) could use the
  same kernel.
- **Gain:** the `sum` group is 12-16% of a step on the RTX and 10-11% on the Mac at b12-b48; 5% (RTX) and 2% (Mac) at
  char.

## Smaller ideas
- **Read permuted heads in place:** 32 head split/merge permutes per step at b12 (`[0,2,1,3]` on
  `[12,64,4,32]`↔`[12,4,64,32]`) are real copies. bmm could read that layout directly with strides, as it already
  reads transposes (`t: true`).
- **Align split-K chunks to the 16-wide K block:** use `Kc = ceil(K / S / 16) * 16`. Today K 16384 with S 3 gives
  Kc 5462, which starts chunks mid-block. A tiny gain, but free. Note the change in the split-K spec.
- **Faster forward linears with K = 128:** 24-tile forward shapes (768×128) still run at ~2.5 TFLOP/s on the RTX.
  Split-K doesn't apply because K is short. Options:
  - smaller tiles (32×32) as an `auto` candidate;
  - fusing the following bias `add` into the matmul's store (the graph has `mm` + `add`, not `addmm`).
- **Embedding gradient (`index_put`):** every output thread scans every token index (a `shortcut:` comment in
  `device/kernels/indexing.js`). For char, the 65×384 output with 16,384 indices is ~409M iterations a step. Check
  its share in the by-op table before acting; for character vocabularies it may already be small.
  - Measured 2026-11-11: 2-3% of a step on the RTX at b12-b48, under 1% elsewhere. Not worth it yet.

## Split-K review follow-ups (deferred minors)
From the final split-K review (all Minor):
- **Collision check:** the `_splitk` name check should use every value's metadata, not only the nodes left after
  dead-code removal.
- **Leading dimension:** `matmul()` should assert `node.out.shape[0] === split`.
- **Missing tests:**
  - a `lower.js` test with a transposed operand (a weight gradient; K comes from `shape.at(-2)`);
  - `gpt_tiny_muon` in the forced split-K runtime loop;
  - a test that separates `minK` from `minChunk`.

## Scalar fusion review follow-ups (deferred minors)
- The 7-buffer test only checks `leaves <= 7`; it should also check that fusion happened.
- The `lower.test.js` fusion invariants don't run on `gpt_tiny_adamw` / `gpt_tiny_muon`, where scalar fusion happens.
- The header comment of `device/kernels/elementwise.js` still says fused operands have the same shape.

## Suggested order (updated 2026-11-11, after split sums)
1. ~~Idea 5~~ and ~~idea 6~~: done 2026-11-11. Next in this line: row sums with a workgroup per row.
2. **Idea 2** (load time; also offsets the ~2 s the matmul choice adds on the phone). Idea 4: done 2026-11-12.
3. **Idea 3**, then the smaller ideas, chosen from the by-op table on each device.
4. On the Mac, matmuls are 52-67% of a step and the kernel tops out at ~1.45 TFLOP/s: the matmul kernel itself is the
   Mac's biggest lever (a design of its own).
