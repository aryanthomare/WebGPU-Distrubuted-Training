# Transformers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train real PyTorch transformers (nanoGPT-style GPTs, `nn.TransformerEncoderLayer`, `F.scaled_dot_product_attention`)
on the devices, with AdamW, checked against M3 like every other model.

**Architecture:** The exporter learns four things: model buffers become graph constants, the optimizer is chosen
(SGD or AdamW, whose state is a new graph role), in-place ops are removed by functionalization, and fused attention is
decomposed before tracing. The graph format gains two input roles (version 3). The device gets about 20 kernels and
carries optimizer state on the GPU. A "transformer zoo" fixture exercises every new op on real traced nodes, as the CNN
zoo does.

**Tech Stack:** Python 3.14 + PyTorch 2.13 (`make_fx`, `torch.func.functionalize`), pytest; WGSL / WebGPU in Chrome,
Node 20 test runner.

**Spec:** none written. This plan was requested directly; the design decisions are listed below and need the user's
confirmation at plan review, before any code. Background: `docs/plans.md` (sub-project 3 prerequisite map),
`docs/future.md` ("In-place ops removed at export"), `docs/benchmarks.md`.

## Decisions to confirm (these stand in for a spec)

1. **Graph format version 3** (`spec/ir.md`, a spec change). Two new input roles:
   - `const`: a model buffer that never changes (a causal mask). `{"name", "role": "const", "state_dict": <buffer name>, "dtype", "shape"}`. No output.
   - `state`: optimizer state carried from one step to the next. `{"name", "role": "state", "state_name": <e.g. "adamw.m.0.weight", "adamw.t">, "dtype", "shape"}`,
     with an output `{"ref", "role": "state", "replaces": <input name>}`.
   Runtimes read versions 2 and 3 (3 only adds roles), so existing fixtures don't change.
2. **Optimizer state starts at zero every round** (whenever a device is given weights) and is never sent anywhere.
   No protocol change, live verification and replay stay exact, and transfer doesn't triple. Cost: Adam rebuilds its
   averages each round (bias correction covers the first steps). Answers the open question in `docs/issues.md`.
3. **Constants travel with the weights download**, under their buffer names; devices never send them back and the
   host never averages them. No protocol message changes. Cost at `shakespeare_char` size: ~1.5 MB of masks on top of
   43 MB per round.
4. **AdamW as PyTorch defines it** (bias-corrected, decoupled weight decay applied to tensors with 2 or more
   dimensions only, as nanoGPT does). Betas, eps and weight decay are baked into the graph; `lr` stays a per-round input.
   **Muon** (user asked 2026-11-10) as a third optimizer: `torch.optim.Muon`'s algorithm (momentum 0.95, Nesterov,
   5 Newton-Schulz steps with coefficients 3.4445, -4.775, 2.0315, eps 1e-7, weight decay 0.1) in float32 (PyTorch
   runs the iterations in bfloat16, which the graph doesn't have), with the `match_rms_adamw` learning-rate
   adjustment (`lr * 0.2 * sqrt(max(rows, cols))`) so one `lr` serves both optimizers. Muon updates the 2-D weights
   of `nn.Linear` layers that aren't shared with an `nn.Embedding`; every other parameter uses AdamW.
5. **Not in this plan:** dropout (needs seeded random numbers; stays in `docs/future.md`, so models use dropout 0),
   learning-rate schedules, gradient clipping, BatchNorm, compressed weight transfer.
6. **Data:** tiny-Shakespeare (1.1 MB, downloaded once, checksum-checked), character-level, cut into non-overlapping
   windows so a random train/test split can't leak.

## What the trace showed (2026-11-10, torch 2.13)

Tracing a nanoGPT-style GPT, `nn.TransformerEncoderLayer`, and SDPA / SiLU / GELU-tanh variants:
- A registered buffer (the mask) breaks tracing today (`Please convert all Tensors to FakeTensors`).
- `F.scaled_dot_product_attention` traces to `_scaled_dot_product_flash_attention_for_cpu_backward`, a fused CPU op.
  Replacing the function with its documented Python equivalent during tracing gives plain ops.
- `nn.MultiheadAttention` and SiLU trace in-place ops (`add_`, `copy_`, `sub_`). `torch.func.functionalize(step,
  remove="mutations_and_views")` removes them; views then appear as `view_copy`, `permute_copy`, `select_copy`,
  `split_copy`, plus many `clone` nodes.
- Tied weights (`wte.weight = lm_head.weight`) already trace correctly.
- Ops with no kernel yet: `embedding`, `index_put` (embedding's backward, `accumulate=True`), `native_layer_norm`
  (3 outputs), `_softmax`, `bmm`, `split_with_sizes` / `split.Tensor`, `select.int`, `arange.start_step`, `full`,
  `clone`, `alias`, `eq.Scalar`, `bitwise_and.Tensor`, `bitwise_not`, `logical_and`, `logical_not`, `add.Scalar`,
  `mul.Scalar`, and for AdamW `pow.Scalar` and `sqrt`. SiLU also leaves an `empty_permuted`.

## Global Constraints
- Branch `transformers` from `main`; commits per task; never push.
- `spec/ir.md` is updated in Task 1, before code that depends on it. `spec/protocol.md` and `spec/encoding.md` don't change.
- Existing suites stay green: `python -m pytest -q -p no:logging` (root), `npm test` (`device/`).
- Existing fixtures (`fixtures/ir/{spiral_mlp,mnist_mlp,mnist_cnn,cnn_zoo,bench_mlp}`) must not change: the default
  export path (SGD, no buffers, no in-place ops) produces byte-identical graphs except where a test says otherwise.
- Kernels use default WebGPU limits only (≤ 8 storage buffers, ≤ 256 invocations per workgroup, no optional features).
- Every new op is tested on real traced nodes against M3 (`tests/compare.js` tolerance) and whole steps at 1e-4.
- GPU only. PyTorch is the source of truth: no hand-written model math on the device.

## Review Focus
1. Optimizer state leaking between rounds or between devices: a second round must start from zero state on the
   device, in M3, in the simulated device, in live verification and in replay, or verification fails after round 1.
2. Constants treated as weights: averaged by the strategy, uploaded by the device, saved wrongly in checkpoints, or
   missing when a run is resumed from a checkpoint.
3. `index_put` with repeated indices (every real batch repeats characters): all contributions must add up.
4. Layer norm on rows with zero variance, and softmax on a row whose masked entries are all `-inf` except one, must
   stay finite and match M3.
5. A graph with ~3,000 nodes: load time, the number of kernels per submit, and evaluation memory on the host
   (a whole test set in one forward pass does not fit).

---

### Task 1: Graph format version 3 (spec, validator, M3)

**Files:**
- Modify: `spec/ir.md`, `host/interp/validate.py`, `host/interp/run.py`, `tests/host/test_interp.py` (or the file that
  holds the validator and `run_chunk` tests), `docs/assumptions.md`
- Test: `tests/host/test_ir_v3.py` (new)

**Interfaces:**
- Produces: validator accepts `version` 2 or 3; roles `const` and `state` as in "Decisions" 1 (rejected in a
  version-2 graph). `run_step(ir, params, batch, hyper, record=None, state=None)` and
  `run_chunk(ir, weights, chunk, hyper, state=None)`: `params` / `weights` may also hold the graph's `const` tensors
  by `state_dict` name (required when the graph has consts); `state` is a dict `state_name -> tensor` that is read
  and **updated in place**, missing entries start as zeros of the graph's dtype and shape, and `None` means a fresh
  dict. Return values are unchanged, and returned weights hold params only.

- [ ] **Step 1: failing tests** in `test_ir_v3.py`, on a hand-built 3-node graph (`w` param, `c` const, `m` state:
  `m2 = m + w*c`, `w2 = w - lr*m2`, loss = `sum(w2)`):
  `test_v3_roles_validate`; `test_const_and_state_refused_in_version_2`;
  `test_state_output_must_replace_a_state_input`; `test_state_starts_at_zero_and_carries_across_steps`
  (two steps in one `run_chunk` equal two hand-computed steps; a second `run_chunk` with the same `state` dict
  continues, with `state=None` restarts); `test_const_is_required_and_not_returned`;
  `test_version_2_graphs_still_run` (the spiral fixture).
- [ ] **Step 2:** run, expect failures on unknown roles / unexpected keyword.
- [ ] **Step 3:** update `spec/ir.md` (roles, version 3, "state is zero whenever weights are set"), then implement.
- [ ] **Step 4:** host suite green.
- [ ] **Step 5:** record Decisions 1-3 in `docs/assumptions.md` (Decided, user confirmed at plan review); commit.

### Task 2: Exporter: buffers, optimizers, functionalization, decomposed attention

**Files:**
- Modify: `host/exporter/trace.py`, `host/exporter/to_ir.py`, `host/exporter/__init__.py`
- Create: `host/models/gpt.py`, `tests/host/test_transformers.py`
- Modify: `scripts/make_fixtures.py`, `scripts/make_kernel_cases.py`; new fixtures `fixtures/ir/{gpt_tiny,gpt_tiny_adamw,transformer_zoo}`
  and `fixtures/kernels/{gpt_tiny_probe,gpt_tiny_adamw_probe,transformer_zoo_probe}`

**Interfaces:**
- Consumes: Task 1's roles and `run_chunk(..., state=)`.
- Produces:
  - `export(model, loss_fn, example_x, example_y, optimizer: dict | None = None) -> ExportResult` with
    `ExportResult(ir, weights, consts)`; `optimizer` is `None` / `{"name": "sgd"}` or
    `{"name": "adamw", "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.01}` (those defaults).
    or `{"name": "muon", "momentum": 0.95, "ns_steps": 5, "muon_weight_decay": 0.1, ...the adamw keys}`.
    State names: `adamw.t` (float32 scalar), `adamw.m.<param>`, `adamw.v.<param>`, `muon.m.<param>`.
    The Newton-Schulz norm is written with explicit dims (`(g * g).sum((0, 1)).sqrt()`), so it traces to ops the
    device has.
  - Tracing order: trace as today; if the graph has an in-place op, trace again through
    `torch.func.functionalize(step, remove="mutations_and_views")` and call `graph.eliminate_dead_code()`.
    While tracing, `torch.nn.functional.scaled_dot_product_attention` is replaced by its documented Python
    equivalent (causal mask, bool or float `attn_mask`, `scale`; `dropout_p > 0` raises `ExportError`).
  - `aten.X_copy.<overload>` is written as `aten.X.<overload>` when that overload exists on `torch.ops.aten.X`.
  - The graph is version 3 only when it has a `const` or `state` input; otherwise version 2, unchanged.
  - `host/models/gpt.py`: `gpt(seed=0, vocab=65, block=64, layers=4, heads=4, width=128, bias=True, flash=False) -> nn.Module`
    (nanoGPT's architecture: token + learned position embeddings, pre-norm blocks, manual attention with a `tril`
    mask buffer or `F.scaled_dot_product_attention(is_causal=True)` when `flash`, exact GELU, final layer norm, a
    bias-free head tied to the token embedding, dropout 0; input `(B, block)` int64, output `(B, block, vocab)`);
    `lm_loss(logits, y)` = cross-entropy over all positions; `transformer_zoo(seed=0) -> nn.Module` (in one model:
    a `gpt`-style block with the mask buffer, a block using `F.scaled_dot_product_attention`, an
    `nn.TransformerEncoderLayer(dropout=0, batch_first=True)` post-norm with ReLU and a bool `src_mask`, a SiLU MLP,
    a GELU-tanh MLP, a bias-free `Linear`).
  - Fixtures at vocab 65, block 16, width 32, 2 heads, 2 layers, batch 4: one-batch probe + five-batch chunk,
    `lr` 0.1 (SGD) and 0.001 (`gpt_tiny_adamw`, and a fourth fixture `gpt_tiny_muon`, covered wherever the other
    three are in Tasks 3 and 4).

- [ ] **Step 1: failing tests** in `test_transformers.py`:
  `test_gpt_exports_and_one_step_matches_torch_sgd` (M3 loss and new weights vs a hand-written torch step, 1e-6);
  `test_adamw_three_steps_match_torch_optim_adamw` (M3 `run_chunk` of 3 batches vs `torch.optim.AdamW` with the same
  settings, weights within 1e-5; `adamw.t == 3` in the state dict);
  `test_muon_three_steps_match_a_float32_copy_of_torch_muon` (a float32 copy of `torch.optim._muon`'s functions in
  the test, 1e-5; block `Linear` weights have `muon.m.*` state and no `adamw.*`, the tied embedding and all 1-D
  params the reverse);
  `test_mask_buffer_becomes_a_const_and_tied_weights_are_one_param`;
  `test_sdpa_exports_without_the_fused_op` and `test_sdpa_dropout_is_refused`;
  `test_in_place_models_export_functionalized` (zoo: no op whose name ends in `_` or contains `_copy`);
  `test_zoo_ops_are_the_expected_set` (pins `NEW_TRANSFORMER_OPS`, the list the kernels in Task 3 must cover);
  `test_existing_graphs_are_unchanged` (re-export spiral, mnist_cnn, cnn_zoo, bench_mlp: equal to their `graph.json`);
  `test_fixtures_match_record` for the three new fixtures (`rtol=1e-5`).
- [ ] **Step 2:** run, expect failures.
- [ ] **Step 3:** implement exporter changes and `gpt.py`; generate the new fixtures only.
- [ ] **Step 4:** host suite green.
- [ ] **Step 5:** commit.

### Task 3: Kernels for the new ops

**Files:**
- Modify: `device/kernels/{elementwise,layout,reduce,indexing,matrix}.js`, `device/kernels/index.js`
- Create: `device/kernels/norm.js`
- Test: `device/tests/kernels.test.js`, `device/tests/cases.js` (`PROBE` entries for the three fixtures)

**Interfaces:**
- Consumes: Task 2's fixtures and `NEW_TRANSFORMER_OPS`.
- Produces one generator per op, same contract as today (`{ code, refs, numel, workgroups? }` or an array with `out`):
  - element-wise specs: `eq.Scalar`, `bitwise_and.Tensor`, `bitwise_not` (bool: `1 - x`; ints: `~x`), `logical_and`,
    `logical_not`, `add.Scalar`, `mul.Scalar`, `pow.Scalar` (scalar base, tensor exponent), `sqrt`, `full`
    (`operands: [args[1]]`), `clone` and `alias` (identity);
  - `arange.start_step(start, end, step=1)`: `out[i] = start + i * step` in the output dtype;
  - `select.int(x, dim, index)` and `split_with_sizes(x, sizes, dim)` / `split.Tensor(x, size, dim)` (one part per
    non-null output), built on `layout.js`'s `indexWith`;
  - `_softmax(x, dim, half_to_float)`: next to `_log_softmax` in `reduce.js`, max-subtracted;
  - `embedding(weight, indices)`: `out[..., c] = weight[idx, c]`; other args must be their defaults;
  - `index_put(x, [indices], values, accumulate)`: exactly one index tensor (dim 0) and `accumulate == true`, else
    throw; each output thread adds every matching position's value;
  - `native_layer_norm(x, normalized_shape, weight, bias, eps)` in `norm.js`: outputs `[y, mean, rstd]` over the last
    `len(normalized_shape)` dims (biased variance, `rstd = 1 / sqrt(var + eps)`); `weight` / `bias` may be null; the
    `y` part reads the node's own `mean` and `rstd` values when both are produced, else computes them inline;
  - `bmm(a[B,M,K], b[B,K,N])`: `matrix.js`'s tiled kernel with a batch dimension on `workgroup_id.z`
    (`workgroups: [ceil(N/64), ceil(M/64), B]`), operands may carry `t` (last two dims stored swapped).
  - `empty_permuted`: only if Task 2's zoo still contains one after dead-code removal: zeros.

- [ ] **Step 1: failing tests:** "real nodes: gpt_tiny / gpt_tiny_adamw / transformer_zoo, every node"
  (`runRealNodes(all ops, fixture)`, count === the fixture's node count); synthetic edge cases:
  `index_put` with every index equal (Review Focus 3); layer norm on a constant row and with null weight/bias;
  softmax on `[-inf, -inf, 0, -inf]` and on huge logits (Review Focus 4); `bmm` at (B, M, K, N) = (3, 5, 7, 9) and
  (2, 65, 17, 130) with each `t` combination; `split` into unequal sizes on a middle dim; `arange` with a step;
  `pow.Scalar` with exponent 0; `bitwise_not` on bool.
- [ ] **Step 2:** run, expect "no kernel for ...".
- [ ] **Step 3:** implement.
- [ ] **Step 4:** `npm test` green.
- [ ] **Step 5:** commit.

### Task 4: Runtime version 3, lowering for transformers

**Files:** Modify `device/runtime.js`, `device/lower.js`, `device/plan.js` (only if pinning needs it),
`device/tests/{runtime,lower,plan}.test.js`, `device/tests/cases.js`, `device/bench/page.js`.

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces:
  - `loadGraph` accepts versions 2 and 3. `const` and `state` inputs keep their own buffers (pinned).
    `setWeights(map)` requires params **and** consts by `state_dict` name, and zeroes every state buffer.
    `readWeights()` returns params only. Each step copies state outputs back to state inputs like params.
  - Steps per submit: `clamp(floor(8192 / kernels per step), 1, 64)` (a 3,000-node graph must not put 64 steps of
    it in one command buffer).
  - `lower`: `clone` and `alias` are replaced by their source (unless they are graph outputs); a `bmm` operand that is
    a 3-D `permute([0, 2, 1])` becomes `{ ref, t: true }`; `clone` / `alias` are not fusion barriers.
  - `bench/page.js` fills consts with ones and counts `bmm` in the score (`2·B·M·K·N`).

- [ ] **Step 1: failing tests:** `runtime.test.js`: "gpt_tiny / gpt_tiny_adamw / transformer_zoo: probe then chunk in
  parts match M3" (the `runtimeScenario('probe+parts', ...)` pattern; `sets.weights` merged with a new `consts.wgts`);
  "state starts from zero again after setWeights" (run probe + chunk, `setWeights` again, rerun: identical losses;
  Review Focus 1); "readWeights returns no constants"; `lower.test.js`: no `clone` / `alias` nodes remain in the three
  fixtures; a `bmm` reads a permuted operand in place; `plan.test.js` fixture loop also covers the new fixtures
  **on `lower(ir)` output** (closes the deferred test gap); a unit test for the steps-per-submit rule.
- [ ] **Step 2:** run, expect failures (version 3 refused).
- [ ] **Step 3:** implement; Task 2's fixture script also writes `consts.wgts`.
- [ ] **Step 4:** `npm test` green.
- [ ] **Step 5:** commit.

### Task 5: Training runs: config, engine, data, evaluation

**Files:**
- Create: `host/models/shakespeare.py`, `host/experiments/sample.py`, `configs/nanogpt-baby-lan.toml`,
  `configs/nanogpt-char-lan.toml`, `tests/host/test_gpt_run.py`
- Modify: `host/models/__init__.py`, `host/experiments/config.py`, `host/coordinator/{engine,evaluate,sim,netdevice,verify}.py`,
  `host/experiments/{runlog,replay}.py`, `device/agent/agent.js` only if it filters the weights map, `scripts/make_bench.py`

**Interfaces:**
- Consumes: `export(..., optimizer=)`, `ExportResult.consts`, `run_chunk(..., state=)`.
- Produces:
  - Config `[train]`: `optimizer = "sgd"` (default), `"adamw"` or `"muon"`, `momentum`, `muon_weight_decay`, `beta1`, `beta2`, `eps`, `weight_decay`
    (validated; refused with `sgd`); `[rounds] target_loss = 0.0` (0 = off; stop when the eval loss is ≤ it).
  - Engine: devices are sent `{**weights, **consts}`; strategies, uploads, checkpoints and `combine` see params only;
    resuming rebuilds consts from the export. Each device's round uses one fresh state dict shared by its probe and
    chunk in the simulated device, quick and full verification, and replay.
  - `evaluate`: batches of 64 rows, `argmax(-1)`, loss averaged over rows; works for `(N, classes)` and `(N, T, vocab)`.
  - `load_shakespeare(block) -> (x, y)`: downloads `input.txt` from
    `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` into
    `data/shakespeare/` (size 1,115,394 bytes checked; the SHA-256 recorded in the file after the first verified
    download), sorted-character vocabulary (65), non-overlapping windows: `x = ids[i*block : (i+1)*block]`,
    `y` the same shifted by one; int64.
  - `MODELS`: `"nanogpt-baby"` (block 64, 4 layers, 4 heads, width 128) and `"nanogpt-char"` (block 256, 6 layers,
    6 heads, width 384), both with `lm_loss`.
  - Configs: baby: batch 12, AdamW lr 1e-3, `target_seconds` 5, `target_loss` 2.0, 2 devices; char: batch 64,
    AdamW lr 1e-3, `target_seconds` 30, `target_loss` 1.6.
  - `python -m host.experiments.sample <run dir> [--chars 500] [--seed 0]`: prints text sampled from the latest
    checkpoint (host CPU).
  - `make_bench`: models `nanogpt-baby`, `nanogpt-char` (token inputs).

- [ ] **Step 1: failing tests** in `test_gpt_run.py` (a 2-layer width-32 block-16 gpt on a fixed 2,000-character
  text, no download): `test_config_optimizer_fields`; `test_sim_run_with_adamw_lowers_the_loss` (2 simulated devices,
  6 rounds: last eval loss < first, every `verify` event ok; Review Focus 1); `test_consts_are_sent_but_not_averaged_or_checkpointed`
  (Review Focus 2); `test_resume_from_checkpoint_matches_an_uninterrupted_run`; `test_replay_matches_with_optimizer_state`;
  `test_evaluate_batches_sequences` (a test set bigger than one batch; Review Focus 5); `test_target_loss_stops_the_run`;
  `test_shakespeare_windows_do_not_overlap` (on the fixed text); `test_sample_prints_text`.
- [ ] **Step 2:** run, expect failures.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** both suites green (the device end-to-end test still passes; add one `e2e` case that trains
  `gpt_tiny_adamw` through the real server with the headless client for 2 rounds, all verifies ok).
- [ ] **Step 5:** simulated `nanogpt-baby` runs (2 devices), one with AdamW and one with Muon, to `target_loss` 2.0 or 60 rounds, whichever comes first;
  record the loss curve and a 300-character sample. If it doesn't reach 2.0, record what it reached and stop: tuning
  is a later decision.
- [ ] **Step 6:** commit.

### Task 6: Benchmark and docs

**Files:** Modify `docs/benchmarks.md`, `docs/plans.md`, `docs/assumptions.md`, `docs/issues.md`, `docs/future.md`, `CLAUDE.md`.

- [ ] **Step 1:** `make_bench nanogpt-baby 12` and `nanogpt-char 64`; `npm run bench` on the RTX 5080 for both
  (ms/step, GFLOP/s, kernels/step, memory, load time, slowest kernels); record in `docs/benchmarks.md`.
- [ ] **Step 2:** docs: `plans.md` status line and sub-project 3 notes; `assumptions.md` Decided entry "Transformers"
  (what was built, ops covered, what isn't: dropout, schedules, clipping, BatchNorm); `issues.md` (remove the Adam-state
  question; add what the benchmark shows is slow, e.g. `index_put` on big vocabularies, layer norm, load time on
  phones); `future.md` (functionalization entry moves to done; random-offset windows; optimizer state kept across
  rounds); `CLAUDE.md` phase line and the run command for `configs/nanogpt-baby-lan.toml`.
- [ ] **Step 3:** both suites green; commit.
