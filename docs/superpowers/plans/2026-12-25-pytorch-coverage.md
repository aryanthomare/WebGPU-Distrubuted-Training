# Wider PyTorch Model Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take the 62-case coverage survey from 13 to 57 passing, and train a BatchNorm ResNet across the PC and the Mac.

**Architecture:** A table of rewrites in the exporter turns unsupported operations into supported ones, so M3 and the
device run the same graph. A dozen small WGSL kernels cover what can't be rewritten. BatchNorm's running statistics are
`param` entries that no optimizer touches.

**Tech Stack:** Python 3.14, torch 2.13.0 (`make_fx`), WGSL, Node 20, pytest, headless Chrome.

**Spec:** docs/superpowers/specs/2026-12-25-pytorch-coverage-design.md

## Global Constraints
- Existing models export to the same graphs, byte for byte: every existing fixture test passes with its fixture files unchanged.
- `spec/ir.md` and `spec/protocol.md` change before the code they describe.
- No new runtime dependency; `torchvision` goes in the `dev` extra only.
- An unsupported case raises `ExportError` (exporter) or throws in the kernel generator, naming the operation.
- A kernel has at most 8 storage buffers (7 inputs and the output); shapes are baked in.
- Work in this worktree. Before any GPU, Chrome or LAN command, check that no `scripts.lan_series` or `host.serve`
  process is running on the PC; if one is, do the CPU work first and wait.
- Commit messages end with the attribution line from the session's instructions.

## Review Focus
1. One BatchNorm layer called twice in a forward pass: its statistics update twice, in order, as in PyTorch (Task 3).
2. A frozen BatchNorm (evaluation mode) inside a training model: it uses its stored statistics and never changes them (Task 3).
3. Negative and repeated indices (`x[idx]` with -1, or the same row twice): right rows, gradients add up (Task 4).
4. `F.dropout(x, p, self.training)` in a model with no `nn.Dropout` module: exports with a seed instead of failing (Task 6).
5. Pooling with `ceil_mode` where the last window hangs over the edge: only real pixels are read (Task 5).

## Files
| File | Responsibility |
|---|---|
| `host/exporter/rewrites.py` (new) | operation → supported operations; `table() -> dict` |
| `host/exporter/trace.py` | uses the table; BatchNorm statistics; constant lifting; dropout seed on demand |
| `host/exporter/to_ir.py` | `ExportResult.stats`; end-clamping for functionalized slices |
| `host/coordinator/strategy.py`, `engine.py`, `host/experiments/replay.py` | statistics are plainly averaged |
| `device/kernels/{elementwise,reduce,conv}.js` | the new kernels |
| `device/coverage.js` (new) | reads a graph, prints missing operations and refused nodes as JSON |
| `tests/host/coverage_cases.py`, `test_coverage.py` (new) | the 62 cases |
| `tests/host/test_rewrites.py`, `test_batchnorm.py` (new) | rewrites and BatchNorm against eager PyTorch |
| `host/models/zoo.py` (new) | `ops_zoo`, `image_zoo`, `sequence_zoo`: one fixture graph each for the GPU checks |

---

### Task 1: The coverage survey as a test

**Files:** Create `device/coverage.js`, `tests/host/coverage_cases.py`, `tests/host/test_coverage.py`. Modify `pyproject.toml`.

**Interfaces — Produces:**
- `node device/coverage.js <graph.json>` prints `{"missing": [op...], "refused": ["<op>: <message>"...]}`. It lowers the
  graph (`lower.js`) when nothing is missing and runs `generateNode` on every non-view node. No GPU.
- `CASES: dict[str, Case]`, `Case(model: Callable[[], nn.Module], x, y, loss, small: bool)`: `small` cases also have
  their update compared with eager PyTorch. Models are built after `torch.manual_seed(0)`.
- `UNSUPPORTED: set[str]` in `test_coverage.py`: the cases expected to fail. Later tasks only remove names.
- `eager_update(model, loss, x, y, lr) -> (dict[str, Tensor], float)` in `coverage_cases.py`: new parameters after one SGD step.

The cases, unchanged from the survey: torchvision `alexnet vgg11 vgg11_bn resnet18 resnet50 squeezenet1_1 mobilenet_v2
mobilenet_v3_small efficientnet_b0 densenet121 shufflenet_v2_x1_0 mnasnet1_0 regnet_y_400mf convnext_tiny vit_b_16 swin_t
googlenet`; Llama-style (RMSNorm, rotary, grouped heads, SwiGLU); `TransformerEncoder` post-norm and pre-norm with
dropout; RNN, LSTM, GRU; padded embedding; Conv1d, Conv3d; U-Nets with transposed, nearest and bilinear upsampling;
InstanceNorm; adaptive pooling 7→3; BatchNorm1d MLP; reflection padding; pixel shuffle; 11 activations; 10 losses;
topk mixture, graph network, noise layer, cumsum, einsum, amax/std, FFT.

- [ ] **Step 1: Write `test_coverage.py`:** one parametrized test per case. A supported case must export, validate, and
  report `missing == []` and `refused == []`; a case in `UNSUPPORTED` must fail one of these (so a newly supported case
  fails the test until its name is removed). `small` cases: loss within 1e-5 and each parameter's update within 1e-4
  relative (`||a - b|| / (||b|| + 1e-6)`), dropout and stochastic depth at 0 for this comparison only. Deep cases:
  loss only, within 1e-3. Skip without `node` or `torchvision`.
- [ ] **Step 2: Run it with `UNSUPPORTED` empty;** expect 49 failures and 13 passes. Then fill `UNSUPPORTED` with the 49.
- [ ] **Step 3: Run `python -m pytest tests/host/test_coverage.py -q -p no:logging`;** expect PASS, under a minute.
- [ ] **Step 4: Commit** `tests: PyTorch coverage survey, 13 of 62 cases`.

### Task 2: Basic maths and losses

**Files:** Create `host/exporter/rewrites.py`, `host/models/zoo.py`, `tests/host/test_rewrites.py`. Modify `trace.py`,
`to_ir.py`, `device/kernels/elementwise.js`, `device/kernels/reduce.js`, `host/coordinator/evaluate.py`,
`scripts/make_fixtures.py`, `scripts/make_kernel_cases.py`, `device/tests/cases.js`, `device/tests/kernels.test.js`.

**Interfaces — Produces:**
- `rewrites.table() -> dict[OpOverload, Callable]`: `core_aten_decompositions()` plus this project's rewrites, which win.
  A rewrite returns `NotImplemented` to leave the operation alone. View operations are registered under their `_copy`
  form too (functionalized traces use it).
- `ops_zoo(seed=0)` in `host/models/zoo.py`: input (N, 16), output (N, 10), using every kernel this task adds. Its
  fixture is `fixtures/ir/ops_zoo` with `fixtures/kernels/ops_zoo_probe`.
- `make_token_fixtures(..., data=None, loss=lm_loss)`: `data` is a function `(generator, rows) -> (x, y)`.

Rewrites: `mean.default`, `var.correction`, `linalg_vector_norm` (order 2 only), `clamp.Tensor`, `rsqrt`, `isnan` (as
`ne.Tensor(x, x)`), `lift_fresh` (identity), `empty.memory_format` (zeros), `copy` (expand and convert), `repeat`,
`constant_pad_nd` (cat with constants, negative pads as slices).
Kernels: `abs sign log reciprocal expm1 minimum maximum eq.Tensor ne.Tensor pow.Tensor_Scalar fmod.Scalar amax`.

- [ ] **Step 1: Failing tests** in `test_rewrites.py`: for each rewrite, a one-layer model's M3 step equals eager
  PyTorch's (loss 1e-6, update 1e-5). `test_existing_graphs_unchanged`: every graph in `fixtures/ir/*/graph.json` is
  exported again and equals the file. `test_mse_run_evaluates`: `evaluate` with a float `y` returns the loss and accuracy 0.0.
- [ ] **Step 2: Failing kernel tests** in `kernels.test.js` with synthetic inputs: `pow(x, 2)`, `pow(x, 3)` and
  `pow(x, -1)` for negative x; `pow(x, 0.5)` is NaN for negative x; `expm1(1e-7)` within 1e-6 relative; `sign(0) = 0`;
  `minimum`, `maximum` and `amax` keep a NaN; `eq` and `ne` compare int64 exactly and treat NaN as unequal (bit test, as
  `NAN` in `conv.js`); `fmod(-5, 3) = -2`.
- [ ] **Step 3: Run both; expect FAIL.**
- [ ] **Step 4: Implement.** Integer powers up to 4 in size by multiplication (WGSL's `pow` needs a positive base);
  `expm1` by series below 0.1, like `log1p_`. Evaluate: accuracy only when `y` is an integer tensor.
- [ ] **Step 5: Write the `ops_zoo` fixtures** and a `kernels.test.js` case like the CNN zoo's: every operation has a
  kernel and all values match M3; add `ops_zoo` to `runtime-models.test.js`'s fixture loop.
- [ ] **Step 6: Remove from `UNSUPPORTED`** the 8 losses, Llama-style, Softsign, LogSigmoid, CELU and amax/std.
- [ ] **Step 7: Run** `python -m pytest -q -p no:logging` and, in `device/`, `npm test`; expect PASS.
- [ ] **Step 8: Commit** `basic maths and losses: rewrites at export and 12 kernels`.

### Task 3: BatchNorm

**Files:** Modify `spec/ir.md`, `spec/protocol.md`, `rewrites.py`, `trace.py`, `to_ir.py`, `strategy.py`, `engine.py`,
`replay.py`, `host/models/cnn.py`, `host/models/__init__.py`. Create `tests/host/test_batchnorm.py`,
`configs/mnist-resnet-lan.toml`.

**Interfaces — Produces:**
- `Trace.stats: list[str]` and `ExportResult.stats: list[str]`: the running statistics' names, which are also in
  `Trace.params` and `ExportResult.weights`, after the trained parameters.
- `RunSetup.stats: list[str]`; `make_strategy(cfg, stats: Collection[str] = ())`; `FedOpt.stats`.
- `mnist_resnet(seed: int = 0) -> nn.Module`, `MODELS["mnist-resnet"]`.

- [ ] **Step 1: Specs.** `ir.md`: a `param` may be a running statistic (BatchNorm's mean and variance), which the graph
  updates without a gradient; adjust the exporter rule that says batchnorm is refused. `protocol.md`: weights sets and
  change sets include them; no message changes.
- [ ] **Step 2: Failing tests** in `test_batchnorm.py`, against eager PyTorch in training mode:
  - `test_step_matches_pytorch` for BatchNorm1d on (N, C) and BatchNorm2d: loss, parameters and both statistics after
    3 steps within 1e-5 (the running variance is the unbiased one);
  - `test_shared_layer_updates_twice` (Review Focus 1); `test_frozen_layer_keeps_its_statistics` (Review Focus 2): they
    are `const`, not `param`;
  - `test_momentum_none_is_refused`: `ExportError` naming `momentum`;
  - `test_optimizers_skip_statistics`: with AdamW and Muon no `state` input names a statistic;
  - `test_fedopt_averages_statistics`: under `adam` with two results, each statistic equals the sample-weighted mean
    exactly and the strategy holds no state for it;
  - `test_simulated_run_trains`: `mnist-resnet` on 2 simulated devices, 3 rounds: the test loss falls, the replay matches,
    a resume from round 2 reproduces round 3, and a float16 run of 2 rounds finishes with every variance >= 0.
  Update `test_exporter.py::test_refused_layers`: BatchNorm leaves the refused list.
- [ ] **Step 3: Run; expect FAIL.**
- [ ] **Step 4: Implement.** While tracing, replace `F.batch_norm`: in training with statistics, run the layer without
  them, then record `new = (1 - momentum) * old + momentum * batch` in a dict keyed by name (found by the identity of the
  `running_mean` tensor, starting from the latest value so a second call chains). Return the dict from the loss function
  with `grad_and_value(..., has_aux=True)`. `num_batches_tracked` is set to None on the modules during the trace and
  restored after, also on an error. The rewrite of `native_batch_norm` averages over positions first, then samples.
- [ ] **Step 5: Remove** the 9 BatchNorm cases without other blockers from `UNSUPPORTED`: resnet18, resnet50,
  mobilenet_v2, mobilenet_v3_small, shufflenet, mnasnet, regnet, BatchNorm1d MLP, and efficientnet only if its
  stochastic depth already works (else Task 6).
- [ ] **Step 6: Run the Python suite; expect PASS. Commit** `BatchNorm: running statistics travel and average with the weights`.

### Task 4: Constants inside models, and indexing

**Files:** Modify `trace.py`, `to_ir.py`, `rewrites.py`, `spec/ir.md`. Test: `tests/host/test_rewrites.py`.

**Interfaces — Produces:** a constant tensor in a traced graph becomes a `const` input named `const.<n>` in
`Trace.consts` and `ExportResult.consts`; rewrites may create constants with `rewrites.constant(fn) -> Tensor`, which
runs `fn` outside the trace.

- [ ] **Step 1: `ir.md`:** `const` also covers a tensor the model creates itself; its `state_dict` name starts with `const.`.
- [ ] **Step 2: Failing tests:** `x[idx]`, `x[:, idx]`, `x[i, j]` and `index_add`, each against eager PyTorch with
  gradients, with negative and repeated indices (Review Focus 3); the same constant used twice gives one input; a model
  with a constant exports as version 3 and M3 runs it from `{**weights, **consts}`; a boolean mask index raises
  `ExportError` naming "boolean mask"; assignment `x[idx] = v` (no accumulation) raises.
- [ ] **Step 3: Run; expect FAIL. Implement:** trace fake inputs made by `FakeTensorMode(allow_non_fake_inputs=True)`
  with `tracing_mode="real"` (the default "fake" mode refuses real constants); turn each `get_attr` node into a
  placeholder after the last constant. Rewrites for `index.Tensor`, `index_put`, `index_select`. Clamp the end of
  `slice_copy` as `slice` already is.
- [ ] **Step 4: Remove** the graph network and reflection padding from `UNSUPPORTED`, and swin_t if stochastic depth
  already works (else Task 6).
- [ ] **Step 5: Run the Python suite; expect PASS** (including `test_existing_graphs_unchanged`). **Commit**
  `constants made inside a model, and indexing with tensors`.

### Task 5: Image layers

**Files:** Modify `rewrites.py`, `device/kernels/conv.js`, `host/models/zoo.py`, the fixture scripts and device tests as
in Task 2. Test: `tests/host/test_rewrites.py`, `device/tests/kernels.test.js`.

**Interfaces — Consumes:** `rewrites.constant` (Task 4). **Produces:** `image_zoo(seed=0)`: input (N, 64) seen as
1×8×8, output (N, 10), using BatchNorm, GroupNorm, InstanceNorm, Conv1d, transposed convolution (stride 2, output padding
1, groups 2, with bias), nearest and bilinear upsampling, adaptive pooling to 3, max and average pooling with
`ceil_mode`, reflection padding, and a `cat` of 9.

- [ ] **Step 1: Failing tests** against eager PyTorch with gradients: adaptive pooling 7→3, 8→2 and 2→7; nearest and
  bilinear by size and by scale factor, `align_corners` both ways; transposed convolution with stride, padding, output
  padding, dilation and groups; Conv1d and ConvTranspose1d; GroupNorm with and without affine; `cat` of 7 (unchanged, one
  node), 8 and 50.
- [ ] **Step 2: Failing kernel test:** max and average pooling with `ceil_mode`, 7×7 input, kernel 3, stride 2, padding 0
  and 1, forward and backward, equal to values recorded from torch (Review Focus 5).
- [ ] **Step 3: Run; expect FAIL. Implement.** Pooling: drop the `ceil_mode` refusals; the output shape already comes from
  the graph and windows are clipped to the input.
- [ ] **Step 4: Write the `image_zoo` fixtures** and its GPU and runtime tests as in Task 2.
- [ ] **Step 5: Remove from `UNSUPPORTED`** alexnet, vgg11, vgg11_bn, squeezenet, googlenet, densenet, the 3 U-Nets,
  InstanceNorm, adaptive pooling and Conv1d.
- [ ] **Step 6: Run both suites; expect PASS. Commit** `image layers: pooling, upsampling, transposed and 1D convolution, group norm`.

### Task 6: Sequence models and dropout everywhere

**Files:** Modify `trace.py`, `rewrites.py`, `spec/ir.md`, `host/models/zoo.py`, the fixture scripts and device tests.
Test: `tests/host/test_dropout.py`, `tests/host/test_rewrites.py`.

**Interfaces — Produces:** `sequence_zoo(seed=0)`: tokens (N, 16), output (N, 16, 65), using RNN, LSTM, GRU, a padded
embedding, a Llama-style block and a `TransformerEncoderLayer` with dropout 0.1. The seed is an input whenever the
traced model asked for a mask.

- [ ] **Step 1: `ir.md`:** the mask operation also serves stochastic depth; the rate that runs is rounded to 1/256, and
  below 1/512 nothing is dropped.
- [ ] **Step 2: Failing tests:** RNN, LSTM (2 layers) and GRU against eager PyTorch; a padded embedding's padding row gets
  no gradient; `F.dropout` in a model without `nn.Dropout` exports as version 4 with a seed (Review Focus 4);
  attention dropout in `F.scaled_dot_product_attention` puts one mask on the attention weights; torchvision's
  `StochasticDepth("row")` gives masks of shape [N, 1, 1, 1] and kept rows are scaled by 1 / (1 − t/256); a model without
  dropout has no seed; `torch.randn_like` still raises `ExportError` with "random".
- [ ] **Step 3: Run; expect FAIL. Implement:** trace once without a seed; if a mask is asked for, trace again with it.
  Turn off MKL-DNN while tracing (`torch.backends.mkldnn.flags(enabled=False)`), which keeps LSTM as plain operations.
- [ ] **Step 4: Write the `sequence_zoo` fixtures** and its GPU and runtime tests as in Task 2.
- [ ] **Step 5: `UNSUPPORTED` is now exactly** Conv3d, the topk mixture, the noise layer, cumsum and FFT: 57 of 62 pass.
- [ ] **Step 6: Run both suites; expect PASS. Commit** `sequence models, attention dropout and stochastic depth`.

### Task 7: Real devices

**Files:** Modify `device/e2e/e2e.test.js`, `docs/benchmarks.md`.

- [ ] **Step 1: End-to-end test:** `mnist-resnet` for 2 rounds with a headless Chrome client; the join check passes and
  the uploaded weights include `running_var`. Run `npm run test:all` in `device/`; expect PASS.
- [ ] **Step 2: Benchmark** `mnist-resnet` and the three zoo graphs on the RTX, then the Mac: ms per step and time by
  operation. If BatchNorm's sums take over 20% of a ResNet step, note it in docs/issues.md; don't tune here.
- [ ] **Step 3: LAN run,** PC + Mac, `configs/mnist-resnet-lan.toml` to its target of 98.5% or 60 rounds, checks passing
  on both. Run the three zoo graphs' M3 checks on the Mac (a bench `call` job), and on the iPhone if the user has it open;
  otherwise report the iPhone as not checked.
- [ ] **Step 4: Write up** in docs/benchmarks.md. **Commit** `mnist-resnet on the PC and the Mac`.

### Task 8: Docs

- [ ] **Step 1:** `docs/plans.md` (status checklist; "What each model family needs"), `docs/assumptions.md` (Decided: the
  design approved 2026-12-25, statistics averaged with the weights; Assumed: rewrite choices, float targets' accuracy of
  0), `docs/issues.md` (float noise in deep BatchNorm networks; direct convolutions; phone buffer limits), `docs/future.md`
  (BatchNorm entry built; new entries for the 5 unsupported cases and Hugging Face models), `CLAUDE.md` (one paragraph;
  no addresses or host names).
- [ ] **Step 2:** Run both suites once more. **Commit** `docs: wider PyTorch coverage`.
