# Wider operation coverage: design

**Why:** the 62-case survey (2026-12-25) covers whole models. A sweep of 265 single layers, functions and losses found 126
that train and 137 that don't (2 more have no derivative in PyTorch itself). The aim is that an ordinary PyTorch model
rarely meets a missing operation.

**Approved:** 2026-12-26, with the two wording changes to `spec/ir.md` below.

## Goals
- 3D convolution and pooling, sorting and top-k, running sums, noise inside a model, Fourier transforms, assignment through
  an index, frozen parameters, and the long tail of maths, reductions, resampling and losses in the sweep.
- Every operation is checked on M3 against ordinary PyTorch and on the RTX 5080 and the Mac M4 against M3.

**Not goals:** complex-valued weights, `x[mask]` read as a list of unknown length, several inputs or targets, Hugging Face
models, float64. **Must not happen:** an existing model's graph changes, or a graph runs with a silently wrong result.

## Approaches
| | Trade-off |
|---|---|
| A kernel for every missing operation | About 90 operations, half of them backwards, each with its own shader to test on every GPU |
| Rewrites only (the design first shown) | No shaders, but sorting and running sums as n x n comparisons take n² memory per row |
| **Rewrites first, a few general kernels (chosen)** | Four new kernel shapes (running scan, sort, scatter, arg-reduce) and one-line maths serve many operations; the rest are rewrites into kernels that exist |

Changed from the design first shown: `cumsum`, `cumprod`, `cummax` and sorting use the scan and sort kernels, not n x n
matrices, so they have no length limit and need no memory beyond their output.

## How each family works
- **Maths.** WGSL's own `floor`, `ceil`, `trunc`, `round` (ties to even, as torch) are exact. Its `atan` may be off by 4,096
  ULP and `sinh`, `asinh`, `atanh` cancel near 0 (WGSL, "Accuracy of concrete floating point built-in functions"), so `atan`
  is a polynomial and the others are written with `atan`, `expm1` and `log1p` at export.
- **Scan kernel:** one thread per row, one pass. `cumsum`, `cumprod`, `logcumsumexp`, `cummax` / `cummin` (indices).
- **Sort kernel:** one workgroup per row sorts the row's positions in the output buffer (a merge network that takes any
  length), equal values in their original order, NaN last. Values are then gathered. `topk`, `kthvalue`, `median`,
  `quantile` read the sorted row. PyTorch leaves the order of equal values open for `topk`; here the lowest position wins.
- **Scatter kernel:** `scatter`, `scatter_add`, `scatter_reduce`: one thread per output element reads the entries aimed at it.
- **Assignment** (`x[i] = v`): `index_put` without accumulation; the last of repeated indices wins (PyTorch leaves it open).
  `x[mask] = value` becomes `where`; a mask with a list of values has no fixed size and is refused.
- **Volumes:** the depth windows of a 3D convolution become channels of one 2D convolution. Average pooling, resizing and
  padding gradients are one constant matrix per dim; maximum pooling gathers each window and takes its arg-max.
- **Noise:** built from the existing dropout-mask op, so it is the same bits on every device: 16 fair bits make a whole
  number u in 0..65535; uniform is (u + 0.5) / 65536 and normal is a table of 65,536 normal quantiles (largest 4.32).
- **Fourier transforms:** a pair of real tensors stands in for a complex one while tracing; a transform is a multiplication
  by constant cosine and sine matrices (cost n² per row).
- **Functions replaced while tracing** (as attention already is), where PyTorch's own version reads values, updates in place
  or is one fused operation: `grid_sample`, `cdist`, `embedding_bag`, `one_hot`, `ctc_loss`, `gaussian_nll_loss`, `checkpoint`.
- **Frozen parameters** are `const` inputs: sent with the weights, never trained, averaged or put in a checkpoint's update.

## Spec changes (`spec/ir.md`, wording only)
1. A `const` input may be a frozen parameter (`requires_grad=False`), not only a buffer.
2. "No random ops" becomes: no random ops except those built from `wgdt.dropout_mask.default`.
New operations are new names in `ops`, so neither the graph version nor the protocol changes.

## Testing
One table of cases (`host/models/op_cases.py`) serves both sides. In Python each case is exported, given a kernel for every
node, and one step on M3 is compared with ordinary PyTorch. For the GPU, each family's cases are combined into one model
whose recorded step is a fixture, and every node is compared with M3 on the RTX 5080 (browser tests) and the Mac M4. Then a
small VAE (noise, 3D or 2D convolutions) and a mixture-of-experts model (top-k) train on the PC and the Mac together.
