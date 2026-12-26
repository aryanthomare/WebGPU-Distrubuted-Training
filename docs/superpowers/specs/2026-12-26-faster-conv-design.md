# Faster convolutions: design

**Why:** convolution backward takes 77-81% of the kernel time of `mnist-resnet`, `mnist-vae` and the Conv3d step (docs/benchmarks.md).
Its kernels run one thread per output value, each reading the GPU's memory for every product. Prototypes on the RTX 5080 and the
Mac M4 (ms per call, 2026-12-26, single runs; all within 1e-4 of today's kernels):

| Layer | Part | RTX | Mac |
|---|---|---|---|
| 64 -> 64 channels, 56 px | forward | 1.76 -> 0.37 | 11.9 -> 2.2 |
| | input gradient | 1.83 -> 0.30 | 12.2 -> 2.2 |
| | weight gradient | 3.20 -> 0.31 | 18.0 -> 2.4 |
| 16 -> 16, 28 px | weight gradient | 1.38 -> 0.10 | 1.86 -> 0.43 |
| 1 -> 16, 28 px (a first layer) | weight gradient | 0.88 -> 0.015 | 1.73 -> 0.04 |
| Depthwise, 128 channels | weight gradient | 0.65 -> 0.03 | 1.11 -> 0.17 |
| Stride 2, 128 -> 128, 28 px | input gradient | 3.70 -> 0.21 | 33.6 -> 1.2 |

**Approved:** 2026-12-26 (design shown in the session, then "yes, write the plan and build it").

## Approaches
| | Trade-off |
|---|---|
| Image windows built in memory, then a matmul (im2col) | Reuses the matmul as it is; about 9x the image's memory for a 3x3 kernel. Not prototyped |
| **The matmul kernels, their tiles loaded straight from the image (chosen)** | No extra memory; each load works out its pixel |
| Only cut the direct kernels into blocks | Fine with few channels, no gain with many (3.20 -> 1.86 above) |

## Design
A convolution is a matrix multiply per group: channels by positions. A device chooses all of this when it loads a graph.
- **At least 16 rows** (output channels per group for the forward pass and the weight gradient, input channels per group for the input
  gradient) and 32 values on the kernel's side: tiled matmuls, for each of the three parts on its own. The weight gradient has few outputs and a long
  sum, so it runs as S partial matmuls and a sum: `S = min(ceil(256 / tiles), floor(K / 128), 64)`, K = samples x output positions.
- **Fewer:** today's direct kernels, faster there (depthwise layers, a first layer's input side). Their weight gradient runs as partial
  results over up to 128 blocks of the samples' rows, and a sum.
- **Stride 2 and up**, input gradient: pixels are grouped by their position within the stride (`h mod SH`, `w mod SW`), one matmul each, with
  only the kernel values that reach such a pixel. With dilation too. Transposed convolutions use the same kernel.
- **`tiled` or `reg8`:** nodes with a convolution that runs as matmuls join the per-device choice (`autotune.js`).
- **Bias gradient:** the blocked `sum`.

**Not changed:** the graph format, the protocol, the exporter, M3, fixtures, pooling. Runs stay repeatable bit for bit.

**Known difference:** a pixel in the padding counts as 0 x weight, where the direct kernel skips it. Same result unless a
weight is infinite or NaN.

## Testing
Every convolution in the fixtures, and a grid of stride, padding, dilation, group and size cases against a float64 loop in JS, with both
matmul kernels, on both machines. Step times before and after: `mnist-resnet`, `mnist-vae`, LeNet-5, Conv3d, and `nanogpt-baby`, which
must not get slower.
