# Split-K for weight gradients (design, approved 2026-11-11)

## Problem
Matmuls are 57-70% of a Baby GPT step on every device (docs/benchmarks.md, "Time by op"). Measured per shape
(`tiled`, Baby GPT b12 and `nanogpt-char` b64), speed follows the number of 64x64 output tiles, one workgroup each:

| Output tiles | RTX 5080 GFLOP/s | Mac M4 GFLOP/s |
|---|---|---|
| 4 | 230-421 | 162-293 |
| 12-16 | 1,260-1,720 | 760-990 |
| 24 | 2,200-2,900 | 870-1,030 |
| 72-96 | 5,800-6,200 | 1,110-1,190 |
| 1,536+ | 14,000-16,500 | 1,450-1,480 |

The slow shapes are weight gradients: small outputs (128x128 to 1,536x384) summed over every token (K = 768 at Baby
GPT b12, 16,384 for `nanogpt-char`): 51% of Baby GPT's matmul time and 43% of `nanogpt-char`'s on the RTX.

## Design
- Split K into S chunks: S workgroups per output tile each compute one chunk's partial result, and the existing `sum`
  kernel adds the S partials.
- `lower.js` rewrites a qualifying `mm` / `bmm` into a partial matmul node (output `[S, (B,) M, N]`) followed by
  `aten.sum.dim_IntList` over dim 0, which keeps the original value name. Graph outputs and buffer planning see the
  same values as before; the runtime registers the new partial value's size.
- Both matmul kernels (`tiled`, `reg8`) cover a K range, workgroup z = (batch, split), so `auto` still chooses the
  kernel per device.
- Rule: `mm` / `bmm` with fewer than 256 output tiles and K >= 256; S = min(ceil(256 / tiles), floor(K / 128), 16);
  split when S >= 2. `addmm` (bias) never splits.
- Option `splitK: false` turns it off (like `fuse`, `views`).
- Cost: the partials are written and read once (S x M x N floats). If a device is slower with it, make it an `auto`
  candidate instead of a fixed rule (a new design).
- Summing K in chunks changes rounding within the existing M3 checks.

## Expected
RTX: Baby GPT b12 step ~25% faster (gradients ~0.95 -> ~0.25 ms), `nanogpt-char` ~12%. Mac ~5%. iPhone ~0-3%.
