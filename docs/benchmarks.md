# Benchmarks

Speed of the device's training path, one row per change. Run in `device/`: `npm run bench -- --graph <file>`
(make the graph first: `python -m scripts.make_bench bench_mlp 16384`). Design and target:
[the performance spec](superpowers/specs/2026-11-10-performance-design.md). Target: ≥ 400 GFLOP/s on the Apple M4
for `bench_mlp` at 16,384 rows.

Score = matmul operations (2·M·K·N per `mm` / `addmm`) per second of one whole training step.
`bench_mlp` at R rows is R/16,384 × 215 GFLOP per step.

## bench_mlp

| Date | Device | Change | Rows | ms/step | GFLOP/s | Kernels/step | GPU memory |
|---|---|---|---|---|---|---|---|
| 2026-11-10 | RTX 5080 | baseline (direct kernels, 1-D dispatch; 16,384 rows don't fit) | 2,048 | 15.75 | 1,707 | 127 | one buffer per value |
