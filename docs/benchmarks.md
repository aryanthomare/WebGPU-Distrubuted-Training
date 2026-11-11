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
| 2026-11-10 | RTX 5080 | 2-D dispatch + buffer reuse (full size now runs) | 16,384 | 118.9 | 1,808 | 127 | 810 MB planned of 3,228 MB |
| 2026-11-10 | RTX 5080 | same | 2,048 | 15.90 | 1,691 | 127 | 127 MB of 465 MB |
| 2026-11-10 | RTX 5080 | tiled matmul; transposes read in place; dead nodes dropped | 16,384 | 37.52 | 5,731 | 103 | 810 MB of 2,950 MB |
| 2026-11-10 | RTX 5080 | element-wise chains fused into one kernel | 16,384 | 31.57 | 6,811 | 65 | 616 MB of 1,012 MB |
| 2026-11-10 | RTX 5080 | same | 8,192 | 18.63 | 5,773 | 65 | |
| 2026-11-10 | RTX 5080 | same | 4,096 | 10.25 | 5,245 | 65 | |

| 2026-11-10 | Apple M4 (Mac) | all of the above | 16,384 | 193.13 | **1,114** | 65 | 616 MB of 1,012 MB |
| 2026-11-10 | iPhone (iOS 26.5, Chrome; `device/bench/index.html`) | all of the above | 16,384 | 1,404.75 | 153 | 65 | 616 MB of 1,012 MB (fits) |

The RTX 5080 went from 1,808 to 6,811 GFLOP/s (3.8x) at full size. **The Apple M4 reached 1,114 GFLOP/s, 2.8x the
400 GFLOP/s target** (about a quarter of its ~4.3 TFLOP/s fp32 peak). On the M4 the 11 big matmuls take 14-17 ms
each, about 1.2 TFLOP/s per kernel, and are 89% of the step; tuning the tile for Apple GPUs is the next lever there.
The iPhone fits the full-size step (616 MB) and runs it at 153 GFLOP/s, about 1/7 of the M4: 11 matmuls at
113-129 ms each. Devices without Node (phones) use the page `https://<host>:8443/device/bench/index.html?graph=<file>`.
If headless Chrome reports a fallback adapter on a device, set `WGDT_HEADED=1`.

## Batch size (RTX 5080, 2026-11-10)

Images per second of GPU time, from `npm run bench -- --graph <model>_b<batch>.json --no-kernels --steps 256`:

| Model | Batch 8 | Batch 32 | Batch 64 | Batch 256 |
|---|---|---|---|---|
| LeNet-5 | 13,800 (0.58 ms/step) | 18,800 (1.70) | 19,800 (3.24) | 19,000 (13.48) |
| MNIST MLP | 50,000 (0.16 ms/step) | 145,000 (0.22) | 237,000 (0.27) | 492,000 (0.52) |

LeNet-5 gains little because its time is in the direct convolution kernels (arithmetic, not per-kernel overhead);
fusing took it from 97 to 71 kernels per step but only 0.61 to 0.58 ms. The MLP's matmuls gain a lot.

Rows to reach the target accuracy, two simulated devices, about 9,700 rows per device per round at every batch size:

| Model (target) | Batch 8, lr 0.1 | Batch 32, lr 0.2 | Batch 32, lr 0.4 | Batch 64, lr 0.4 | Batch 64, lr 0.8 |
|---|---|---|---|---|---|
| LeNet-5 (98%) | 151,936 (8 rounds) | 151,552 (8) | **132,608 (7)** | 170,496 (9) | diverged |
| MNIST MLP (97%) | **113,952 (6 rounds)** | 208,384 (11) | 151,552 (8) | 208,384 (11) | not run |

Decision: `configs/lenet5-lan.toml` moves to batch 32, lr 0.4 (fewer rows and faster per row). `configs/mnist-lan.toml`
stays at batch 8: batch 32 needs a third more rows, and that model's LAN rounds were limited by downloads, not the GPU.

## nanoGPT (RTX 5080, 2026-11-10)

Graphs as their LAN configs train them (AdamW in the graph): `python -m scripts.make_bench nanogpt-baby 12` and
`nanogpt-char 64`, then `npm run bench -- --graph <file>`. Score counts `mm`/`addmm`/`bmm` operations.

| Model | Batch × context | Weights | ms/step | GFLOP/s | GFLOP/step | Kernels/step | GPU memory | Load |
|---|---|---|---|---|---|---|---|---|
| `nanogpt-baby` (4 layers, 128 wide) | 12 × 64 | ~0.8M | 4.59 | 864 | 3.96 | 655 | 58 MB | 2.2 s |
| `nanogpt-char` (6 layers, 384 wide) | 64 × 256 | ~10.7M | 188.88 | 6,153 | 1,162 | 939 | 4,097 MB | 2.2 s |

`nanogpt-char` runs at the MLP benchmark's speed: its time is in big matmuls, plus the 6 attention softmaxes
(64 × 6 heads × 256 rows of 256), the slowest kernels at ~4.1 ms each (one thread per row; ~13% of the step).
`nanogpt-baby` is too small to fill the GPU: 655 kernels for 4 GFLOP, so per-kernel cost dominates.
At 4.1 GB, `nanogpt-char` at batch 64 won't fit phones (the iPhone handled 616 MB); a smaller batch per device
would (future.md, "Variable batch size per device").

### Simulated training (M3 on the host CPU, 2 devices, ~100 steps per device per round)

`configs/nanogpt-baby-lan.toml` settings (batch 12, lr 1e-3, beta2 0.99, weight decay 0.1) with timing override, to
`target_loss` 2.0. All quick, join and periodic checks passed.

| Optimizer | Rounds | Device steps | Test loss per round |
|---|---|---|---|
| AdamW | 11 | 2,134 | 2.563, 2.462, 2.394, 2.342, 2.266, 2.199, 2.136, 2.082, 2.040, 2.001, **1.960** |
| Muon (+ AdamW for the rest) | **7** | **1,358** | 2.497, 2.379, 2.298, 2.214, 2.110, 2.018, **1.924** |

Muon reached the target in 36% fewer steps. 300 characters sampled from the Muon run (seed 0):

```
Thy forks it whonlter?
HEN meardy youd I tleteent comue you fray
Thre hath good beielssseans, in
Welathou por it permances is riforr non my fattere
Lun you for if Iis hith and to I nose weer
Rink. So I fend, ithis wilk moon not say,
in come dengeom with binked thou, mightinkbony;
Marst git sto my ha
```

## Async vs sync, simulated (2026-11-10)

`python -m host.experiments.compare <config> --profile lan|lan-stalls`: simulated devices that train with M3 and
wait their simulated time on a virtual clock, so "seconds" is the simulated time from the start to the target
(docs/superpowers/specs/2026-11-10-async-design.md). Profile `lan`: RTX 5080 (1x), Apple M4 (6.1x slower per
sample), an Intel PC (10x, **assumed**), iPhone (44.5x), from the `bench_mlp` scores; fixed cost 0.2 s per phase
(0.5 s on the iPhone). `lan-stalls`: the iPhone also stalls before 1 job in 10 for 3 x `target_seconds` (a paused
app; past the deadline, so a drop). Async K = the `buffer`; K = 4 is the device count.

**LeNet-5** (`configs/lenet5-lan.toml`: batch 32, lr 0.4, 2 s jobs, target 98%):

| Profile | Sync | Async K=1 | Async K=2 | Async K=4 |
|---|---|---|---|---|
| `lan` | 11.6 s (6 rounds, 123k rows) | not reached in 60 versions (28.7 s, 507k rows, 96.5%) | 10.9 s (12, 161k) | **8.9 s** (5, 123k) |
| `lan-stalls` | 21.1 s (8 rounds, 199k rows) | 19.2 s (37, 343k) | 13.8 s (12, 161k) | **8.9 s** (5, 123k) |

**Baby GPT** (`configs/nanogpt-baby-lan.toml`: AdamW, batch 12, 5 s jobs, target test loss 2.0):

| Profile | Sync | Async K=1 | Async K=2 | Async K=4 |
|---|---|---|---|---|
| `lan` | **16.9 s** (4 rounds, 35k rows) | 33.7 s (27, 95k) | 31.3 s (13, 93k) | 34.3 s (7, 95k) |
| `lan-stalls` | **16.9 s** (4 rounds, 35k rows) | 34.7 s (25, 92k) | 34.7 s (12, 80k) | 34.7 s (6, 80k) |

What it shows:
- **LeNet-5 (SGD): async with K = the device count wins**, 1.3x on `lan` and 2.4x with iPhone stalls (sync waits
  for the stalled iPhone until its deadline every time; async carries on). Staleness was 0 or 1 (weights 1 or 0.71).
- **K = 1 (FedAsync) is the worst everywhere**: nearly every update is 3 versions stale (weight 0.5), as FedBuff
  reports.
- **Baby GPT (AdamW): sync wins, 2x, and needs a third of the rows.** Async K=4 had the same staleness pattern as
  LeNet-5 (64% of updates 1 version stale) but each AdamW job moves every weight by about `lr` per step, so a
  stale job's change conflicts with the changes applied since it started far more than an SGD job's does; the
  async Local-SGD paper (Liu et al. 2024) reports the same sensitivity. Stalls don't change sync's time here: no
  stall happened before sync reached the target in 4 rounds.
- Sync's rounds train fewer rows than async's jobs early on (first chunks are half size and grow under the cap),
  and still learn more per row on the GPT.
- Async's next levers for AdamW (not built): a staleness function that drops or shrinks stale jobs harder, K above
  the device count, a server optimizer step per buffer (`fedopt`), shorter jobs. LAN runs next.
