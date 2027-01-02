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

## Network (2026-11-11)

Lossless only: the data and the weights are bit-identical (docs/superpowers/specs/2026-11-10-network-design.md).
Bytes for one job, `python -m scripts.measure_network <model> <batch> <steps>`; "before" is gzip when it saves 10%
(protocol 2), "after" is byte-shuffled float tensors plus zstd (protocol 3, a browser that accepts zstd).

| Model, job | Transfer | Raw | Before | After |
|---|---|---|---|---|
| `nanogpt-baby`, batch 12, 200 steps | weights down | 3.29 MB | 3.29 MB | 2.78 MB (84.5%) |
| | chunk down | 1.23 MB | 0.54 MB | 0.13 MB (23.9%) |
| | weights up | 3.22 MB | 3.22 MB | 3.22 MB |
| | **job total** | | **7.05 MB** | **6.13 MB (87%)**; 3.35 MB (48%) when the weights are cached |
| `nanogpt-char`, batch 64, 54 steps | weights down | 44.6 MB | 44.6 MB | 36.8 MB (82.5%) |
| | chunk down | 7.14 MB | 3.06 MB | 0.72 MB (23.5%) |
| | weights up | 43.0 MB | 43.0 MB | 43.0 MB |
| | **job total** | | **90.6 MB** | **80.5 MB (89%)**; 43.7 MB (48%) when the weights are cached |

Async runs with network clients on this PC (spiral model; what matters is the device count and `buffer`):

| Run | Jobs | Data prefetched before the job | Weight downloads skipped by the cache |
|---|---|---|---|
| 3 Python clients, buffer 1 | 24 | 21 (88%) | 0 |
| 3 Python clients, buffer 2 | 50 | 47 (94%) | 1 |
| 3 Python clients, buffer 3 | 74 | 71 (96%) | 2 |
| 2 Chrome clients (e2e), buffer 2 | 11 | 10 prefetches sent | 2 |

What it shows:
- **Data downloads are 4.2x smaller and almost always off the critical path**: 88-96% of jobs had their probe batch
  and first chunk part downloaded while the previous job trained (the misses are each device's first job).
- **Weights are where the bytes are and they barely shrink**: 82-85% of raw with shuffle + zstd (AdamW touches every
  mantissa bit; XOR against the previous copy doesn't help). Uploads are unchanged.
- **The weights cache rarely hits at our settings.** With same-length jobs and `buffer` ≤ the device count, an
  update is applied during nearly every job, so a device's next job starts from weights it doesn't have: 0-2 hits
  per run, all in the first cycle. It hits when a device finishes two jobs between updates (`buffer` above the
  device count, or a much faster device) and when a dropped job is retried. Then the job moves 48% of the bytes.
- So per job the saving today is ~12% of the bytes, plus the data download no longer delaying the job's start. The
  weights download (37 MB for `nanogpt-char`) is what a job still waits for.
- LAN timing: see "LAN: sync vs async, with the network measures" below.

## LAN: sync vs async, with the network measures (2026-11-11)

Devices: Windows (RTX 5080, also the host), Mac (M4), iPhone, over Wi-Fi. Protocol 3; every device's browser asked for
zstd (chunks arrived at the zstd ratio: MNIST 0.173 of raw vs 0.235 with gzip; tokens 0.105). Times are from the first
round or job to the first evaluation at the target. One run each, so differences under ~20% are within noise.

| Run | Devices | To target | Steps to it | Wait, job start -> probe result | Prefetched | Cache hits |
|---|---|---|---|---|---|---|
| LeNet-5 sync (98%) | Win, Mac, iPhone from round 3 | 19.0 s | 4 rounds | 0.17-0.22 s (median probe) | - | - |
| LeNet-5 async, buffer 4 (98%) | Win, iPhone | 20.1 s | 5 versions | 0.01-0.05 s | 20/22 | 12/22 |
| Baby GPT sync (loss 2.0) | Win, Mac, iPhone | **15.0 s** | 2 rounds | 1.1-2.3 s (median probe; includes the first compile) | - | - |
| Baby GPT async, buffer 4 (loss 2.0) | Win, Mac, iPhone | 23.5 s | 4 versions | 0.2-0.4 s | 16/19 | 6/19 |

What it shows:
- **Sync stays ahead for Baby GPT (AdamW)**: 1.57x faster to the target here (simulation predicted 2x). Async ended
  with a lower loss (1.785 vs 1.921) because results kept arriving after the target was crossed.
- **LeNet-5 is too quick to separate the modes** (both ~20 s), and the device sets differed (the Mac missed the async run).
- **Prefetch works on the LAN**: every job but each device's first had its data before it started, and a job's wait
  before its probe result fell to 0.01-0.4 s (mostly the weights download when the cache misses).
- **The weights cache hits when `buffer` > the device count** (buffer 4): 12/22 jobs with 2 devices, 6/19 with 3.
- **Staleness stayed low**: LeNet-5 17 fresh / 3 one version old; Baby GPT 10 / 6.
- **Verification**: every quick check (54) and full check on join (11) passed; worst full-check error 6.9e-4 (limit 0.05).
- Drops: the Mac missed the round-1 deadline once (LeNet-5 sync) and the iPhone one job deadline (LeNet-5 async); the
  samples went back to the pool and both kept training.
- Baby GPT reaches loss 2.0 in 2 rounds with 3 devices, so a lower `target_loss` is needed for a longer comparison.
- The host's byte counts are exact: in tests, each client's downloaded bytes equal the sum of its `sent` events'
  `wire_bytes`, with cache hits and prefetches.

## LAN series: Baby GPT, sync vs async, 3 minutes per run (2026-11-11)

`python -m scripts.lan_series configs/nanogpt-baby-lan.toml --variants sync async:3 async:4 --repeat 2 --seconds 180`:
Windows (RTX 5080) + Mac (M4) + iPhone, connected once; six runs in the order sync, async buffer 3, async buffer 4,
twice. Each trains 180 s from its first round/job, then stops after its round. Per-run table:
`runs/series-20261111-114139.md`. The second sync run lost ~100 s to the iPhone disconnecting (from ~57 s), so it
counts only up to 55 s below.

Test loss at fixed times and time to a loss (mean of the runs; sync after 55 s is one run):

| Mode | 30 s | 60 s | 90 s | 120 s | 180 s | to 1.6 | to 1.5 | to 1.45 | to 1.4 |
|---|---|---|---|---|---|---|---|---|---|
| sync | **1.570** | **1.431** | 1.401 | 1.386 | 1.375 | **24 s** | **37 s** | **51 s** | **93 s** |
| async, buffer 3 | 1.692 | 1.467 | 1.411 | 1.391 | 1.387 | 36 s | 46 s | 68 s | 109 s |
| async, buffer 4 | 1.647 | 1.459 | 1.423 | 1.387 | 1.369 | 34 s | 47 s | 65 s | 97 s |

Per 180 s run (full runs):

| Mode | Samples trained | Down MB | Up MB | Probe wait (median) | Prefetched | Cache hits | Staleness 0 / 1 |
|---|---|---|---|---|---|---|---|
| sync | 648k | 262 | 261 | 0.27 s | - | - | - |
| async, buffer 3 | 870k / 907k | 340 / 342 | 345 / 345 | 0.24 / 0.18 s | 104/107, 104/107 | 2, 2 | 37/70, 39/68 |
| async, buffer 4 | 909k / 924k | 276 / 274 | 351 / 348 | 0.12 / 0.12 s | 106/109, 105/108 | 28, 28 | 57/52, 56/52 |

What it shows:
- **Sync is ahead for the first minute**: 1.25x faster to loss 1.5, 1.3x to 1.45. That matches the simulation's
  direction for AdamW, smaller than its 2x.
- **After ~2 minutes the modes are indistinguishable**: all three sit at 1.37-1.39, closer than two runs of the same
  mode (async buffer 3 differed by 0.08 at 30 s between its runs). This model plateaus here at lr 1e-3.
- **Async trains ~37% more samples in the same time** (no device waits for the slowest), but they don't buy a lower
  loss: with buffer 3, 65% of results were one version old when applied.
- **Buffer 4 (above the device count) vs 3**: about equal on loss, 20% less downloaded per run thanks to the weights
  cache (28 hits vs 2) and half the wait before a probe (0.12 s vs ~0.2 s).
- **Prefetch**: every job but each device's first had its data before it started.
- **Verification**: 579 of 580 checks passed (all quick checks, 37 of 38 full checks). One periodic full check failed:
  Windows, async buffer 3, job 30 (1,563 steps), error 0.40 against a limit of 0.05, while the other long Windows jobs
  checked at 1.5e-4 to 5e-4. See docs/issues.md ("One failed full check on the LAN").

## Phones: where the time goes, and zero-copy views (2026-11-11)

iPhone (iOS 26.5, Chrome) against the RTX 5080, Baby GPT steps from the bench page (`?graph=nanogpt-baby_b<B>.json`).

Bigger batches don't help the phone: its step time grows in proportion to the batch, so its samples per second are
flat (~244/s), while the RTX is held back by per-kernel overhead at batch 12 and gains 2.1x by batch 192.

| Batch | iPhone ms/step | iPhone samples/s | RTX ms/step | RTX samples/s |
|---|---|---|---|---|
| 12 | 49.3 | 244 | 3.94 | 3,046 |
| 24 | 98.4 | 244 | 5.75 | 4,174 |
| 48 | 192.7 | 249 | 9.18 | 5,229 |
| 96 | 381.8 | 251 | 16.33 | 5,879 |
| 192 | 792.9 | 242 | 30.49 | 6,297 |

On the phone, matrix multiplies are 49% (batch 12) to 60% (batch 96) of kernel time, and every one of them runs at
~90-160 GFLOP/s whatever the shape or operand layout (`device/bench/mm.html` on the `spike/mobile-matmul` branch):
- not too few workgroups: 32x32 tiles (4x the workgroups) were slightly slower;
- not scattered reads of transposed operands: all four plain/transposed combinations ran the same;
- an unrolled kernel was 20-40% slower; an 8x8-per-thread kernel with vec4 reads of workgroup memory (`reg8`) was
  +33-36% on the large shapes (221 GFLOP/s forward at batch 96) but no faster at Baby GPT's batch 12, and on the RTX
  it is +18% forward and -40% on weight gradients. The best kernel depends on the shape and the device.

Zero-copy `view` / `squeeze` / `unsqueeze` (graph values are packed, so these share their source's buffer):

| Baby GPT | Kernels/step | RTX b12 | RTX b48 | RTX b96 | iPhone b12 | iPhone b96 |
|---|---|---|---|---|---|---|
| copies | 655 | 3.94 ms | 9.18 ms | 16.33 ms | 49.3-49.8 ms | 381.8-407.8 ms |
| zero-copy views | 498 | 3.66 ms | 8.35 ms | 14.69 ms | 46.9 ms | 363.5 ms |

About 5-10% on both. A phone is still ~7x slower than an M4 per sample; kernel work buys 10-35% at most, so for
phones the bigger lever is how their results are combined (docs/issues.md, "Slow devices in sync rounds").

## Matmul kernel chosen per device (2026-11-11)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

Two matmul kernels (`device/kernels/matrix.js`): `tiled` (16x16 threads, 4x4 outputs each) and `reg8` (8x8 threads,
8x8 outputs each, vec4 reads of workgroup memory; its inner block a loop, not unrolled: unrolled it compiled ~2.5x
slower on Windows). With `matmul: 'auto'` (the default) the runtime times whole steps with each when a graph loads
(`device/autotune.js`) and keeps `reg8` only if a step is at least 5% faster. Baby GPT, ms/step:

| Device | Batch | tiled | reg8 | auto picks | load: tiled -> auto |
|---|---|---|---|---|---|
| RTX 5080 | 12 | 3.4-3.5 | 4.6 | tiled (3 of 3 loads) | 0.75 -> 2.6 s |
| RTX 5080 | `nanogpt-char` 64 | 152 | 176 | tiled | 1.0 -> 4.9 s |
| iPhone | 12 | 46.9 | 39.5 | reg8 (2 of 2; 43-46 ms) | 0.23 -> 1.5 s |
| iPhone | 96 | 356.3 | 298.8 | reg8 (303 ms) | 0.23 -> 8.1 s |

`reg8` is 16% faster on the phone at both batches (the spike's single-matmul bench said no gain at batch 12) and
7-16% slower on the RTX. Timing each shape on its own didn't work: the phone's timer resolves ~1 ms (timings came in
1/8 ms steps), so per-shape choices flipped between loads, and on the RTX timing `tiled` first favoured `reg8` (the
clock still rising) until the order alternated each round. Not measured on the M4.

## Time by op on every device, and softmax per row (2026-11-11)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

`npm run bench` / the bench page now report the GPU time per step of each op's kernels, timed together in one submit
(slope timing, so a phone's ~1 ms timer resolves it); kernels writing new params or optimizer state are grouped as
"optimizer". Phones run queued jobs from `device/bench/agent.html` (results in `runs/bench/`); the Mac over SSH.

Baby GPT batch 12, 200 steps, `tiled`, before the softmax change (share of the step):

| Group | RTX 5080 (2.87 ms) | Mac M4 (6.71 ms) | iPhone (48.4 ms) |
|---|---|---|---|
| mm (51 kernels) | 59% | 64% | 70% |
| bmm (24) | 5% | 9% | 9% |
| softmax (4) | 1% | 3% | 5-8% |
| sum (35, bias gradients) | 7% | 4% | 5% |
| optimizer (82) | 6% | 6% | 2-5% |
| mul (50) | 5% | 10% | 3% |
| layer norm (27) | 6% | 2% | 2% |
| permute (40) | 4% | 4% | 1-2% |

The per-op times add up to about the step time, so little is lost between kernels: kernel count is not the
bottleneck. iPhone, `reg8` vs `tiled` alternately over 200 steps each: 42.6/42.8 vs 47.7/48.7 ms (11-12% once warm).

Softmax was one thread per output, each rereading its row (L^2 work per row of L); now one 64-thread workgroup per
row (`device/kernels/reduce.js`):

| Graph, device | Step before | Step after | Softmax before -> after |
|---|---|---|---|
| `nanogpt-char` b64, RTX 5080 | 153.5 ms | 133.1 ms (-13%) | 21.4 -> 1.7 ms |
| `nanogpt-char` b64, Mac M4 | 1,232.6 ms | 1,082.8 ms (-12%) | 162.6 -> 12.5 ms |
| Baby GPT b12, Mac M4 | 6.69 ms | 6.56 ms | 0.23 -> 0.10 ms |
| Baby GPT b12, iPhone, tiled | 48.4 ms | 45.6 ms (-6%) | 2.6 -> 0.33 ms |
| Baby GPT b12, iPhone, reg8 | 45.5 ms | 40.5 ms (-11%) | 3.6 -> 0.28 ms |

Next targets, by measured time: matmuls (57-70% everywhere; at batch 12 most outputs are only 16-72 tiles of 64x64,
far fewer workgroups than the RTX's 84 multiprocessors: split-K and smaller tiles), then `sum` (one thread per output
looping over 768 rows: a parallel reduction).

## Split-K for weight gradients (2026-11-11)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

Matmul speed follows the number of 64x64 output tiles (one workgroup each); weight gradients have few tiles and a long
K (the batch's tokens), so `lower.js` now runs an `mm`/`bmm` with fewer than 256 tiles and K >= 256 as S partial
matmuls over K chunks plus a sum (S = min(ceil(256 / tiles), floor(K / 128), 16); spec
`docs/superpowers/specs/2026-11-11-split-k-design.md`). Per shape before the change (`tiled`, GFLOP/s):

| Output tiles | RTX 5080 | Mac M4 |
|---|---|---|
| 4 | 230-421 | 162-293 |
| 12-16 | 1,260-1,720 | 760-990 |
| 24 | 2,200-2,900 | 870-1,030 |
| 72-96 | 5,800-6,200 | 1,110-1,190 |
| 1,536+ | 14,000-16,500 | 1,450-1,480 |

Step time, split-K off -> on (`npm run bench -- --no-split-k`, bench page `&nosplitk`):

| Device | Model | Off | On |
|---|---|---|---|
| RTX 5080 | Baby GPT b12 | 2.81 ms | 1.93 ms (-31%) |
| RTX 5080 | `nanogpt-char` b64 | 133.3 ms | 121.7 ms (-9%) |
| Mac M4 | Baby GPT b12 | 6.56 ms | 6.12 ms (-7%) |
| Mac M4 | `nanogpt-char` b64 | 1,081 ms | 1,068 ms (-1%) |
| iPhone (`auto` picked tiled) | Baby GPT b12 | 46.5 ms | 41.7 ms (-10%) |
| iPhone (`auto` picked reg8) | Baby GPT b12 | 41.2 ms | 31.1 ms (-25%) |

The partial sums cost little on the RTX (`sum` group 0.21 -> 0.28 ms) and more on the Mac (0.26 -> 0.64 ms: the `sum`
kernel is one thread per output looping over the S partials), still a net gain. The iPhone's two pairs ran with
different `auto` kernel choices (see docs/issues.md, "Unstable matmul choice on the phone"), each pair compared with
the same kernel.

## Scalar fusion (2026-11-11)

One-element element-wise nodes now fuse into their element-wise reader (`lower.js`), whatever the reader's shape:
AdamW's per-parameter scalars (weight decay factor, the two bias corrections) and the loss-gradient scalars no longer
run as kernels of their own. Each element of the reader recomputes the scalar expression.

| Model | Kernels per step before | After |
|---|---|---|
| Baby GPT b12 | 527 | 440 |
| `nanogpt-char` b64 | 735 | 612 |

Step time, `main` -> branch, alternating runs (RTX: 3 pairs of 200 steps; Mac: 3 pairs of 200 steps for Baby GPT,
1 pair of 30 steps for `nanogpt-char`), `--matmul tiled`:

| Device | Model | Before | After |
|---|---|---|---|
| RTX 5080 | Baby GPT b12 | 2.00 ms | 1.87 ms (-6.5%) |
| RTX 5080 | `nanogpt-char` b64 | 124.4 ms | 124.3 ms (no change) |
| Mac M4 | Baby GPT b12 | 6.19 ms | 6.08 ms (-1.7%) |
| Mac M4 | `nanogpt-char` b64 | 1,066 ms | 1,065 ms (no change) |

The gain is dispatch overhead, so it shows only where steps are short. The iPhone was not measured (offline); its
dispatches cost ~30 us each, so it should gain the most.

Other models (2 alternating pairs each, `--matmul tiled`):

| Model | RTX 5080 before -> after | Mac M4 before -> after |
|---|---|---|
| MNIST MLP b32 | 0.20 -> 0.20 ms | 0.22 -> 0.22 ms |
| LeNet-5 b32 | 1.65 -> 1.64 ms | 2.80 -> 2.80 ms |
| bench MLP b2048 | 3.96 -> 3.94 ms | 22.6 -> 22.5 ms |
| Baby GPT b48 | 4.03 -> 3.93 ms (-2.5%) | 22.1 -> 22.1 ms |
| Baby GPT b192 | 12.28 -> 12.18 ms (-0.8%) | 88.7 -> 88.7 ms |

The MLPs and LeNet-5 train with plain SGD (almost no scalars), so nothing changes. Nothing got slower, so recomputing
a scalar in every element of its reader costs nothing measurable.

## Time by op after scalar fusion (2026-11-11)

`npm run bench -- --no-kernels` (`matmul` auto: both machines picked `tiled`), share of a step:

| Op group | RTX b12 | RTX b48 | RTX char | Mac b12 | Mac b48 | Mac char |
|---|---|---|---|---|---|---|
| Step | 1.88 ms | 3.89 ms | 125 ms | 6.07 ms | 21.9 ms | 1,066 ms |
| mm | 39% | 45% | 65% | 56% | 52% | 67% |
| sum | 12% | 16% | 5% | 11% | 10% | 2% |
| mul | 9% | 10% | 8% | 10% | 12% | 8% |
| bmm | 8% | 7% | 7% | 10% | 10% | 9% |
| optimizer (writes params/state) | 11% | 5% | <1% | 6% | 2% | <1% |
| layer norm | 9% | 4% | 2% | 3% | 2% | 1% |
| permute | 6% | 6% | 3% | 4% | 5% | 3% |
| expand | 3% | 2% | 2% | 3% | 3% | 2% |
| index_put | 2% | 3% | <1% | <1% | <1% | <1% |

What the shapes show (`lower()` on the bench graphs):
- **Every `expand` is a no-op copy:** output shape equals input shape. There are 16 per step at Baby GPT and 24 at
  `nanogpt-char`; six of char's copy a 100 MB attention tensor.
- **Bias-gradient sums run on a handful of threads:** `[48,64,128] -> [128]` is 128 threads, each reading 3,072
  values in turn (9 per step at b48). For char, `[64,256,384] -> [384]` is 384 threads reading 16,384 each (13 per
  step). The loss's `[3072] -> []` is one thread.
- **Layer-norm-backward row sums:** `[48,64,128] -> [48,64,1]` (18 per step) are 3,072 threads with 128 reads each.
- Running kernels one at a time measures only submit latency (every kernel ~0.205 ms on the RTX), so per-kernel cost
  above comes from shapes, not timings.

## No-op expands and split sums (2026-11-11)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

Two lowering changes (`lower.js`), measured together:
- an `expand` to the same shape reads its source instead of copying it;
- a float32 sum with few outputs over long leading dims (bias gradients, the loss) runs as a free view
  `[S, R/S, ...kept]`, a sum into S partials and a sum of those (S the largest divisor of R up to
  min(ceil(16384 / N), R / 16)).

| Model | Kernels per step before | After |
|---|---|---|
| Baby GPT b12 | 440 | 434 (-16 expands, +10 split sums) |
| `nanogpt-char` b64 | 612 | 602 (-24, +14) |

Step time, `main` -> branch (`lower.js` swapped between alternating runs; RTX and Mac `--matmul tiled`, iPhone
`reg8`, 200 steps unless noted):

| Device | Model | Before | After |
|---|---|---|---|
| RTX 5080 | Baby GPT b12 | 1.89 ms | 1.79 ms (-5.3%) |
| RTX 5080 | Baby GPT b48 | 3.92 ms | 3.58 ms (-8.7%) |
| RTX 5080 | `nanogpt-char` b64 (20 steps) | 125.0 ms | 119.5 ms (-4.3%) |
| Mac M4 | Baby GPT b12 | 6.10 ms | 5.94 ms (-2.6%) |
| Mac M4 | Baby GPT b48 (100 steps) | 22.18 ms | 21.71 ms (-2.1%) |
| Mac M4 | `nanogpt-char` b64 (5 steps) | 1,068 ms | 1,043 ms (-2.4%) |
| iPhone | Baby GPT b12 | 32.0 ms (median of 9) | 30.4 ms (median of 4) (0 to -5%, see below) |
| iPhone | Baby GPT b48 | 103.2 ms | 97.0 ms (-6%) |

`sum` group, branch vs before: RTX b48 0.64 -> 0.38 ms, RTX char 6.0 -> 3.1 ms; Mac b12 0.65 -> 0.61 ms, Mac b48 2.17
-> 1.92 ms. The Mac gains less: most of its sum time is the layer-norm-backward row sums (`[B,64,128] -> [B,64,1]`,
reducing the last dim), which this change leaves alone.

iPhone notes: each result's kernel count (440 before, 434 after) shows which code it ran. The b12 runs in strict
alternation came out 30.4-30.5 ms after and 30.4 / 32.2 ms before (0-5%); -5% is from the medians, so the phone's
gain at b12 is uncertain. The Mac `nanogpt-char` row is one 5-step run per side. The b48 pair
is the first three runs (97.0 ms after on both sides of 103.2 ms before); the phone then heated up and later runs of
the same code took 108-120 ms.

## Robust matmul choice (2026-11-12)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

`matmul: 'auto'` used to time each kernel as a slope (2r steps minus r steps, best of 3) right after load. On the
iPhone that came out in whole milliseconds, 5-10 ms off the real step times, and picked `tiled` in 2 of 4 runs (jobs 7-10: two
with split-K, where forced `reg8` is ~25% faster, and two without, where it is 6-11% faster; job 7 is the clear
wrong pick). Now (`device/autotune.js`, `timePairs` / `pickMatmul`):
- the GPU runs tiled steps for 300 ms first, so its clock has ramped up;
- the two kernels are timed back to back in 10 pairs, alternating which goes first, each sample one submit of n
  steps lasting at least 50 ms (6 pairs once past 8 s, for 1 s steps);
- reg8 is kept only if its median speedup is at least 5% and it is faster in at least 7 of 10 pairs.

`auto` choices, `main` (jobs 7-10) -> branch:

| Device | Model | Choices | Timed tiled / reg8 (median) | Real step |
|---|---|---|---|---|
| iPhone, before | Baby GPT b12 (2 with split-K, 2 without) | tiled 2/4, reg8 2/4 | 36-49 / 35-45 ms | 31.1-46.5 ms |
| iPhone | Baby GPT b12 | reg8 3/3 | 42.0-44.8 / 33.0-34.5 ms | 28.8-30.4 ms |
| iPhone | Baby GPT b48 | reg8 3/3 | 148.0-148.5 / 103.0-108.0 ms | 96.4-97.3 ms |
| RTX 5080 | Baby GPT b12 | tiled 3/3 | 2.25-2.29 / 2.82-2.87 ms | 1.81-1.84 ms |
| RTX 5080 | `nanogpt-char` b64 | tiled 3/3 | 118.1-118.8 / 140.5-141.2 ms | 118.6-119.0 ms |
| Mac M4 | Baby GPT b12 | tiled 3/3 | 6.27-6.32 / 7.17-7.21 ms | 6.19-6.20 ms |
| Mac M4 | `nanogpt-char` b64 | tiled 3/3 | 1,042-1,043 / 1,113-1,115 ms | 1,041-1,043 ms |

Timed values now include a submit's fixed cost (no slope), so they read above the real step on short steps (RTX b12
+25%, iPhone b12 +15%). Both kernels pay it equally, so it only makes the choice more conservative.

Load time (graph load including the choice), `main` -> branch:

| Device | Model | Before | After |
|---|---|---|---|
| RTX 5080 | Baby GPT b12 | 2.5 s | 3.2 s |
| RTX 5080 | `nanogpt-char` b64 | 5.1 s | 5.1 s |
| Mac M4 | Baby GPT b12 | 0.85 s | 1.6 s |
| Mac M4 | `nanogpt-char` b64 | 25.1 s | 14.3 s (the 8 s budget stops at 6 pairs) |
| iPhone | Baby GPT b12 | 1.3-3.8 s (`auto`, older code) | 2.2 s (0.24 s with the kernel forced) |
| iPhone | Baby GPT b48 | - | 3.1-4.3 s |

## Matmul kernel in run logs (2026-11-12)

> **Note (2026-11-11, later):** `reg8` in this section is the racing kernel: wrong results on the iPhone (and at
> times on the Mac), so its iPhone times are not those of a correct kernel. See "reg8 race on the iPhone".

Devices now send their matmul kernel in `probe_result.matmul` (spec/protocol.md), and the host records it on every
`probe` event. A device's choice is remembered per graph and GPU in IndexedDB (key: the adapter plus every matmul
shader's text), so a later load uses it without timing. LAN check: Baby GPT (b12), 3 rounds, Mac (`join.js`) and
iPhone, twice, the iPhone page reloaded between the runs:

| Run | Device | `matmul` on its probes |
|---|---|---|
| 1 | iPhone | reg8, timed 38.8 / 28.0 ms (tiled / reg8), remembered: false |
| 1 | Mac M4 | tiled, timed 6.2 / 7.1 ms, remembered: false |
| 2 | iPhone | reg8, remembered: true (no timing) |
| 2 | Mac M4 | tiled, timed 6.3 / 7.2 ms, remembered: false (`join.js` starts a fresh profile) |

## reg8 race on the iPhone (2026-11-11)

Every live check of the iPhone against M3 failed while it ran `reg8` (errors 0.067 to 1.06;
runs 20261111-223453, -223654, -225857), while Windows and the Mac passed. Checks run on the phone itself
(a bench job that calls `device/tests/cases.js`, branch `iphone-verify`):

| Check (iPhone) | reg8, before | reg8, fixed | tiled |
|---|---|---|---|
| One matmul, 64x16x64 | error 0.83 | 2.0e-7 | 2.0e-7 |
| 128x96x192; 70x33x50 both transposed; 65x17x130 + bias | 0.88-0.93 | 4e-7 to 1.8e-6 | 1.8e-6 |
| Split-K, 70x200x65 in 3 | - | 2.1e-6 | - |
| One AdamW step of `gpt_tiny_adamw` vs M3 | fails (loss 4.1697, want 4.1805) | passes | passes |

With split-K or split sums off, reg8 failed the same way, so neither was involved. Cause: reg8 filled workgroup
memory one float per thread, four threads writing the four lanes of one shared `vec4f`. WGSL allows a lane write to
touch the whole vector, and WebKit's compiler (Chrome on iOS) does: the threads overwrote each other. On the Mac the
same race showed up in `npm test` on the old code (10 reg8 tests failing in one run); Dawn on the RTX never raced. The fix
has each thread build 4 whole `vec4f`s and write them whole (`device/kernels/matrix.js`).

Fixed reg8 on the iPhone, ms/step over 200 steps, forced kernels alternating:

| Model | tiled | reg8 (fixed) |
|---|---|---|
| Baby GPT b12 | 40.6, 40.4 | 28.7, 28.6 (-29%) |
| Baby GPT b48 | 152.1 (a second run: 951.9, an outlier) | 126.2, 130.5 (-16%) |

`auto` picked reg8 2 of 2 (timed 44.5 / 31.5-32.3 ms). LAN run 20261111-235606 (Baby GPT b12, Windows + Mac +
iPhone, 4 rounds to loss 1.50): the iPhone timed reg8 (44 / 32.8 ms) and passed every check (4e-8, 1.8e-5, 9.6e-8);
Windows and the Mac kept tiled (the Mac timed 6.24 / 6.03 ms, under the 5% margin).

## Learning-rate schedule and overlapping text windows (2026-11-12)

Baby GPT on the LAN (Windows + Mac + iPhone, batch 12, AdamW lr 1e-3, 5 s rounds) stalled at a test loss of ~1.36
from round ~30 with a constant lr (run 20261112-001450). Two host-only options were added:
- `[train] lr_schedule = "cosine"` (`lr_min`, `lr_warmup`; sync only);
- `[data] window_stride`: training windows every N characters, and the test set is the last `test_fraction` of the
  text, never trained on.

Without `window_stride`, the ~15,700 non-overlapping 64-character windows were seen ~3 times a round. Cosine made the
overfitting worse, since its lower late rates memorise more (run 20261112-005800):

| Round | 10 | 30 | 60 | 80 | 100 |
|---|---|---|---|---|---|
| constant (001450) | 1.391 | 1.368 | 1.364 | 1.362 | 1.360 |
| cosine (005800) | 1.391 | 1.369 | 1.456 | 1.777 | 2.150 |

(epoch 155 by round 57). Simulated, 40 rounds of 2 s on rtx5080/m4/iphone speeds (`host.experiments.compare`, sync):

| Data | constant | cosine |
|---|---|---|
| non-overlapping windows, random split | 1.435 | 1.411 |
| `window_stride = 8`, held-out last 10% | 1.594 | 1.549 |

The held-out test text is harder than the random split's interleaved windows, so the two rows are not comparable.
LAN, `window_stride = 8` and cosine over 100 rounds (run 20261112-013404, stopped at round 68): 212 checks, all
passed (Windows' full checks included):

| Round | 10 | 20 | 40 | 50 | 60 | 68 |
|---|---|---|---|---|---|---|
| test loss | 1.534 | 1.513 | **1.505** | 1.523 | 1.540 | 1.585 |
| epoch | ~3 | ~7 | ~15 | ~18 | ~21 | 24 |

Overlapping windows delay the overfitting (~15 epochs instead of ~10 rounds) but don't remove it. Baby GPT's best is
~1.50 on unseen text (accuracy 55%), near nanoGPT's 1.47 for its 10.7M-weight model with dropout. Lower needs
regularisation (dropout), stopping at the best round, or a bigger model.
Host memory at stride 8: ~140k windows, ~140 MB for x and y.

## Baseline on the 90 / 5 / 5 split (2026-11-12)

Baby GPT (`configs/nanogpt-baby-lan.toml`: batch 12, AdamW lr 1e-3, `window_stride = 8`, validation and test 5% each,
`patience = 15`), simulated with `host.experiments.compare --modes sync --devices rtx5080,m4,iphone --target-seconds 2
--max-rounds 100` (runs/compare/baseline-{0,1,2}):

| Seed | Best round | Validation loss | Test loss there | Final test loss |
|---|---|---|---|---|
| 0 | 90 | 1.4655 | 1.6059 | 1.6024 |
| 1 | 97 | 1.4718 | 1.6055 | 1.5985 |
| 2 | 98 | 1.4579 | 1.6056 | 1.6096 |

Best test loss 1.6057 ± 0.0002 across seeds. None stopped on patience: 100 simulated rounds are ~4 epochs, before
Baby GPT overfits (on the LAN it overfits after ~15 epochs), so the simulated baseline measures the early phase only.
The test set (the last 5% of the play) reads ~0.14 higher than the validation set (the 5% before it).

## Dropout (2026-11-12)

`[train] dropout` (nanoGPT's four places; masks from Threefry2x32-20, 8 per call, the same bits in M3 and on every
GPU; docs/superpowers/plans/2026-11-12-dropout.md). Checked bit for bit against M3 on the RTX 5080, the Mac M4 and the
iPhone (`gpt_tiny_dropout` fixture, both matmul kernels; on the phone through bench `call` jobs: the 7 masks exact,
probe + chunk in parts matching M3 with reg8 and tiled).

Step time, Baby GPT b12, 200 steps, two runs each (`python -m scripts.make_bench nanogpt-baby 12 0.1`):

| Device | dropout 0 | dropout 0.1 | Cost |
|---|---|---|---|
| RTX 5080 | 1.59, 1.63 ms | 1.75, 1.74 ms | +8% |
| Mac M4 | 6.96, 6.89 ms | 7.46, 7.48 ms | +8% |
| iPhone (reg8) | 26.64, 27.73 ms | 29.13, 29.24 ms | +7% |

M3 (the simulator and host checks) takes ~24 ms more per Baby GPT step for its masks, about 1.7x a step's time.

LAN sweep, Windows + Mac (the iPhone was off the network; it trains ~4% of a round's steps), the baseline config
above with `dropout` set, one run each, stopped by `patience` (runs 20261112-190428, -191147, -192139):

| Dropout | Rounds (epochs) | Best round | Validation loss | Test loss there | Checks |
|---|---|---|---|---|---|
| 0 | 59 (19) | 44 | **1.4316** | **1.5521** | 124, all passed |
| 0.1 | 60 (19) | 45 | 1.4338 | 1.5646 | 128, all passed |
| 0.2 | 56 (17) | 41 | 1.4761 | 1.6007 | 119, one failed (below) |

Validation loss by round: dropout 0 1.504 (round 10), 1.449 (20), 1.445 (30), 1.447 (40); dropout 0.1 1.508, 1.464,
1.463, 1.447, 1.439 (50); dropout 0.2 1.550, 1.511, 1.494, 1.484.

With the iPhone back, dropout 0.1 on Windows + Mac + iPhone (run 20261112-203305): 64 rounds, best round 49,
validation 1.4364, test 1.5566; all 200 checks passed on every device (the iPhone on reg8; one drop and rejoin).

**Dropout does not help Baby GPT here.** 0.1 matches the baseline's best validation loss a few rounds later, and its
test loss is 0.012 worse; 0.2 learns more slowly and ends 0.05 worse. The baseline's validation loss is flat from
round ~20 to its stop rather than rising, so on this split the limit is the model's size more than overfitting. The
next thing to try is the bigger model (spec, Success): `nanogpt-char` waits for the network project (80 MB a job).
The failed check was Windows' full check at round 40 of the dropout 0.2 run (2,760 AdamW steps, error 0.34): the
long-job check failure in docs/issues.md, not dropout's (every quick check and every Mac check passed).

## DiLoCo outer optimizer and round length (2026-11-13)

Spec: docs/superpowers/specs/2026-11-13-diloco-design.md. `fedopt` gained `server_optimizer = "nesterov"` (DiLoCo's
outer step: `m = 0.9·m + Δ; w += 0.7·(0.9·m + Δ)`), and `scripts/lan_series.py` variants take `key=value` overrides.
LAN, sync, Windows (RTX 5080) + Mac (M4) + iPhone, `configs/nanogpt-baby-lan.toml` (dropout 0, validation and test 5%
each, patience off), 8 minutes of training per run. Validation loss read at fixed times from the first round:

| Variant | Run | 60 s | 120 s | 240 s | 360 s | 480 s | t(≤1.50) | t(≤1.45) | Best val (round) | Test there | Rounds | MB down + up | Checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A fedavg, 5 s | 20261113-144331 | 1.463 | 1.438 | 1.429 | 1.422 | 1.427 | 45 s | **92 s** | 1.420 (32) | 1.553 | 72 | 765 + 696 | 224/226 |
| A fedavg, 5 s | 20261113-153025 | 1.480 | 1.449 | 1.436 | 1.430 | 1.435 | 44 s | **104 s** | 1.426 (62) | 1.564 | 70 | 739 + 676 | 220/220 |
| C fedavg, 15 s † | 20261113-150257 | 1.462 | 1.447 | 1.435 | 1.406 | 1.418 | 40 s | **75 s** | **1.404** (24) | 1.559 | 29 | 445 + 277 | 88/91 |
| C fedavg, 15 s ‡ | 20261113-153923 | 1.462 | 1.435 | 1.427 | - | - | 42 s | **76 s** | 1.418 (16) | 1.563 | 18 | 290 + 184 | 60/61 |
| B nesterov, 5 s † | 20261113-145451 | 1.560 | 1.504 | 1.508 | 1.495 | 1.497 | 143 s | never | 1.473 (61) | 1.617 | 67 | 707 + 644 | 207/209 |
| D nesterov, 15 s | 20261113-151250 | 2.067 | 1.591 | 1.488 | 1.505 | 1.499 | 224 s | never | 1.482 (25) | 1.624 | 30 | 464 + 290 | 95/96 |
| E nesterov, 30 s | 20261113-152209 | 1.767 | 2.348 | 1.641 | 1.525 | 1.489 | 361 s | never | 1.489 (12) | 1.630 | 16 | 354 + 155 | 50/52 |

† The iPhone left partway (B at round 32 of 67, C at round 9 of 29); the run went on with Windows + Mac.
‡ Stopped after 5 minutes (the user ended the series once the answer was clear).
The series was cut short (the user's call): B, D and E ran once instead of twice, since each had a run that never
reached 1.45 and so could not win; A and C ran twice. The few failed checks are full checks of long jobs, the known
issue in docs/issues.md.

**Longer rounds win; Nesterov loses.** Both C runs reached validation 1.45 before both A runs (75 and 76 s against 92
and 104 s, about 25% sooner), and C reached the lowest validation loss (1.404), with fewer than half the rounds and
about half the bytes per minute (1.2 MB/s against 3.0). By the spec's rule C wins: `target_seconds = 15` is now Baby
GPT's config. No Nesterov run reached 1.45, and E's validation loss rose from 1.77 to 2.35 between 1 and 2 minutes.
Likely why: at lr 0.7 and momentum 0.9 the steady-state step is ~7x the round's change. DiLoCo's average over 8 equal
workers cancels noise, but here the RTX trains most of each round's samples, so the average is close to one device's
update, and each round (2,500+ AdamW steps on the RTX) already goes most of the way; scaling it overshoots. A gentler
outer step is parked in docs/future.md.

RTX alone for comparison (the same day, dropout 0.1, against the 3-device dropout 0.1 run 20261112-203305): validation
1.45 at 379 s against 245 s with three devices, best 1.448 against 1.436 (runs 20261113-132742). The extra devices pay
off after the first minute.

## Float16 transfers (2026-11-14)

Spec: docs/superpowers/specs/2026-11-13-float16-transfer-design.md (merged as 56f4043, code at db0247a).
`[network] weights = "float16"`: weights go down as float16 (the host's float32 master rounded), changes come up as
float16 with a per-tensor power-of-two scale, training stays float32. All measured 2026-11-13 and 2026-11-14.

### Bytes per job

`python -m scripts.measure_network <model> <batch> <steps> [--weights float16] [--config ...]`. Downloads as served
(zstd); uploads raw (uploads aren't compressed).

| Job | float32 | float16 | Share | Weights down, float32 -> float16 | Upload, float32 -> float16 |
|---|---|---|---|---|---|
| `nanogpt-baby`, batch 12, 200 steps (default RunConfig) | 6.128 MB | 3.386 MB | 55.3% | 2.778 -> 1.645 MB | 3.220 -> 1.612 MB |
| `nanogpt-baby`, `configs/nanogpt-baby-lan.toml` | | | 54.6% | | |
| `nanogpt-char`, batch 64, 54 steps | 80.479 MB | 41.952 MB | 52.1% | 36.781 -> 19.744 MB | 42.985 -> 21.496 MB |

zstd saves almost nothing on float16 weights, and about 10% on `nanogpt-char` uploads (AdamW changes), so uploads stay
raw at about half. Host cost after the final-review fix: `nanogpt-char` is encoded once per round, 0.18 s
(`start_weights` 0.09 s on the event loop, encode 0.09 s on a worker thread), where it was 0.73 s per device per
round; decoding an uploaded change takes 0.035 s.

### Device checks and timings

The checks in `device/tests/cases.js` ran as bench `call` jobs from a Mac host (the RTX 5080 headless through
`device/tests/browser.js` on Windows). Medians of 5.

| Device | `transferVectors` (159 cases) | `transferSizes` decode / encode (1, 2, 3, 1,025 values) | `runtimeChangeScenario` (spiral float16 change vs M3) | Decode / encode ms, `nanogpt-baby` (804,096 values) | Decode / encode ms, `nanogpt-char` (10,745,088 values) |
|---|---|---|---|---|---|
| Mac M4 (headless Chrome) | 0 mismatches | (npm tests pass) | error 0 (device tests) | 1.6 / 1.5 | 8.2 / 9.3 |
| RTX 5080 (headless Chrome, Windows) | 0 mismatches | not run | not run | 5.3 / 4.8 | 11.9 / 13.0 |
| Windows PC, Chrome page (RTX 5080) | 0 mismatches | 0 / 0 | error 2.1e-6 | 7.8 / 4.6 | 15.6 / 12.9 |
| iPhone | 0 mismatches | 0 / 0 | error 0 | 3 / 3 | 22 / 34 |

The old JavaScript byte unshuffle of float32 weights wasn't measured, so there is no before/after for decoding. The
JavaScript float16 decode (`jsDecode`) takes 0.6-1 ms (Baby GPT) and 8-10 ms (`nanogpt-char`) where measured. The
largest encode + decode on any device is the iPhone's `nanogpt-char`, 22 + 34 ms.

### Quality, Mac only

`scripts.lan_series`, Mac host, 2 headless Chrome clients on the M4 (localhost, so no Wi-Fi time), Baby GPT,
`configs/nanogpt-baby-lan.toml`, 300 s per run, float32 and float16 alternating:

| Variant | Run | t(val ≤ 1.50) | t(val ≤ 1.45) | Best val (round) | Test at best | Rounds | MB down | MB up | Checks |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 20261113-213008 | 108.2 s | 236.8 s | 1.439 (19) | 1.579 | 19 | 146.3 | 122.3 | 41/41 |
| float16 | 20261113-213526 | 120.9 s | 233.5 s | 1.439 (20) | 1.573 | 20 | 108.3 | 64.5 | 44/44 |
| float32 | 20261113-214122 | 116.1 s | 228.4 s | 1.437 (18) | 1.565 | 20 | 153.5 | 128.8 | 44/44 |
| float16 | 20261113-214725 | 117.0 s | 198.7 s | 1.433 (20) | 1.557 | 20 | 107.7 | 64.5 | 44/44 |

Uploads halve; downloads fall to ~70% because each job's data (~1 MB of ~3.8 MB) is unchanged. No drops. The planned
series (3 devices, 8 minutes per run, two runs each) was not run: this one is Mac only and shorter. Its times don't
include any network time, so they can't show a speed gain from the smaller transfers.

### Three devices, float16

Run 20261114-125117-baby-f16-quick: Mac host; Windows PC Chrome, iPhone and Mac Chrome as clients; Baby GPT LAN
config with `weights = "float16"`, `max_rounds = 10`, `verify_every = 3`.
- Validation loss by round: 2.303, 1.644, 1.520, 1.465, 1.459, 1.452, 1.445, 1.441, 1.430 (round 9), 1.481 (round 10).
  The PC and the iPhone dropped and rejoined at the start of round 10 (12:55:46); the run finished all 10 rounds.
- Weights per probe: 1.64 MB (float32: 2.78 MB).
- Quick checks: 28/28, largest error 4.3e-7.
- Full checks: Mac join (701 steps) 3.5e-4 ok, Mac join (962 steps) 1.9e-4 ok, iPhone join (188 steps) 2.1e-4 ok,
  iPhone periodic (425 steps) 2.4e-4 ok; Windows join (1,028 steps) 0.064 **failed**, Windows periodic (6,664 steps)
  0.548 **failed** (limit 0.05). These match the known Windows long-job failures (docs/issues.md; float32 runs: 0.06-0.41
  at ~1,500-2,900 steps); the 1,028-step one is shorter than the earlier failures.

Test suites at 8173dc2, on Windows: Python 477 passed; `npm run test:all` 263 of 264 (the gpt-e2e first-round probes
dropped at the 6 s deadline under load; the float16 e2e passed).

**Float16 halves the bytes and costs little time.** Per job, Baby GPT moves 54.6% of float32's bytes with its LAN
config (55.3% with `measure_network`'s default RunConfig) and `nanogpt-char` 52.1%. Encode and decode stay under
150 ms on every device (the largest, the iPhone's `nanogpt-char`, is 22 + 34 ms), 1% of a 15 s round. On the Mac-only
series float16's best validation loss (1.433-1.439) is no worse than float32's (1.437-1.439), and its time to 1.45
(233.5 and 198.7 s) is not slower than float32's (236.8 and 228.4 s). Every check passed except the Windows full checks
of long jobs, the known issue in docs/issues.md; they are not shown to be float16-related, and not ruled out either.
Open: a float32 against float16 comparison on Windows alone would tell whether float16 changes those failures.
The spec's success rule holds, so `configs/nanogpt-baby-lan.toml` (and its async twin) and
`configs/nanogpt-char-lan.toml` now set `weights = "float16"`.

## Lossless coding of float16 transfers (2026-11-16)

Spec: docs/superpowers/specs/2026-11-16-lossless-float16-design.md (branch `lossless-f16`). Protocol 5: float16 tensors
travel as 2 byte planes (low bytes, then high bytes), which zstd can now compress on downloads, and with
`[network] compress_uploads = true` devices gzip their change uploads (`CompressionStream`). Every value is
bit-identical to the float16 path before it.

### Bytes per job

`python -m scripts.measure_network <model> <batch> <steps> --weights float16 --config <LAN config>`, against the
float16 figures above (weights as served, chunk as served, upload raw or gzip level 6, `CompressionStream`'s level).

| Job | Float16 before | Planes (downloads) | Planes + `compress_uploads` | Weights down | Upload |
|---|---|---|---|---|---|
| `nanogpt-baby`, batch 12, 200 steps, `nanogpt-baby-lan.toml` | 3.304 MB | 3.060 MB (-7.4%) | 2.858 MB (-13.5%) | 1.645 -> 1.401 MB | 1.612 -> 1.411 MB gzip |
| `nanogpt-char`, batch 64, 54 steps, `nanogpt-char-lan.toml` | 41.952 MB | 40.384 MB (-3.7%) | 36.985 MB (-11.8%) | 19.744 -> 18.176 MB | 21.496 -> 18.096 MB gzip |

All the saving is in the high byte (sign, exponent, top mantissa bits): the low byte compresses to 100%. A tiny model
gains nothing: on the spiral MLP the planes' longer header costs ~11 B on the weights and ~250 B on an uncompressed
upload (one more 256-byte alignment step), which is also why the upload cap gained 4 KiB of slack.

### Device timings

`transferTiming` bench case (headless Chrome), median of 5. Decode: the weights as element-order words, then as planes.
Encode: `encodeChanges`, which now writes planes. gzip: `CompressionStream` on the encoded change set.

| Device | Baby GPT decode / planes / encode / gzip (ms) | `nanogpt-char` decode / planes / encode / gzip (ms) |
|---|---|---|
| Mac M4 | 1.8 / 1.6 / 2.0 / 20.9 | 9.4 / 8.1 / 18.9 / 270.8 |
| RTX 5080 (Windows Chrome) | 4.8 / 5.9 / 3.6 / 21.9 | 13.5 / 17.0 / 11.4 / 284.8 |
| iPhone | pending (could not join) | pending |

On the RTX the bench `call` jobs also ran the device checks: `transferVectors` (159 cases), `transferSizes` decode
(0, 1, 2, 3, 1,025 values, element order and planes), encode (planes) and the 2-D dispatch case: 0 mismatches.

Planes decode is within a few ms of before (the RTX: +1.1 and +3.5 ms; the M4 slightly faster). The planes encode is about twice the element-order encode (9.3 -> 18.9 ms for
`nanogpt-char` on the M4: each value is rounded twice, once per plane), still far under 150 ms. gzip runs at ~78 MB/s
on the M4 and ~75 MB/s on the PC (gzip runs on the CPU, not the GPU).

### LAN A/B, Windows RTX 5080 + Mac M4

`python -m scripts.lan_series configs/nanogpt-baby-lan.toml --devices 2 --repeat 2 --seconds 180 --variants sync
"sync,compress_uploads=true" "sync,model=nanogpt-char,batch_size=64,target_seconds=30,test_fraction=0.1,val_fraction=0.0,window_stride=0"
(the same + compress_uploads=true)`; host on the Mac, which also trained (headless Chrome, `device/join.js`); the PC over
Wi-Fi. Runs in `runs/lossless-ab/` (table: `series-20261116-190210.md`). Two runs per variant; a job's overhead is the
time from the `job` message to its result, minus the training time (download of the chunk, encode, gzip, upload).

| Variant | Upload per job (wire) | Median round | Job overhead (median) | Final test loss | Drops |
|---|---|---|---|---|---|
| Baby GPT, 15 s rounds | 1.612 MB | 16.4 / 16.1 s | 0.46 / 0.39 s | 1.576 / 1.557 | 0 / 0 |
| Baby GPT + `compress_uploads` | 1.403 MB (-13%) | 16.4 / 16.2 s | 0.46 / 0.39 s | 1.560 / 1.579 | 0 / 0 |
| `nanogpt-char`, 30 s rounds | 21.496 MB | 55.1 / 55.1 s | 3.0 / 4.7 s | 2.082* / 1.733 | 1* / 0 |
| `nanogpt-char` + `compress_uploads` | 18.17 MB (-15.5%) | 53.6 / 54.6 s | 4.2 / 4.5 s | 1.740 / 1.676 | 0 / 0 |

\* The PC dropped and rejoined in round 4 of that run, so that round has no PC result.

On this LAN, gzip saves its bytes without a measurable cost: round lengths and job overheads are within run-to-run
noise (the ~0.3 s of gzip per `nanogpt-char` job is less than the spread between repeats), and losses are as noisy
as before. The upload saving matches `measure_network` (1.411 and 18.096 MB predicted).

Every Mac check passed. The PC's full checks failed as in earlier runs (docs/issues.md, "Live verification"), with or
without gzip: on Baby GPT its four periodic checks (9,101-9,324 steps, errors 0.82-0.88) and two of four join checks
(1,154 and 1,705 steps, 0.059 and 0.073); on `nanogpt-char` all four join checks, at only 52-138 steps (0.27-0.56),
while the Mac's 13-16-step join checks gave 7.6e-5.

`nanogpt-char` rounds take ~55 s, not 30: about 3.5 s for the round's probes, ~28 s training, then ~22 s on the host
after the last upload arrives (run 20261116-185407): each device's quick check (6.6-8.3 s) runs one after the other,
then evaluation (~6.3 s). Gzip cannot move this; it is the larger lever on round time (docs/issues.md, M7).

### Configs

The rule: a LAN config turns `compress_uploads` on only if gzip takes under 300 ms (2% of a 15 s round) on the slowest
device it uses. On the Mac and the PC the LAN A/B above shows no round-time cost for either model. The iPhone is that device in `nanogpt-baby-lan.toml`, `nanogpt-baby-lan-async.toml` and
`nanogpt-char-lan.toml`, and it is not measured yet, so all three stay `compress_uploads = false` for now. Baby GPT is
likely to pass (21 ms on the M4, 22 ms on the PC); `nanogpt-char` is close on the M4 (271 ms) and the PC (285 ms) already.

Test suites at the end of the build, on the Mac: Python 502 passed (the MNIST fixture test excluded: fails on the Mac
before this branch too); `npm run test:all` 267 of 270 (the 3 Mac-only failures from before: fused gpt_tiny AdamW and
Muon, softmax of a float32-min row); the float16 e2e ran with gzip uploads, every check passed, replay within 5.6e-5.

## Verification on join (2026-11-18)

Spec: docs/superpowers/specs/2026-11-16-verification-on-join-design.md. Defaults now: each device is checked once
when it joins (M3 replays the probe and the first 15 job steps, `verify_steps = 16`, and compares each step's loss);
`verify_every` and `quick_checks` are off, and no check holds up a round.
`python -m scripts.lan_series configs/nanogpt-baby-lan.toml --devices 2 --repeat 1 --seconds 180 --variants sync
"sync,model=nanogpt-char,batch_size=64,target_seconds=30,test_fraction=0.1,val_fraction=0.0,window_stride=0"`; host
on the Mac, which also trained (headless Chrome, `device/join.js`); the PC (RTX 5080) over Wi-Fi. The same two
variants as the 2026-11-16 A/B without `compress_uploads` (docs/benchmarks.md, "LAN A/B, Windows RTX 5080 + Mac M4").
Runs `runs/20261118-212919-nanogpt-baby-lan-sync` and `runs/20261118-213624-...-nanogpt-char-...`
(table: `runs/series-20261118-213938.md`).

| Variant | Median round | 2026-11-16 | Last upload -> eval | Join checks: error (steps), PC / Mac | Check done after its result |
|---|---|---|---|---|---|
| Baby GPT, 15 s rounds | 16.1 s | 16.4 / 16.1 s | 0.6-0.8 s | 9.3e-7 (16) / 7.8e-6 (16) | 1.1 / 0.6 s |
| `nanogpt-char`, 30 s rounds | **39.1 s** | 55.1 / 55.1 s | 4.0-7.8 s | 7.7e-7 (16) / 1.5e-6 (16) | 100 / 52 s |

What it shows:
- **`nanogpt-char` rounds are 29% shorter** (39.1 s against 55.1 s): the ~15 s of quick checks that ran after the
  uploads are gone. Baby GPT's rounds are unchanged (its quick checks took under a second).
- **Every check passed**, 4 of 4, including the PC's `nanogpt-char` join check, which failed on every run before
  (0.27-0.56 over 52-138 steps). Baby GPT on the RTX passes at 9.3e-7, so the 16-step window works there too, not
  only on `nanogpt-char`. No weights were compared: every first round was longer than 16 steps (the Mac's
  `nanogpt-char` round was 17).
- **A `nanogpt-char` join check takes ~50 s** of host CPU (16 M3 steps at ~3 s); the PC's waited behind the Mac's on
  the one verify worker, so it finished 100 s after its result. Rounds 1-3 ran while the checks did, and the host's
  time from the last upload to the evaluation was 6.9-7.8 s in them against 4.0-4.1 s after: the checks share the
  host CPU (the Mac also trains), but no round waits for them. Round 2 took 39.9 s, rounds 3-4 38.3 and 37.0 s.

## Evaluation off the round (2026-12-25)

Spec: docs/superpowers/specs/2026-12-25-background-evaluation-design.md. Three versions of the host on the same PC, one
run each, at most 6 rounds: b803ebb (checks and evaluation hold the round), cb0d0ae (checks on join, in the background)
and 2f14163 (evaluation in the background too). Devices: the PC's own RTX 5080 and the Mac M4, both headless Chrome.
The two computers were on different networks, so the Mac reached the host through an SSH tunnel (200-330 Mbit/s).
Configs: `configs/nanogpt-char-lan.toml` (30 s rounds) and `configs/nanogpt-baby-lan.toml` (15 s).

| Run | Round start to round start (s) | Median | Last upload -> next round | Join checks: PC, Mac |
|---|---|---|---|---|
| `nanogpt-char`, b803ebb | 52.3, 61.7, 59.9, 59.9 | 59.9 s | 21.3-29.3 s | failed 0.678 (138 steps), passed 5.1e-5 (17) |
| `nanogpt-char`, checks on join | 40.5, 41.6, 42.1, 37.6 | 41.1 s | 5.7-9.6 s | both passed, at most 9.4e-7 (16) |
| `nanogpt-char`, evaluation too | 34.4, 34.1, 34.3, 34.5, 33.3 | **34.3 s** | 0.8-1.1 s | both passed, at most 6.5e-7 (16) |
| Baby GPT, checks on join | 6.9, 15.6, 16.0, 16.0, 16.0 | 16.0 s | 0.5-0.7 s | both passed, at most 1.4e-5 (16) |
| Baby GPT, evaluation too | 9.1, 15.0, 15.6, 16.0, 15.6 | 15.6 s | 0.0 s | both passed, at most 3.4e-6 (16) |

b803ebb's checks compared the whole round's weights (limit 0.05), so its failure is the known false one on this model
(docs/issues.md, "Live verification"); the later ones compare the first 16 steps' losses (limit 1e-4).

What it shows:
- **`nanogpt-char` rounds went from 59.9 to 34.3 s** (-43%); checks on join alone gave 41.1 s. What is left above
  the 30 s target is ~1 s of averaging and checkpoint, and mostly probes and transfers (not broken down). Baby GPT gains
  half a second at most.
- **The host's background work doesn't slow a device on the same PC:** the RTX took 109-110 ms of GPU time per
  `nanogpt-char` step in all three versions (the Mac ~911 ms).
- **An evaluation fits well inside a round:** 9 s after the last upload while checks run, 5.3-6.4 s after.
- **The run stopped one round late, as designed:** the target loss of 1.6 was met in round 5 by all three; the new
  version stopped after round 6 (1.495, then 1.417).
- Baby GPT's test loss after 6 rounds was 1.60 against 1.55 with checks on join only: one run each, so noise isn't ruled out.

## Does the Mac help the RTX? `nanogpt-char` to its best round (2026-12-25)

`configs/nanogpt-char-lan.toml` with dropout 0.2, `val_fraction` and `test_fraction` 0.05, `window_stride` 8, no target
loss, `patience` 10, at most 45 rounds. Host on the PC. One run each: the PC's RTX 5080 with the Mac M4 (through an SSH
tunnel), then the RTX alone. Runs: `runs/char-full/`. No drops; the join checks passed (at most 1.0e-6).

| | RTX + M4 | RTX alone |
|---|---|---|
| Median round | 33.3 s | 31.8 s |
| Steps per round | ~255 + 28 | ~255 |
| Validation loss 1.5 / 1.45 / 1.4 reached after | 4.1 / 4.6 / 5.7 min | **3.1 / 3.7 / 5.2 min** |
| Best validation loss (round, time) | **1.3725** (13, 7.4 min) | 1.3785 (12, 6.3 min) |
| Test loss at that round | 1.5613 | **1.5420** |
| Stopped by `patience` after | 24 rounds, 13.5 min | 23 rounds, 12.1 min |

What it shows:
- **The M4 didn't help.** The RTX alone reached every loss above sooner. The best losses are too close to call from one
  run each (the validation loss favours the pair, the test loss the RTX alone).
- The gap is largest in the first rounds (round 3: 2.17 against 2.00). Probable reason, not tested: the M4 does 28 steps
  while the RTX does 255, so its share of the average (10%, by samples) pulls the model back towards the round's start.
- **The model trains as well as expected:** the validation and test halves of the last 10% of the text average 1.467 and
  1.460, next to nanoGPT's 1.47 on that 10%.
- **It overfits after round 12-13** in both, even with dropout 0.2: this text limits quality, not computing power.

## Does the Mac help the RTX? Baby GPT, sync, at equal time (2026-12-25)

`configs/nanogpt-baby-lan.toml` (sync, fedavg, 15 s rounds, float16 transfers), `scripts/lan_series` with
`--variants sync --repeat 2 --seconds 600`: two 10-minute runs with the PC's RTX 5080 alone (`--devices 1`), then two
with the RTX and the Mac M4 (`--devices 2`). Host on the PC, both on the same Wi-Fi; the Mac's headless Chrome, started
over SSH, could not open the LAN address (macOS's local-network permission, probably), so it joined through Tailscale,
which ran direct over the LAN (9 ms). Runs: `runs/lan-baby/`. No drops; every join check passed.

| | RTX + M4 (2 runs) | RTX alone (2 runs) |
|---|---|---|
| Steps per round | ~9,400 + ~2,500 | ~8,300-9,200 |
| Validation loss 1.50 reached after | **43 / 50 s** | 71 / 65 s |
| ... 1.47 | **59 / 82 s** | 411 / 250 s |
| ... 1.45 | **105 / 114 s** | not in 600 s |
| Best validation loss | **1.421 / 1.421** | 1.458 / 1.453 |
| Test loss at that round | **1.568 / 1.571** | 1.603 / 1.596 |

What it shows:
- **On Baby GPT the Mac helps, a lot:** the pair reached 1.47 three to seven times sooner and ended 0.03 lower, with the
  M4 doing about 21% of the steps. More steps alone don't explain it; probable reason, not tested: averaging two copies
  each round cuts the noise of a constant learning rate of 1e-3, which keeps the RTX alone bouncing around 1.46-1.48.
  A learning-rate decay for the RTX alone may close part of the gap (not run).
- It is the opposite of `nanogpt-char` (above), where the M4 did 28 steps to the RTX's 255 (10% of the samples).
- The simulator's RTX speed is stale: it uses 4.59 ms a step (`MODEL_SECONDS` in `host/experiments/compare.py`), the
  RTX ran Baby GPT at 1.6-1.8 ms a step in these runs. In simulation (24 rounds, 3 seeds) the RTX alone never reached
  1.45 either and the pair reached it in 2 of 3, so the simulator agreed on the direction.

## Streaming DiLoCo on the LAN: Baby GPT, PC + Mac (2026-12-25)

`configs/nanogpt-baby-lan.toml` with `mode = "streaming"` (15 s rounds, float16 transfers), through `scripts/lan_series`;
same machines, Wi-Fi and Tailscale join as "Does the Mac help the RTX? Baby GPT, sync" above, whose PC-alone and sync
numbers are the reference. Times run from the run's first download. Runs: `runs/lan-baby/stream*/`.

| | Streaming, `fragments=2`, `merge_alpha=0` (2 runs) | Streaming, `fragments=2`, `merge_alpha=0.5` | Sync, RTX + M4 | RTX alone |
|---|---|---|---|---|
| Validation loss 1.50 reached after | 61 / 61 s | 421 s | **42 / 50 s** | 71 / 65 s |
| ... 1.47 | 76 / 76 s | 556 s | **59 / 82 s** | 411 / 250 s |
| ... 1.45 | **91 / 91 s** | 601 s | 105 / 114 s | not in 600 s |
| Best validation loss (time) | **1.417 / 1.417** (256 / 286 s; runs of 5 min) | 1.439 (616 s) | 1.421 / 1.421 (10 min) | 1.458 / 1.453 |
| Test loss at that round | **1.546 / 1.553** | 1.567 | 1.568 / 1.571 | 1.603 / 1.596 |
| Steps per job (RTX + M4) | ~8,500 + ~2,450 | ~8,300 + ~2,460 | ~9,400 + ~2,500 a round | ~9,000 |
| MB down / up per minute | 35 / 6.3 | 35 / 6.6 | 39 / 12.6 | 28 / 6.5 |
| Median merge delay (max) | 1.0 s (13 s) | 1.1 s (10 s) | - | - |
| Median gap between a device's jobs | 5 ms | 5 ms | 0.5 s | 0.11 s |

No drops; every join check passed. `fragments=4` (`merge_alpha=0.5`) was far behind (validation 1.80 after 5 min) and
was stopped there.

What it shows:
- **Streaming beats the PC alone, and sync too, with `merge_alpha = 0`:** 1.45 in 91 s in both runs, which the RTX
  alone never reached in 10 minutes (the bar: 10% sooner with a best loss no higher), and 13-20% sooner than sync;
  best 1.417 within 5 minutes, below sync's 10-minute best, and the lowest test loss so far.
- **The paper's `merge_alpha = 0.5` is slow here** (1.45 only at ~600 s): each device keeps half its own weights at
  every merge, so the two copies never line up again. Probable reason, not tested: in the paper a group syncs every
  ~100 steps; here every 30 s, ~16,000 RTX steps, so the copies drift much further apart in between.
- **`merge_alpha` from 0 to 0.5** (`fragments=2`, one run each above 0, 5 min, 2026-12-26; `runs/lan-baby/stream-alpha/`):

  | `merge_alpha` | 1.50 / 1.47 / 1.45 reached after | Best validation (time) | Test loss at best |
  |---|---|---|---|
  | 0 (2 runs) | **61 / 76 / 91 s** | 1.417 (256-286 s) | 1.546 / 1.553 |
  | 0.1 | 76 / 91 / 91 s | 1.414 (316 s) | 1.555 |
  | 0.25 | 121 / 136 / 151 s | 1.413 (226 s) | 1.548 |
  | 0.5 (10 min) | 421 / 556 / 601 s | 1.439 (616 s) | 1.567 |

  The higher the value, the later each loss is reached; the 5-minute bests (1.413-1.417) are too close to call. The
  RTX did ~7,500-7,750 steps a job in the 0.1 and 0.25 runs against ~8,500 in the others (probably warmer), which
  slows them a little. 0 or 0.1 is the setting to use; 0 gets there first.
- Devices never wait: 5 ms between jobs, against sync's 0.5 s a round; uploads are half of sync's (one group a round).
- The first LAN attempt found a sizing bug: the job after a download was sized from a line through the probe (which
  holds the shader compile), so the M4's second job was ~96 s in a 15 s round; it was cut off and its later parts were
  pruned (fixed: sized from the first job's rate). That run (`runs/lan-baby/stream-before-fix/`) looked good only
  because the M4 sat out rounds 2-7.

## A ResNet with BatchNorm, and the new layers on real devices (2026-12-26)

`mnist-resnet` (77,754 trained parameters, 3 residual stages, BatchNorm), batch 32, headless Chrome on the PC (RTX 5080) and
the Mac M4 (through an SSH tunnel). Step time: 200 steps, three times each, the `tiled` matmul kernel.

| | RTX 5080 | Mac M4 |
|---|---|---|
| Step | 8.44, 8.47, 8.49 ms | 18.17, 18.18, 18.20 ms |
| Convolution backward (17 kernels) | 3.8-5.0 ms | 12.4-12.6 ms |
| `sum` (22, mostly BatchNorm's backward) | 2.2-2.5 ms (26-30%) | 3.5-3.6 ms (19-20%) |
| Convolution (9) | 0.3-0.4 ms | 2.1 ms |
| `mean` (37) | 0.25 ms | 0.35 ms |

**Checks against M3** (`ops_zoo`, `image_zoo`, `sequence_zoo`): on both devices six training steps of each model match, and
so does every graph node on its own (2,645 nodes, 0 failures). The iPhone was not checked.

**LAN run** (`configs/mnist-resnet-lan.toml`, 2 s rounds, run 20261226-003320): 95% test accuracy after 12 s, 98% after 20 s,
98.6% after 27 s and the target of 99% after 58 s (round 23, 99.05%, test loss 0.0313). It stopped after round 24. Median
round 2.4 s, with ~205 steps on the RTX and ~90 on the Mac; no drops. Both checks on join passed (1.6e-4 and 1.0e-4 over 3
steps, limit 3e-3). One run; the RTX alone was not run, so this doesn't show whether the Mac helps.

**Streaming, float16** (the same config with `mode = "streaming"`, `[network] weights = "float16"`, `merge_alpha` 0; one run
each, PC + Mac, after the fix that puts a float16 change on the master it was measured from):

| Seconds after both devices joined, to test accuracy | 95% | 98% | 98.5% | 99% |
|---|---|---|---|---|
| Sync, float32 (the run above; 6,865 steps) | 12 | 20 | 27 | 58 |
| Streaming, 2 s rounds, `fragments = 2` (run 20261226-013138; 8,960 steps) | 16 | 24 | 32 | 70 |

Streaming was no faster here: more steps, but each round averages half the weights, and a 2 s round leaves little waiting to
save. No drops, both checks on join passed. No upload came before the merge it depended on.
A stress run (run 20261226-013308: 0.5 s rounds, `fragments = 1`) had 306 of 308 uploads come before that merge, the case the
fix is for: over 159 rounds no variance fell below 0.007 in a checkpoint and the test loss stayed under 3.5 (without the fix, a
simulated run with slow merges reached 3e15). Accuracy swung between 24% and 95% after round 36: evaluating takes the host
1.4 s, so rounds closed up to 103 late and merges arrived a median 28 s old.

**Streaming with the evaluation in the background** (same configs, one run each, the same day): a round's merge goes out as
soon as it is averaged, and rounds that close during an evaluation, but the newest, are not evaluated.

| | Rounds evaluated | Median merge delay | 95% | 98% | 98.5% | 99% |
|---|---|---|---|---|---|---|
| 2 s rounds, before | 34 of 34 | 1.66 s | 16 | 24 | 32 | 70 |
| 2 s rounds, after (run 20261226-020754; 5,548 steps) | 22 of 22 | 0.21 s | 14 | 26 | 34 | 46 |
| 0.5 s rounds, before | 159 of 159 | 27.7 s | never (220 s) | - | - | - |
| 0.5 s rounds, after (run 20261226-020900; 7,831 steps) | 60 of 160 | 0.12 s | 14 | 28 | 39 | never (82 s; best 98.98%) |

The 0.5 s rounds now train as steadily as the 2 s ones. The 2 s runs don't show a speed-up: up to 98.5% they are within 2 s of
each other, and the first crossing of 99% is a matter of luck in a single run. No drops; all checks on join passed.

## Wider operations: checks, kernel times, a VAE and a mixture of experts (2026-12-26)

**Checks against M3** (`device/tests/ops.test.js`, `ops-families.test.js`): every node of the eight family graphs (~15,600
nodes) and their training steps match on the RTX 5080 and the Mac M4, 45 tests on each. The iPhone was not checked.

**Kernel times**, median ms per call with the readback included, so the copy row is the floor (RTX 5080 / Mac M4):

| Rows x length | Copy | `cumsum` | Sort (positions) | `scatter_add` |
|---|---|---|---|---|
| 1,024 x 1,024 | 4.0 / 2.6 | 4.5 / 2.4 | 4.6 / 4.7 | 6.2 / 11.5 |
| 64 x 16,384 | 4.5 / 1.9 | 4.2 / 3.4 | 6.9 / 12.6 | 14 / 105.8 |

`scatter_add` grew with the square of the row length; it no longer does (next section).

**LAN runs**, PC + Mac, 20 rounds of 2 s, one run each:

| | Test loss | Accuracy | Time | Check on join (16 steps; Mac, PC) |
|---|---|---|---|---|
| `mnist-vae` (run 20261226-125501) | 0.694 at the start, 0.243 after round 1, best 0.1228 (round 19) | - | 61 s | 2.5e-6, 2.2e-6 |
| `mnist-moe` (run 20261226-125620) | best 0.0849 (round 7) | 97.8% | 79 s | 2.2e-7, 1.6e-7 |

Neither was compared with the RTX alone.

## Index writes, running sums and reductions (2026-12-26)

Single-layer training steps at realistic sizes, ms per whole step before and after (timed as `npm run bench` does, headless Chrome,
one run each; the last three are existing models, two runs before):

| Step | RTX 5080 | Mac M4 | What changed |
|---|---|---|---|
| STFT of 8 x 16,000 samples | 12.1 -> 1.1 | 72.9 -> 2.5 | `index_put`, `mean` |
| Graph network, 2,048 nodes, 16,384 edges | 5.5 -> 0.7 | 30.3 -> 0.6 | `index_put`, `mean` |
| Embedding, 8,192 words | 1.9 -> 0.5 | 14.6 -> 0.5 | `index_put` |
| `F.unfold`, 8 x 16 x 32 x 32 | 3.1 -> 0.6 | 12.0 -> 1.1 | `index_put`, `mean` |
| `cumsum`, 8 rows of 65,536 | 8.5 -> 1.1 | 10.2 -> 0.7 | `cumsum` |
| `cumsum`, one row of 1,048,576 | 85.5 -> 2.6 | 146.7 -> 2.1 | `cumsum`, `mean` |
| `grid_sample`, 8 x 16 x 32 x 32 | 1.4 -> 1.0 | 4.5 -> 2.2 | `scatter_add` |
| Sorting 32 rows of 4,096 | 1.5 -> 1.2 | 4.6 -> 1.2 | `scatter` |
| Conv3d, 4 x 16 x 8 x 32 x 32 | 6.4 -> 4.6-4.9 | 17.7 -> 14.3-15.7 | `mean` |
| CTC, 64 steps, batch 16 | 5.3-5.5 -> 7.1 | 4.3-5.1 -> 4.2 | nothing in the end: the same 2,287 kernels (RTX: noise) |
| `mnist-resnet`, batch 32 | 9.5-9.9 -> 6.9 | 18.6 -> 16.2 | `sum`, `mean` (BatchNorm) |
| `bench_mlp`, batch 16,384 | 31.3-31.8 -> 30.2 | 146.6 -> 146.1 | `sum` |
| `nanogpt-baby`, batch 12 | 2.6-2.9 -> 2.6-2.7 | 6.4-6.5 -> 6.5 | - |

`index_put` alone, ms per call before -> after (RTX; Mac): 50,257 x 384 with 4,096 entries 51.7 -> 0.25; 608 -> 1.6. All of
16,384 entries on one row: 1.97 -> 1.03; 14.4 -> 3.5. Character vocabulary (65 x 384, 768 entries): 0.028 -> 0.043; 0.17 -> 0.036.

What was tried and dropped: atomic adds (55 ms when every entry hits one row, RTX); lists in no fixed order (runs no longer repeat
exactly); partial sums laid out by output (`bench_mlp` 5% slower on the Mac: neighbouring threads read far-apart rows).

Left: convolution backward is 77-81% of the kernel time of `mnist-resnet`, `mnist-vae` and Conv3d. The iPhone was not measured.

## Convolutions as matmuls (2026-12-26)

Whole training steps before and after, ms (timed as `npm run bench` does, headless Chrome, one run each, nothing else on the GPU):

| Step | RTX 5080 | Mac M4 | Convolution kernels, forward + backward, RTX; Mac |
|---|---|---|---|
| `mnist-resnet`, batch 32 | 6.65 -> 2.31 | 16.2 -> 6.5 | 5.3 -> 1.0; 14.5 -> 4.7 |
| `mnist-vae`, batch 64 | 3.39 -> 1.25 | 5.5 -> 1.9 | 2.2 -> 0.25; 4.5 -> 1.0 |
| LeNet-5, batch 64 | 3.44 -> 0.54 | 5.1 -> 1.2 | 3.0 -> 0.15; 4.6 -> 0.7 |
| Conv3d, 4 x 16 x 8 x 32 x 32 | 4.75 -> 2.40 | 14.3 -> 5.7 | 2.8 -> 0.5; 11.8 -> 3.2 |
| `nanogpt-baby`, batch 12 (no convolution) | 2.56 -> 2.80 | 6.4 -> 6.5 | - |

`nanogpt-baby` runs the same shaders as before (its generated matmul code is byte for byte the same); a second run of the new code gave 2.55 ms on the RTX, so the difference is noise.

Single layers, ms per call (prototypes of the same kernels, one run): docs/superpowers/specs/2026-12-26-faster-conv-design.md. With 8 or fewer
channels the direct kernels stayed faster on both machines, and for depthwise layers by 5-10x. Without grouping pixels by their position in
the stride, a stride-2 input gradient takes 2-4x as long (128 channels: RTX 0.73 against 0.21, Mac 4.2 against 1.15).

Check on join against M3, Mac alone, 3 rounds: `mnist-resnet` 7.3e-8 over 3 steps (run 20261226-160500), `mnist-vae` 7.9e-7 over 16 (run
20261226-160526).

The iPhone was not measured.

## Matmul tile shapes (2026-12-30)

A sweep of 27 variants of the 64x64-tile kernel and its neighbours (tile 32 to 128 a side, 64 to 1,024 threads, K blocks of 8 to 64,
scalar or vec4 workgroup memory, inner loop rolled or unrolled), each timed on the distinct matmul shapes that make up most of a
step's matmul time (`nanogpt-char` b64, Baby GPT b12 to b192, `mnist-resnet` b32, `bench_mlp` b16384). Per-shape timings on the RTX
5080 moved by up to 20% between two runs of the same kernel, so only whole steps decided. Best variant on both machines: a 64x64 tile,
8 x 16 threads (each 8 rows by 4 columns of outputs), K blocks of 16, both pieces kept in workgroup memory as vec4 along the outputs,
each thread loading its own rows (columns). Its results equalled `tiled`'s bit for bit on every shape checked (each output summed in
the same order).

Whole steps, ms (median of 3, kernels alternated in one page, headless Chrome; the variant and `reg8` forced, prototype code):

| Step | RTX `tiled` | RTX variant | RTX `reg8` | Mac `tiled` | Mac variant | Mac `reg8` |
|---|---|---|---|---|---|---|
| Baby GPT b12 | 1.77 | 1.85 (+4.5%) | 2.24 | 5.94 | 5.45 (-8.2%) | 5.73 |
| Baby GPT b48 | 3.63 | 3.65 (+0.6%) | 4.35 | 21.68 | 19.43 (-10.3%) | 19.88 |
| `mnist-resnet` b32 | 1.68 | 1.61 (-4.1%) | 1.97 | 6.29 | 5.63 (-10.5%) | 6.07 |
| `bench_mlp` b16384 | 22.18 | 19.78 (-10.8%) | 23.71 | 168.7 | 145.6 (-13.7%) | 145.5 |
| `nanogpt-char` b64 | 119.0 | 110.8 (-6.9%) | 137.3 | 1,040 | 905 (-13.0%) | 908 |

What didn't help: 128-wide tiles (+13 to +32% on Baby GPT), 32x32 tiles, K blocks of 8 or 64, unrolling the inner loop, a 32-row
by 8-column thread layout. Chrome's bounds checks off (`--enable-dawn-features=disable_robustness`): within 4% on four models, the
size of the noise (not confirmed that the switch took effect). The iPhone was not measured.

Also fixed in the bench page: integer constants used as indices were all ones, so every entry of an index write went to one row;
they now spread over the rows they index (STFT step on the RTX: 4.2 -> 0.9 ms, the same code).

## iPhone 18 Pro Max: GPU neural accelerators, a spike (2026-12-30)

The A20 Pro's GPU has a matrix unit in each core, reached only through Metal 4 tensor ops (MetalPerformancePrimitives
`matmul2d`), not through WebGPU. A throwaway iOS app (not in git) timed one run of our `tiled` kernel ported to Metal against
`matmul2d` (64x64 tiles, 4 SIMD groups), each result checked on 256 outputs against a double reference:

| Matmul (M x K x N) | Ours, f32 | matmul2d f32 | matmul2d f16 in, f32 out | matmul2d bf16 in, f32 out |
|---|---|---|---|---|
| 768 x 128 x 512 (Baby GPT) | 1.32 TFLOP/s | 1.9x | 6.4x | 6.3x |
| 16384 x 384 x 1536 (`nanogpt-char`) | 1.49 TFLOP/s | 1.8x | 7.4x (11.0 TFLOP/s) | 7.4x |
| 16384 x 1536 x 384 | 1.46 TFLOP/s | 1.9x | 5.9x | 5.9x |
| 384 x 16384 x 1536 (a weight gradient, no split-K) | 1.37 TFLOP/s | 1.9x | 3.6x | 3.9x |

Largest error relative to the largest output: f32 3e-7 to 3e-6 (as ours), f16 2-3e-4, bf16 2e-3. f32 tensor ops gained about
as much on the Mac M4, which has no matrix units (2.2-2.5x; 0.6x on the weight gradient), so only 16-bit inputs seem to reach
the units. "Relaxed" f32 was less accurate than f16 (6-8e-4) and slower.

The same phone in Safari (our WebGPU runtime, `npm run bench`'s page, one job): Baby GPT b12 5.92 ms a step (the M4: 5.94),
`reg8` chosen (6.1 against 9.4 ms for `tiled`), matmuls (mm + bmm) 71% of the step. `nanogpt-char` was not measured.

Browser against native, the same kernels and shapes (2026-12-31): `matmulTiming` (device/tests/cases.js) times one matmul
in the browser as a bench call job; the app (v2) runs Metal ports of `tiled` and `reg8`, sizes baked in as our WGSL bakes
them. On the Mac M4, TFLOP/s in Chrome / native, for the four shapes above:

| Kernel | 768x128x512 | 16384x384x1536 | 16384x1536x384 | 384x16384x1536 |
|---|---|---|---|---|
| `tiled` | 1.26 / 1.32 | 1.49 / 1.52 | 1.48 / 1.52 | 1.23 / 1.28 |
| `reg8` | 1.37 / 1.41 | 1.77 / 1.80 | 1.75 / 1.80 | 1.57 / 1.61 |

WebGPU costs 2-5% against native code on the M4, so the tensor-op gains are what leaving the browser buys. A `reg8` port with its
accumulators in a looped array ran about 35% slower than Chrome's compile of the generated shader, so the port spells them out as
the generator does.

The iPhone 18 Pro Max in its browser (WebKit's WebGPU; one job each, `{"graph": "mm", "device": "iphone", "call": {"fn":
"matmulTiming", "args": [{"M": 768, "K": 128, "N": 512, "matmul": "reg8"}]}}` and so on), TFLOP/s, and the app's v1 `tiled` port:

| Kernel | 768x128x512 | 16384x384x1536 | 16384x1536x384 | 384x16384x1536 |
|---|---|---|---|---|
| `tiled`, browser | 0.61 | 0.67 | 0.69 | 0.55 |
| `reg8`, browser | 1.23 | 1.49 | 1.55 | 1.38 |
| `tiled`, native (app v4) | 1.27 | 1.47 | 1.46 | 1.37 |
| `reg8`, native (app v4) | 1.37 | 1.73 | 1.73 | 1.60 |
| matmul2d bf16 in, f32 out, native (app v4) | 8.52 | 11.26 | 8.85 | 4.97 |

Unlike the M4 in Chrome, `tiled` runs at less than half its native speed in the phone's browser; `reg8`, the kernel the phone
picks, loses 10-14%. So the browser itself costs little; the accelerators (16-bit inputs) are 3.6-7.6x the browser's `reg8`.
f32 "relaxed" tensor ops were erratic on the phone (5.9 TFLOP/s on one shape, 2.1 on another). The phone's timer is coarse:
the large shapes' browser times are whole or half milliseconds (about 4%).

Mixed precision, emulated in PyTorch on the RTX 5080: Baby GPT trained centrally (batch 12, AdamW as in
`configs/nanogpt-baby-lan.toml`) with every matmul's inputs rounded to f16 or bf16, forward and backward, sums and outputs in f32:

| Inputs | Best validation loss, 8,000 steps (seeds 0 / 1) | Best validation, 24,000 steps (seed 0) | Test, step 24,000 |
|---|---|---|---|
| f32 | 1.605 / 1.596 | 1.509 | 1.638 |
| f16 | 1.609 / 1.596 | 1.508 | 1.650 |
| bf16 | 1.608 / 1.595 | 1.506 | 1.636 |

f16 rounded 6% of the nonzero gradient values it saw to zero (no loss scaling), with no visible effect; bf16 none. Not
tested: federated rounds with such devices mixed with float32 ones, other models, and the check against M3 at a looser tolerance.

## The app's kernels on the Mac M4: what naga added (2026-12-31)

The app (M12) translates our WGSL to Metal with naga. As naga writes it, the code ran up to 7 times slower than Chrome's for the same
WGSL on the same Mac. Five causes, found by timing whole graphs in both, op by op, and then one kernel with one difference at a time
(naga's output against Chrome's own, from `--enable-dawn-features=dump_shaders`):

| Cause | Change in `ios/naga/src/lib.rs` | Effect |
|---|---|---|
| every loop guarded against running forever | off | `tiled` 1024x1024x1024: 0.20 -> 0.75 TFLOP/s |
| arrays inside a shader bounds-checked | off | 0.75 -> 1.41 TFLOP/s |
| a loop's counter copied before its exit test (`uint _e9 = k; if (_e9 < 64u)`) | the copy removed from the output | a 64-element sum: 8.5 -> 2.4 us |
| a branch per buffer read (zero when out of range) | the index clamped, as Chrome does | the same sum: 2.4 -> 1.7 us (Chrome: 1.7) |
| one thread zeroing 8 KB of workgroup memory for every tile | off, except for atomics | Baby GPT `tiled`: 7.0 -> 6.0 ms/step |

The third is Apple's compiler: with the copy it seems to run the loop's reads one after another; no change to checks, math mode
or storage mode helped while the copy was there. Metal's relaxed math gained nothing, so the app keeps IEEE math. What the
switched-off safeguards covered was read through: indices into `ta`, `tb`, `acc`, `part`, `ks` and `rot` are in range by
construction, every loop ends, and `ta`, `tb` and `part` are written before they are read. All kernel families still match M3.

ms/step on the Mac (100 steps or fewer after a warm-up, one run each; "before" has the first two changes only):

| Step | App before | App now | Chrome |
|---|---|---|---|
| Baby GPT b12, `tiled` | 6.91 | 6.19 | 5.99 |
| Baby GPT b12, `reg8` | 7.57 | 5.92 | 5.73 |
| Baby GPT b12, bfloat16 tensor ops | 6.08 | 5.55 | - |
| LeNet-5 b64 | 1.59 | 1.09 | 1.04 |
| `mnist-resnet` b32 | 7.17 | 6.29 | 6.27 |
| mixture of experts | 1.26 | 0.99 | 1.03 |
| VAE | 2.23 | 1.90 | 1.78 |
| CTC | 3.23 | 2.84 | 3.04 |
| FFT operator | 3.06 | 2.73 | 3.12 |
| `bench_mlp` b16384, `tiled` / `reg8` | 169.6 / - | 166.6 / 144.5 | 168.6 / 144.3 |

So on the Mac the app now runs float32 graphs at Chrome's speed, not faster; its gain there is the bfloat16 matmuls (3.08
TFLOP/s at 1024x1024x1024 against 1.70 for `reg8`), 6% of a Baby GPT step. The iPhone was not measured.

The browser path was checked for the same kind of loss. Chrome's own safeguards off (`disable_robustness`, `disable_workgroup_init`)
gained at most about 3% on eleven graphs on the RTX 5080 and on four on the Mac. Each op's time against the bytes it
touches: the ops far from memory speed are sorting, `index_put` with many repeats per row (the `unfold` test graph) and, on the
RTX, sums into few outputs (`mnist-resnet`: 0.37 ms of a 2.0 ms step, no faster than the M4). None has a cause like the app's.

`npm run bench` could reset the GPU: its "slowest kernels" list repeated each kernel alone, and the linking kernel of an indexed write
(`index_put#links`), repeated without the one that clears the lists, makes a list that never ends. It now repeats a node's kernels together.

## Full speed on the PC and the Mac? (2026-12-31)

Each kernel forced, alternating in one page (median of 3 runs, headless Chrome, both machines otherwise idle), and what `auto`
picked in 3 loads, under the rule that `reg8` must be 5% faster:

| ms/step | RTX `tiled` | RTX `reg8` | RTX `auto` | Mac `tiled` | Mac `reg8` | Mac `auto` |
|---|---|---|---|---|---|---|
| Baby GPT b12 | 1.63 | 2.07 | `tiled` | 5.86 | 5.66 (-3.5%) | `tiled`, the slower one |
| `mnist-resnet` b32 | 1.58 | 1.87 | `tiled` | 6.08 | 5.84 (-3.9%) | `tiled`, the slower one |
| LeNet-5 b64 | 0.34 | 0.42 | `tiled` | 1.01 | 1.11 | `tiled` |
| mixture of experts | 0.60 | 0.85 | `tiled` | 0.81 | 1.25 | `tiled` |
| VAE | 0.65 | 0.83 | `tiled` | 1.70 | 1.84 | `tiled` |
| `bench_mlp` b16384 | 21.0 | 22.8 | `tiled` | 168.8 | 145.2 (-13.9%) | `reg8` |
| `nanogpt-char` b64 | 113.2 | 129.5 | `tiled` | 1,037 | 908 (-12.5%) | `reg8` |

The median times `auto` measured repeated within about 2%, and the gap between the kernels within 1 point, so the rule is now 2%. Remembered choices made under
another rule are timed again (the margin is part of the key).

The Mac's native client (`wgdt-join`, bfloat16 matmuls) against Chrome there, ms/step (2 runs):

| Step | Chrome, best kernel | Native, `reg8` | Native, bfloat16 |
|---|---|---|---|
| Baby GPT b12 | 5.66 | 5.83, 5.93 | 5.48, 5.49 (-3%) |
| `mnist-resnet` b32 | 5.84 | 5.79, 5.96 | 6.06, 6.12 (its convolutions on `tiled`) |
| `bench_mlp` b16384 | 145.2 | 144.9, 144.0 | 97.3, 97.4 (**-33%**) |
| `nanogpt-char` b64 | 908 | 905, 905 | 672, 672 (**-26%**) |

Real runs, host on the PC, PC (Chrome) + Mac, 4 rounds of 15 s, with the new rule (first round left out; one run each):

| Run | PC ms/step | Mac ms/step | PC / Mac GPU busy | Mac steps per round |
|---|---|---|---|---|
| Baby GPT, Mac in Chrome | 1.66 | 5.74 (`reg8`) | 96% / 94% | ~2,500 |
| Baby GPT, Mac native | 1.68 | 5.39 | 95% / 91% | ~2,650 |
| `nanogpt-char`, Mac in Chrome | 112 | 910 (`reg8`) | 71% / 59% | 12-13 |
| `nanogpt-char`, Mac native | 112 | 676 | 74% / 61% | 17 |

So live steps take what the benchmark says. What is left is between steps: about 5 s of each `nanogpt-char` round (packing and
sending 22 MB, the Mac's probe, both uploads, averaging), which weighs twice as much here as with the config's 30 s rounds.

Two bugs turned up. The native client failed its `nanogpt-char` check although its losses were fine (2.8e-4 against 1e-3): in a round of 5 to 16
steps, the host compared its final weights with M3's after 4 steps. And it timed `tiled` against `reg8` when neither runs
and remembered the answer for float32 runs. Both fixed: a repeat passed (6.5e-5) and its graph loaded in 1 s instead of 10.

With the new rule `auto` picked `reg8` in 3 of 3 loads for both models on the Mac. The gain there is small: 3.0% for Baby GPT and 1.4% for
`mnist-resnet` in that later, single run.

## Time between rounds (2027-01-01)

Where the PC's GPU time goes in a sync round of `nanogpt-char` (PC in Chrome + the Mac's native client, host on the PC, 15 s rounds), from
timers around the host's steps. Old and new host code ran one after the other, with the join check cut to 2 steps so it was over before
the rounds compared. One run each, round 3:

| | Before | After |
|---|---|---|
| Round length | 17.9 s | **15.6 s** |
| PC steps in it (probe included) | 123 | 126 |
| PC steps per second | 6.9 | **8.1 (+18%)** |
| PC GPU busy | 78% | 89% |
| Mac GPU busy | 64% | 74% |
| Packing the weights (round to float16, encode, compress) | 1.5 s | 1.1 s (0.8 s in round 4) |
| The PC between its probe and its job | 1.7 s | 0.1 s |

Two causes, both in the host:
- **The evaluation of the round before started together with packing the new weights** and took the CPU. Packing takes 0.71 s alone and
  1.28 s next to an evaluation (side by side, 3 repeats each). The evaluation now starts when the round's first probe is over.
- **Chunks went out once every probe was in,** so the PC waited for the Mac's. Each device now gets its chunk after its own probe.

With the usual 16-step join check, which uses the CPU through the first minute or two of a run, rounds 2 and 3 went from 19.2 and 19.4 s to 17.1 and 16.9 s
(+13% PC steps per second). Round 4 repeats the table: 6.9 against 8.1 steps per second. The config's 30 s rounds should gain about half as much (not
measured). Baby GPT gains almost nothing: its PC was busy 95% of the time before and 96% after. All checks passed.

## A third matmul kernel (2027-01-01)

The best variant of the tile-shape sweep above is now a third kernel, `reg8x4` (`device/kernels/matrix.js`: 16 x 8 threads, each 8 rows
by 4 columns of outputs, vec4 workgroup memory). `auto` times all three as whole steps in rounds when a graph loads and keeps `tiled`
unless another kernel is at least 2% faster in the median and faster in 7 of 10 rounds; of those, the largest gain wins.

Whole steps, ms (median of 3, each kernel forced, in turn in one page, headless Chrome), then the kernel `auto` picked in 3 loads and its
load time:

| Step | RTX `tiled` | RTX `reg8` | RTX `reg8x4` | RTX `auto` | Mac `tiled` | Mac `reg8` | Mac `reg8x4` | Mac `auto` |
|---|---|---|---|---|---|---|---|---|
| Baby GPT b12 | **1.63** | 2.04 | 1.69 | `tiled` 3/3, 1.5 s | 5.87 | 5.69 | **5.40 (-7.9%)** | `reg8x4` 3/3, 1.9 s |
| `mnist-resnet` b32 | 1.60 | 1.86 | **1.54 (-4.0%)** | `reg8x4` 3/3, 1.3 s | 6.10 | 5.91 | **5.50 (-9.8%)** | `reg8x4` 3/3, 1.8 s |
| `bench_mlp` b16384 | 21.2 | 22.9 | **19.6 (-7.6%)** | `reg8x4` 3/3, 2.5 s | 167.0 | **144.5** | 145.7 | `reg8` 3/3, 4.8 s |
| `nanogpt-char` b64 | 111.8 | 128.5 | **105.6 (-5.6%)** | `reg8x4` 3/3, 3.9 s | 1,037 | **908** | 915 | `reg8` 3/3, 18.5 s |

`auto` picked the fastest kernel in all 24 loads. The gains on the RTX are a little below the sweep's (5.6% against 6.9% on `nanogpt-char`). On the
Mac, `reg8x4` is the new best for the two smaller models: 5% faster than `reg8`, its previous choice.

Live, `nanogpt-char` with the PC and the Mac in Chrome (4 rounds of 15 s): the PC ran `reg8x4` at 109 ms a step (110-116 with `tiled` in the runs of
"Time between rounds"), the Mac `reg8` at 909. Both join checks passed. The first round took 30 s: the Mac timed three kernels on 1 s steps. The Mac's
`npm test` kernel files pass with `reg8x4` except its two known failures (docs/issues.md), and the Swift suite passes (73 of 73). The iPhone is not
measured.

## Does the Mac help the RTX? `nanogpt-char` again, and streaming (2027-01-01)

The 2026-12-25 comparison above, repeated with the faster Mac and host: `configs/nanogpt-char-lan.toml` with dropout 0.2,
`val_fraction` and `test_fraction` 0.05 and `window_stride` 8 as then, `scripts.lan_series`, 6-minute runs in the order PC alone, then
(sync, streaming) twice with the Mac, then PC alone. The PC in Chrome (`reg8x4`, 111 ms a step), the Mac in its native client
(`wgdt-join`, 706-725 ms). Sync uses the config's 30 s rounds; streaming `fragments=2` with 15 s rounds, so both send about as many
bytes a minute. Host on the PC. Runs: `runs/char-help/`. No drops; every join check passed.

| | PC alone (2 runs) | PC + Mac, sync (2) | PC + Mac, streaming (2) |
|---|---|---|---|
| Steps in 6 min (PC + Mac) | ~3,000 | ~3,000 + ~440 | ~3,025 + ~500 |
| Validation loss 1.50 reached after | 191 / 187 s | 220 / 213 s | 184 / 199 s |
| ... 1.45 | 253 / 218 s | 251 / 244 s | 229 / 229 s |
| ... 1.40 | 284 / 312 s | 345 / 307 s | 289 / 304 s |
| Best validation loss (in 6 min) | 1.381 / 1.382 | 1.381 / 1.370 | 1.379 / 1.380 |
| Test loss at that round | 1.547 / 1.559 | 1.550 / 1.549 | 1.545 / 1.546 |

What it shows:
- **The Mac no longer slows the RTX down, but it doesn't speed it up either.** The two PC-alone runs differ by 35 s to 1.45, more than any
  gap between the setups. In December the pair was 0.9 min behind to 1.45; the Mac now does 13% of the steps (10% then).
- **Streaming is the best of the three by a little:** 229 s to 1.45 in both runs, against 218-253 s alone, within the noise. Its
  first evaluations are high (3.5 after round 1), from the global model's lag (docs/issues.md, streaming).
- **Every run still improved at 6 minutes** (each best is its last round), so the best loss reachable isn't measured here; the
  December runs' best came at round 12-13 (6-7 min), after which they overfit.
