# Issues (open questions and risks)

Answer one, then record the answer in [assumptions.md](assumptions.md) and delete it here.
Module numbers (M1–M11) refer to [plans.md](plans.md).

## Top-level (answer first, they shape everything)

## Contracts
**Protocol spec (M6)**
- Exact fields for each control message (written when drafting the protocol spec).
- Later, not for the proof of concept: resumable transfers (HTTP Range), compression (float16, weight deltas), WebTransport for control.

## By module
**M2 Exporter**
- Plan for growing the op set: each new model's trace lists the ops it needs; missing ones become new kernels
  with torch-generated expected outputs. (First 21 ops: see spike results in assumptions.md.)
- Measure later: at what model size does a laptop or phone run out of GPU memory? Data point: `nanogpt-char` at
  batch 64 × 256 plans 4.1 GB (docs/benchmarks.md); the iPhone ran a 616 MB step.
- **Convolution kernels are still direct** (one thread per output element; matmul is tiled since 2026-11-10).
  Convolution backward's weight gradient loops over every sample and position per weight. LeNet-5 on the RTX 5080
  gains only 1.4x from batch 8 to 64 because of it (docs/benchmarks.md). Tile it when a CNN's speed matters.
- **Matmul tile size per GPU is untuned.** The 64x64 tile gives 6,811 GFLOP/s on the RTX 5080 and 1,114 on the
  M4 (target 400: met), 153 on the iPhone. Unmeasured on the Intel GPUs; the constants are at the top of
  `device/kernels/matrix.js`.
- **Softmax is one thread per row.** In `nanogpt-char` the 6 attention softmaxes (256-wide rows) are the slowest
  kernels, ~4.1 ms each, ~13% of a 189 ms step on the RTX 5080. A workgroup per row (shared-memory max and sum) would
  cut that; longer contexts make it worse.
- **`index_put` (embedding backward) scans every index for every output element.** Fine for 65 characters; a
  50k-token vocabulary would make it slow. Sort or atomically accumulate when a big vocabulary arrives.
- **Small transformers are kernel-bound:** `nanogpt-baby` runs 655 kernels for 4 GFLOP per step (864 GFLOP/s).
  Fusing more (layer norm, AdamW's update chain per tensor) would help small models most.
- **Long steps and the Windows GPU watchdog.** Steps per command buffer now shrink with the graph's kernel count
  (`stepsPerSubmit`: 64 for small graphs, 1 for graphs of 8,192+ kernels), but a single long step (a big model on a
  slow GPU) is still one submit. Untested on slow GPUs; if a device is lost, split a step across submits.
- Check once running: how much does Chrome slow a worker's WebGPU work when its tab is hidden? (Sizing absorbs it either way.)
- Mac dev setup needs Node 20+ (brew node@20 is keg-only: add its bin to PATH), Google Chrome, and a `.venv` with torch 2.13.0 + numpy + aiohttp + cryptography + pytest (Homebrew Python refuses system pip installs, PEP 668).

**M5 Runtime**
- **Mac-only test failures** (2026-11-11, also on the older `main`, not from the reg8 fix): in `npm test` on the M4,
  (1) fused and unfused `gpt_tiny_adamw`/`gpt_tiny_muon` differ by ~2e-6 on near-zero `c_attn.bias` gradients (the
  1e-6 relative tolerance is tighter than float noise there?), and (2) `log_softmax` of a row filled with float32 min
  gives 0, not -log(4) (softmax per row on Metal). Open: is (2) a real Metal bug in `reduce.js`'s row kernel? A fully
  masked row doesn't occur in causal attention, but Hugging Face-style masks can make one.
  Also in pytest on the Mac (2026-11-13, on `main` too): `test_kernel_cases.py::test_mnist_env_fixture_matches_record`
  recomputes the full-size MNIST probe on the CPU and compares it with the PC's recording at atol 1e-6; ARM PyTorch
  rounds the 784x128 matmuls differently (probably float noise, not checked node by node).
- **Matmuls leave fast GPUs idle at small batches** (2026-11-11): split-K now covers weight gradients
  (docs/benchmarks.md, "Split-K"). Open: forward shapes with 24 tiles (768x128 outputs) still run at ~2.5 TFLOP/s on the
  RTX (smaller tiles?); on the Mac the kernel itself tops out at ~1.45 TFLOP/s; a parallel `sum` for bias gradients
  and split-K partials (the Mac's `sum` group grew 0.26 -> 0.64 ms with split-K).
- **Load time of the first matmul choice** (2026-11-12): the kernel is now reported in `probe_result` and remembered
  per graph and GPU (docs/benchmarks.md, "Matmul kernel in run logs"), so only a device's first load of a graph times
  it: ~2 s on the iPhone at Baby GPT b12 against a forced kernel, 3-4 s at b48, +0.7 s on the RTX and the Mac at b12.
  A long step is not bounded by the 8 s budget: 6 pairs are still timed (a 7 s phone step would take ~85 s). Open:
  time fewer pairs when a step is long. `node device/join.js` starts a fresh browser profile, so a headless Mac re-times
  every time it joins.
- **Short or strided softmax rows unmeasured** (2026-11-11): one 64-thread workgroup per row leaves most threads idle
  for rows of 10 (MNIST/LeNet `log_softmax`) and reads a non-last dim with a stride. Not measured; if slower, keep
  one thread per output for short rows.

**M7 Coordinator**
- **The GPT browser test can miss its first-probe deadline** (once, 2026-12-25, RTX 5080): both Chrome clients took more
  than the 6 s that `configs/gpt-e2e.toml` allows for round 1's probe, so both were dropped and the test failed; run
  alone right after, it passed. Probably shader compile time with a cold cache (not measured). If it recurs, raise
  `deadline_factor` there.
- **Baby GPT overfits tiny-Shakespeare** (2026-11-12, docs/benchmarks.md "Learning-rate schedule and overlapping text
  windows"): the test loss is best at ~1.50 around 15 epochs (round ~40 on the LAN) and rises after. Open: stop at
  the best round (keep the best checkpoint), dropout (needs random numbers in the graph), or a bigger model.
- **Slow devices in sync rounds** (simulated 2026-11-11, Baby GPT, sync): phones ~7.6x slower than an M4 make
  averaging worse even when they behave (2 Macs + 2 phones: loss 1.432 at 90 s, 2 Macs alone 1.418, 17% slower to
  1.5): their short jobs' results take a share of the average from the Macs'. Erratic phones (slowdowns, 1 stall in 5
  jobs) made it 3x slower to 1.6, from rounds waiting out the 15 s deadline. FedNova and keeping optimizer state didn't
  help (future.md). Open: leave out or down-weight devices much slower than the fastest, or that keep missing
  deadlines, and/or a shorter deadline (simulate first); check on the LAN that the iPhone hurts sync.
- Evaluation, averaging and checkpoints run on the server's event loop. Fine for the spiral MLP; for bigger models
  move them off the loop, or the 5 s heartbeat could miss while the host is busy. Best-round weights are written
  there too, on every improvement (nearly every early round): 3.3 MB for Baby GPT, 43 MB for `nanogpt-char`.
- Measure on real hardware: how much do fast devices idle waiting for the slowest probe each round?
- **Full verification checks cost CPU time:** M3 takes 0.26 ms per spiral step on the PC (about 6 s for a 24k-step
  chunk, three times a 2 s round). They run on one worker thread, so with bigger models (MNIST CNN) or many devices
  they can fall behind. Options then: parallel workers, checking a sample of steps, or a larger K.
  Measured errors (research data), LAN run 2026-11-08, 12 rounds, all checks passed: quick checks max 1.2e-6 on the
  RTX 5080 and 1.8e-7 on the Apple M4; join checks (3 and 37 steps) 2.4e-7 and 1.1e-7; a periodic full check of
  10,637 steps on the M4: 8.8e-6. Well inside the 1e-4 tolerance.
- **Join checks on big models take minutes.** M3 runs a `nanogpt-char` step (batch 64, AdamW) in ~3 s at 4.5 GB
  peak on the PC, after freeing values past their last reader (2026-11-10; 7.4 GB → 1.7 GB at batch 16). A device's
  first 30 s GPU round is ~150 steps, so its join check takes ~8 minutes in the background, and stopping a run waits
  for queued checks. Join checks are decided as always on; options when this bites: check the probe plus the first
  K steps, or let a config turn join checks off. Quick checks and evaluation now run off the event loop.
- **Host work after the uploads is ~40% of a `nanogpt-char` round** (2026-11-16, LAN A/B, docs/benchmarks.md
  "Lossless coding of float16 transfers"): with 30 s rounds a round takes ~55 s; ~22 s of it comes after the last
  upload, as each device's quick check (6.6-8.3 s) runs after the previous one's, then evaluation (~6.3 s). The host
  was the Mac, which was also training. Open: run the quick checks in parallel or as each upload lands (not after
  the round's last), evaluate while the next round trains, or check a sample of devices per round.
- **Sizing: first rounds.** A device's first chunk is now sized from the probe's GPU time (assumptions.md, sizing
  model), so chunks should be full size by about round 3 (PoC criterion 3 says "from round 2"; the growth cap holds
  round 2 back on purpose). Not yet confirmed on a LAN run. Still open: a device that stalls and comes back is
  sized from its slow probe and climbs back over several rounds (LeNet-5 LAN run: the iPhone took five).

**M10 Data pipeline**
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

**Live verification (M3 on the LAN)**
- **One failed full check on the LAN** (2026-11-11, docs/benchmarks.md "LAN series"): Windows job 30 of an async run,
  1,563 AdamW steps, error 0.40 (limit 0.05; other ~1,500-step Windows jobs 1.5e-4 to 5e-4). Its quick check passed
  (1.5e-7), its losses look normal and the global loss kept improving. Not reproducible from the logs: the start
  version (9) and the device's upload aren't saved, and an M3 replay of the run drifts too far by version 9 (AdamW
  amplifies float differences) to stand in for them. Open: a rare GPU error (e.g. a race in the chunk-part pipeline)
  or AdamW sensitivity on that chunk? Saving a failed check's inputs and the first step where the device's losses
  leave M3's would tell.
  Recurring (2026-11-12): run 20261112-001450, all 3 Windows full checks failed (2,820-2,860 steps, errors 0.06-0.41);
  run 20261112-192139 (dropout 0.2), 1 of 3 (2,760 steps, 0.34). Every failure is a Windows job of ~1,500 or more
  AdamW steps; the Mac's 600-800-step jobs always pass.
  Float16 run (2026-11-14, `weights = "float16"`, run 20261114-125117-baby-f16-quick, docs/benchmarks.md "Float16
  transfers"): both Windows full checks failed, the join check (1,028 steps, error 0.064) and the periodic check
  (6,664 steps, error 0.548); the Mac's and iPhone's four full checks passed (1.9e-4 to 3.5e-4). The 1,028-step
  failure is shorter than the earlier ones. Open: does float16 change the Windows failures? Not shown to be
  float16-related, not ruled out; a float32 against float16 run on Windows alone would tell.
  Short jobs too (2026-11-16, LAN A/B of `compress_uploads`, docs/benchmarks.md "Lossless coding of float16
  transfers"): on `nanogpt-char` all four Windows join checks failed at 52-138 steps (errors 0.27-0.56), with and
  without gzip, while the Mac's 13-16-step join checks gave 7.6e-5; on Baby GPT the four Windows periodic checks
  failed (~9,200 steps, 0.82-0.88) and two of four join checks (1,154-1,705 steps). The Mac's Baby GPT errors also
  grow with steps (494 steps 3.5e-3, 1,028 steps 0.033).
  **Answered for `nanogpt-char` (2026-11-16, runs in `runs/rtx-check/`): not a GPU fault; the full check can't tell
  devices apart after ~25 steps of this model.** The PC alone passed every short join check (5, 6, 12, 17 steps:
  6.2e-5 to 1.0e-4); the Mac alone failed a 56-step one (0.375), as the PC does. Replaying that job twice in M3, the
  second time from start weights nudged by one float32 rounding step (x(1 + 2^-24 randn)), gives the same curve with
  no GPU at all: 3e-5 to 1.5e-4 up to step 24, 8.6e-4 at 25, then a loss spike at step 27 (3.31 in one replay, 3.87
  in the other, 3.72 on the device) and 0.146 at step 30, 0.342 at 40, 0.492 at 55. Before the spike the device's
  losses agree with M3's to ~1e-5. lr 1e-3 with no warmup is unstable this early, so any float difference is
  amplified. Baby GPT's long-job failures are probably the same thing (not yet shown).
  Open: a full check that still means something here, e.g. compare the losses over the steps before M3's own
  nudged replay leaves the exact one, or check the first K steps of a long job; and an lr warm-up, which might also
  avoid the spike (nanoGPT warms up over 100 steps).

- **The iPhone trained on wrong matmuls while it ran `reg8`** (2026-11-11, closed): every live check of the phone
  failed (errors 0.067-1.06) from the robust matmul choice on, because reg8 raced on WebKit. Fixed in
  `device/kernels/matrix.js`; LAN run 20261111-235606 passes every iPhone check (docs/benchmarks.md, "reg8 race on
  the iPhone"). Runs from earlier on 2026-11-11 where the phone may have picked reg8 were not re-checked. Lesson: run a
  phone M3 check (a bench `call` job) after kernel changes, not only timings.
- **An iPhone download failed twice** (2026-11-11, run 20261111-235606, round 2): `hash_mismatch` "object ... failed
  twice (Load failed)" on its first probe; it rejoined at once and trained normally. Open: a fetch the phone drops
  right after switching pages, or a server-side problem? Watch for it in later phone runs.

**Network (M6/M10)**
- **Weights are ~85% incompressible and are what a job waits for** (docs/benchmarks.md, "Network"): 37 MB down and
  43 MB up per `nanogpt-char` job. Lossless options are used up; the remaining levers change what travels (float16
  or quantized deltas, fewer devices per update, peer-to-peer sharing) and are parked in future.md.
- **The weights cache rarely hits** with same-length jobs and `buffer` ≤ the device count (0-2 hits per run): an
  update lands during nearly every job. On the LAN with `buffer` 4 it hit 12/22 jobs (2 devices) and 6/19 (3 devices)
  (docs/benchmarks.md, "LAN: sync vs async"). Open: is a larger `buffer` worth it for the skipped downloads, given what
  it does to convergence?
- The Python test client (`tests/host/netclient.py`) can't run graphs with constants or optimizer state, so network
  tests use SGD models; GPT runs over the network are covered by the Chrome end-to-end test only.

**Async mode (M7)**
- **Async with AdamW was 2x slower than sync in simulation** (baby GPT, docs/benchmarks.md) while async beat sync
  on LeNet-5 (SGD) by 1.3-2.4x. Open: does the LAN show the same? Which staleness rule or buffer size fixes AdamW?
- The comparison profiles' Intel speed and fixed costs are assumed; LAN runs of `configs/*-async.toml` against
  their sync configs are the next measurement.

## Risks
- `make_fx` / core ATen decomposition APIs aren't fully stable, so the graph can change between torch versions.
- Browser GPU limits (buffer size, workgroup limits) vary by device and may cap model and chunk size.
- Chrome slowing down background tabs could stall training on a device that isn't in view.
  - Partly handled (2026-11-08): the device page keeps the screen on with the Screen Wake Lock API, so a phone's
    auto-lock no longer hides the page. Switching apps or tabs still pauses training (that round is dropped and the
    device rejoins next round). Seen on an iPhone (Chrome on iOS): one drop in 25 rounds before this change.
- Data transfer becomes the bottleneck as datasets grow (spiral is tiny, MNIST is ~11 MB).
  - Partly handled (2026-11-09): gzip on bulk downloads and chunk parts prefetched while training (assumptions.md,
    "Moving less data"). MNIST MLP LAN run before it: GPUs 8-25% busy, about 7-8k images per device per round; after: pending.
  - Scaling simulation (2026-11-08): calibrated from the 30-round Mac + PC LAN run (it matches that run within a few
    percent) and host benchmarks, using the real chunk sizing.
    - Every training step ships its samples: 96 B per step for spiral, about 2.2 MB per device per round. Throughput
      can't beat host link ÷ 12 B per sample (about 9.6M samples/s on wired gigabit).
    - Total throughput peaks at about 7× the 2-device run on a 25 MB/s link (around 64 devices), 14× at 60 MB/s and 24×
      on gigabit (around 256 devices). Beyond the peak, more devices make it slower.
    - Each device's GPU is busy only 60% of the round at 16 devices and under 30% at 128. The rest is waiting for the
      slowest device and for downloads.
    - MNIST samples are 65–260× bigger than spiral's, so a few devices could saturate the link. Options to weigh before
      MNIST: u8 pixels, or caching the dataset on devices (changes the decided "host holds the full dataset").
- Host work per device is serial and grows with N (same simulation).
  - Fixed by build step 5e: about 15 ms per device per round went to writing each job's sample list and each result's
    losses into `events.jsonl` as JSON. They now go to binary files from a background thread: about 0.4 ms per device
    on the event loop, and about 0.8 MB per device per round on disk instead of 1.3 MB.
  - Fixed (2026-11-08): the object store pruned by scanning every entry on each `put`, a cost growing with N²
    (0.26 s per round at 1024 devices). It now prunes once per round.
  - Fixing both keeps rounds near 2.5 s up to 512 devices and gives about 39× the 2-device throughput on gigabit
    (otherwise 7.8 s rounds and 21×).
  - Full checks replay about 0.26 ms per step on the host CPU (about 6 s per median chunk) and may contend with the
    event loop for the GIL; not modeled.
