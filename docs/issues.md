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
- Later (more-ops sub-project): with a stateful optimizer like Adam, is optimizer state averaged across devices
  like the weights, reset each round, or kept per device? Averaging it roughly triples transfer for Adam.

**M4 Kernels / M5 Runtime**
- Plan for growing the op set: each new model's trace lists the ops it needs; missing ones become new kernels
  with torch-generated expected outputs. (First 21 ops: see spike results in assumptions.md.)
- Measure later: at what model size does a laptop or phone run out of GPU memory?
- **CNN kernels are direct** (one thread per output element, no tiling or shared memory). Convolution backward's
  weight gradient loops over every sample and position per weight, so it gets slow as layers grow. Measure
  GPU ms/step on the mnist-cnn LAN run; tiled kernels are sub-project 4.
- Check once running: how much does Chrome slow a worker's WebGPU work when its tab is hidden? (Sizing absorbs it either way.)
- Mac dev setup needs Node 20+ (brew node@20 is keg-only: add its bin to PATH), Google Chrome, and a `.venv` with torch 2.13.0 + numpy + aiohttp + cryptography + pytest (Homebrew Python refuses system pip installs, PEP 668).

**M7 Coordinator**
- Evaluation, averaging and checkpoints run on the server's event loop. Fine for the spiral MLP; for bigger models
  move them off the loop, or the 5 s heartbeat could miss while the host is busy.
- Measure on real hardware: how much do fast devices idle waiting for the slowest probe each round?
- **Full verification checks cost CPU time:** M3 takes 0.26 ms per spiral step on the PC (about 6 s for a 24k-step
  chunk, three times a 2 s round). They run on one worker thread, so with bigger models (MNIST CNN) or many devices
  they can fall behind. Options then: parallel workers, checking a sample of steps, or a larger K.
  Measured errors (research data), LAN run 2026-11-08, 12 rounds, all checks passed: quick checks max 1.2e-6 on the
  RTX 5080 and 1.8e-7 on the Apple M4; join checks (3 and 37 steps) 2.4e-7 and 1.1e-7; a periodic full check of
  10,637 steps on the M4: 8.8e-6. Well inside the 1e-4 tolerance.
- **Sizing takes ~3 rounds to settle, not 1** (PoC criterion 3 says "from round 2"). LAN test 2026-11-08: round times
  within 20% of each other from round 4 (then 1.01-1.09×), and 3 rounds after a device rejoins. Cause: a device's first
  probe includes downloading and compiling the graph (~0.2-0.4 s against ~5 ms later), so the first fit overestimates
  the per-sample cost and rounds 2-3 get chunks that are too small. Options: leave the first probe out of the timing
  fit (size round 2 from a fixed small chunk), or warm the graph up before the first probe. Needs a decision.
  Update (5b planning, from the three LAN runs' logs): warm-up alone wouldn't reach round 2. Even a warm one-batch
  probe (5-25 ms) is mostly network time, so sizing from it alone gives round 1 a tiny chunk (7-37 steps), and round 2's
  fit from probe + that tiny chunk is still poor. Per-step GPU time also drops on long chunks (one device: 0.17 ms per
  step at 1,135 steps, 0.08 ms at 23,694), so even round 3 comes out small. A different first-round rule is needed,
  e.g. using the device's reported GPU time to separate compute from network (changes the decided sizing model).
- **One slow probe can overshoot a chunk to the step cap.** LAN run 2026-11-08 (5b), Mac round 3: the probe took 123 ms
  (usually ~28 ms), close to the previous 931-step chunk's 131 ms, so the fit gave ~1e-6 s per sample (real ~9e-6) and
  sized the chunk at the 65,536-step cap; the round took 4.9 s against the 6 s deadline (2 s target). Round 4 was back
  to normal. Options: cap the per-round growth of a chunk (e.g. ×4), or sanity-check the fitted per-sample cost against
  the device's GPU time. Same decision area as the sizing item above.

**M10 Data pipeline**
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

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
