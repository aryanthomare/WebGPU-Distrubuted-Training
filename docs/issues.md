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
- **Deep BatchNorm networks amplify float noise.** Moving ResNet-50's input by one rounding step changes a training step's
  update by about 3% (batch 2; MnasNet 2%, GoogLeNet 0.3%), so a GPU can differ from M3 that much without a fault. The
  coverage tests compare only the losses of deep networks, and a run's check on join may need a wider tolerance for them.
  Seen on the RTX 5080 (2026-12-25): `mnist-resnet`'s check on join was 0.0085-0.010 off, limit 1e-4. One ReLU input of
  25,088 sat so close to 0 that rounding flipped its sign, which switches that pixel's gradient on or off. M3 against M3
  with its means off by 2e-6 (the GPU's rounding there) drifts the same way: losses by up to 3e-3 in 6 steps, a round of
  53 steps' weights by 0.4-0.5. Both ResNet configs check only the
  first 3 steps, within 3e-3 (the RTX is 3e-4 off there).
- **AlexNet and VGG need single buffers of 144 and 392 MiB,** which some phones refuse (WebGPU's default is 128 MiB).
- **When a convolution runs as a matmul is tuned on two GPUs** (2026-12-26): at least 16 channels, on the RTX 5080 and the Mac M4
  (`TILES`, `SPLIT` and `BLOCKS` in `device/kernels/conv.js`). Not measured on the iPhone or an Intel GPU. An image with more than
  4.19M positions over the batch still takes the slower direct kernels.
- **Matmul tile size per GPU** (swept 2026-12-30, docs/benchmarks.md "Matmul tile shapes"): the best variant is built as a third
  kernel, `reg8x4` (2027-01-01, "A third matmul kernel"), and `auto` takes it where it is faster. Unmeasured and unchecked on the
  iPhone (run a `check reg8x4` call job there) and on the Intel GPUs. Load-time timing now runs three kernels: about 6 s more for
  `nanogpt-char` on the Mac (18.5 s), estimated from its step times.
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
  gives 0, not -log(4) (softmax per row on Metal), and (3) `sin(100)` is 2.4e-6 off (seen 2026-12-26, older code too). Open: is (2) a real Metal bug in `reduce.js`'s row kernel? A fully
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
- **Baby GPT overfits tiny-Shakespeare** (2026-11-12, docs/benchmarks.md "Learning-rate schedule and overlapping text
  windows"): the test loss is best at ~1.50 around 15 epochs (round ~40 on the LAN) and rises after. Open: stop at
  the best round (keep the best checkpoint), dropout (needs random numbers in the graph), or a bigger model.
- **Slow devices in sync rounds** (simulated 2026-11-11, Baby GPT, sync): phones ~7.6x slower than an M4 make
  averaging worse even when they behave (2 Macs + 2 phones: loss 1.432 at 90 s, 2 Macs alone 1.418, 17% slower to
  1.5): their short jobs' results take a share of the average from the Macs'. Erratic phones (slowdowns, 1 stall in 5
  jobs) made it 3x slower to 1.6, from rounds waiting out the 15 s deadline. FedNova and keeping optimizer state didn't
  help (future.md). Open: leave out or down-weight devices much slower than the fastest, or that keep missing
  deadlines, and/or a shorter deadline (simulate first); check on the LAN that the iPhone hurts sync.
- **A much slower device doesn't help a fast one** (LAN, 2026-12-25, `nanogpt-char`, one run each; docs/benchmarks.md "Does
  the Mac help the RTX?"): the RTX alone reached every loss sooner than the RTX with an M4 8x slower. Repeated 2027-01-01 (two runs
  each, the Mac's native client 6x slower): neither faster nor slower than the RTX alone, in sync or streaming mode. Open: how close in
  speed must devices be before adding one pays, and how much do 2 or 4 equal devices gain (simulate first)?
- Averaging and checkpoints run on the server's event loop (evaluation runs off it). Fine for the spiral MLP; for bigger models
  move them off the loop, or the 5 s heartbeat could miss while the host is busy. Best-round weights are written
  there too, on every improvement (nearly every early round): 3.3 MB for Baby GPT, 43 MB for `nanogpt-char`.
- **What is left between sync rounds** (2027-01-01, `nanogpt-char`, PC + Mac; docs/benchmarks.md, "Time between rounds"): about 1.6 s of
  PC time per round. The weights are rounded to float16 twice (once for the start weights, again to encode them, ~0.25 s each), and
  an upload is decoded on the event loop (~0.2 s per device).
- **A join check slows the first rounds of a big model:** M3 uses the CPU for about a minute per device on `nanogpt-char`, and packing
  the weights takes about twice as long meanwhile (1.6 s against 0.8 s a round).
- **Checks cost CPU time in the background** (since 2026-11-18 no round waits for them): M3 runs a `nanogpt-char` step in
  ~3 s on the PC, so a join check (16 steps) takes 74 s per device with evaluations running next to it (2026-12-25), and stopping a run waits for queued checks. With
  `quick_checks` or a small `verify_every` on a big model or many devices, checks can fall behind; the queue has no limit
  and holds each round's start weights. Options then: more workers, or skipping checks when the queue is long.
- **Sizing: first rounds.** A device's first chunk is now sized from the probe's GPU time (assumptions.md, sizing
  model), so chunks should be full size by about round 3 (PoC criterion 3 says "from round 2"; the growth cap holds
  round 2 back on purpose). Not yet confirmed on a LAN run. Still open: a device that stalls and comes back is
  sized from its slow probe and climbs back over several rounds (LeNet-5 LAN run: the iPhone took five).

**M10 Data pipeline**
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

**Live verification (M3 on the LAN)**
- **Full checks of long jobs failed on correct GPUs** (2026-11-11 to 2026-11-16, closed): Windows jobs of ~1,000 or more
  AdamW steps, and every `nanogpt-char` join check past ~25 steps, failed their weights comparison (0.06-0.88, limit 0.05)
  while their quick checks passed. Cause on `nanogpt-char`: float noise amplified on a chaotic model (M3 against M3 from
  start weights nudged by one float32 rounding step gives the same curve with no GPU; runs in `runs/rtx-check/`). Checks
  now compare only the losses of the first `verify_steps` (16) steps, where a correct device agrees with M3 to ~1e-5
  (docs/superpowers/specs/2026-11-16-verification-on-join-design.md). Still open: a rare fault late in a long job isn't
  seen; Baby GPT's long-job failures weren't shown to be the same thing; an lr warm-up (nanoGPT warms up over 100 steps)
  might avoid the early loss spike.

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

**Streaming mode (M7)**
- **The global model lags the devices** by up to F rounds: each evaluation mixes groups averaged at different times
  (Baby GPT, F = 2, simulated: validation 3.37 after round 2, when group 1 held only the first second's training).
- A resumed streaming run loses each device's weights and optimizer state (checkpoints hold the global model), and
  only the join check runs (a device's later jobs start from weights the host doesn't know).
- **`merge_alpha` 0 is the default since 2026-12-26** (the paper's 0.5 reached 1.45 only at ~600 s on Baby GPT, PC +
  Mac, against ~90 s; docs/benchmarks.md). Open: untested on other models, and 0 against 0.1 rests on one run.
- `fragments = 4` was worse still on Baby GPT (validation 1.80-1.88 after 5 min, `merge_alpha` 0.5; stopped there).
- The blend runs on the CPU (~21 MB a round for nanogpt-char); a GPU kernel if merges show up in step timings.
- **`merge_alpha = 0` is erratic when jobs are very long** (2026-12-26): the spiral end-to-end run (2 fragments, up to
  36,635 steps a job, lr 0.1) once ended at loss 1.38, above its start (1.09). Replaying its schedule with 8 sample orders:
  2 of 8 end above the start with 0, none with 0.5 (0.10-0.12); the double count of float16 changes, since fixed, made
  no difference there. The test now sets 0.5. Open: does 0 also hurt real models with long rounds? Baby GPT on the LAN
  did better with 0.
- No prefetch in streaming mode: a job's first part downloads when the job starts.
- At a New run, a device still training the last run's streaming job fails its next part (pruned) and logs a
  `hash_mismatch` in the new run's log; the new probe follows. A `run_state` "ended" could stop the job instead.
- A job cut off by the host keeps running on the device; if it outlives the kept rounds its next part is gone
  (`hash_mismatch`, a fresh download).

**M12 iPhone app** (docs/superpowers/specs/2026-12-31-iphone-app-design.md)
- naga must translate our WGSL faithfully (atomics, workgroup memory, large arrays); every kernel family is checked against M3
  on the Mac. A kernel it gets wrong gets a WGSL rewrite both Chrome and naga accept.
- The app runs without naga's loop guards, checks on arrays inside a shader and zeroed workgroup memory (docs/benchmarks.md, "what
  naga added"): a new kernel that indexes such an array out of range, or reads workgroup memory it hasn't written, works in
  Chrome but not in the app. GPU buffers are still checked.
- naga's version is pinned, and one fix rewrites its output (`compare_counters`): after an update, `NagaTests` shows whether it still applies.
- Tensor-op matmuls must give the same bits for the same job (determinism), and sum close enough to M3's bfloat16 rounding
  to pass today's tolerances; if not, a separate tolerance for bfloat16 devices, from measurements, with the user.
- The float32-to-bfloat16 conversion pass costs memory traffic the spike didn't time.
- JavaScriptCore has no JIT in apps: generating a big graph's kernels (`nanogpt-char`) may take seconds at load.
- iOS may kill the app for memory; `cache_bytes` is `os_proc_available_memory()` / 4.
- A free Apple ID signs the app for 7 days; then it must be reinstalled from Xcode.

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
