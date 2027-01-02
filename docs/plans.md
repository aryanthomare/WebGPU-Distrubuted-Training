# Plans

## Vision
Federated training of PyTorch models on browser GPUs over the local network.

> PyTorch model (graph + weights) → exported → sent to devices → each device runs N training
> iterations on its GPU via WebGPU (never CPU) → new weights sent back → host averages them.

Long-term direction: a general PyTorch → WebGPU training compiler (any model). Start narrow, grow the op set.

## Contracts
Pieces only talk to each other through these. They're documents in plain language (`spec/`), not code,
so Python and JS implement the same thing.

| Contract | Between | Defines |
|---|---|---|
| **IR spec** | Exporter ↔ Runtime | Ops, tensor shapes/dtypes, input roles (params, batch, hyperparams), outputs (new params, loss) |
| **Protocol spec** | Coordinator ↔ Device agent | Control messages on the WebSocket (`hello`, `welcome`, `probe`, `probe_result`, `job`, `result`, `error`, `run_state`; heartbeat via WebSocket ping frames) and the HTTPS bulk endpoints (model, probe batches, data chunks, weights). Written: [spec/protocol.md](../spec/protocol.md) |
| **Tensor encoding** | Both of the above | How weights and data become bytes (dtype, layout, names). The same bytes whether sent over HTTP or WebSocket |

### Transport (decided)
Chosen so the LAN setup uses the same technologies as a later internet deployment: TCP + TLS only, on one port (8443 by default on the LAN, 443 behind a real deployment).
Going beyond the LAN changes deployment (real certificate, reverse proxy, maybe a CDN), not the stack.

| Traffic | Technology | Carries |
|---|---|---|
| Control (small, frequent) | One WebSocket over TLS (WSS) per device, JSON messages | `hello`, `welcome`, `probe`, `probe_result`, `job`, `result`, `error`, `run_state` (heartbeat: WebSocket ping frames) |
| Bulk (large, per round) | Plain HTTPS: device `GET`s downloads, `POST`s uploads | IR graph (once), probe batch, data chunks, global weights, result weights |
| Page | HTTPS | `index.html` and the JS |

Rules:
1. Bulk objects are addressed by a content ID (e.g. `/w/<round>/<hash>`). Control messages point to them, never carry them.
2. HTTP bodies use the tensor encoding spec, so there is one byte format.
3. One host server process serves the page, the WebSocket and the bulk endpoints.
4. Star layout: devices only connect out to the host. No raw UDP, no device-to-device links.

Round flow (probe → size → train → average; see assumptions.md):
1. **Probe:** host sends `probe` (round, weights ID, probe batch ID) to every device → device `GET`s them (and the model
   the first time) → trains on that one batch (B samples) → sends `probe_result` (GPU time). Host also times send → result.
2. **Size:** host computes each device's chunk size from its reported speed so all finish together.
3. **Train:** host sends `job` (round, chunk ID, hyperparams) → device `GET`s its chunk → trains → `POST`s new weights,
   gets an ID back → sends `result` (round, samples trained, loss, GPU time, weights ID).
4. **Average:** host combines the weights; next round starts with a new probe.

Skipped for the LAN proof of concept (deployment only): real certificate, load balancer/CDN, authentication,
compression, resumable transfers. Later upgrades that fit without a redesign: WebTransport for control,
HTTP/3 for bulk, float16 or weight-delta encodings in the tensor spec.

## Modules
**The module list is open:** add new modules as they come up, giving each one a row here, its contract
touchpoints, and how it's tested on its own.

```
              COMPUTE TRACK                          ORCHESTRATION TRACK
  ┌──────────────┐     ┌────────────────┐       ┌──────────────┐    ┌───────────┐
  │ M2 Exporter  │────►│  M1 IR spec    │       │ M6 Protocol  │◄───│ M7 Coord- │
  │  (Python)    │     │ (the contract) │       │   spec       │    │  inator   │
  └──────────────┘     └───────┬────────┘       └──────┬───────┘    │ (Python)  │
  ┌──────────────┐             │                       │            └─────┬─────┘
  │ M3 Reference │◄── runs ────┤                       │            ┌─────┴─────┐
  │ interpreter  │             ▼                       ▼            │ M9 Dash-  │
  │ (Python)     │     ┌────────────────┐       ┌──────────────┐    │  board    │
  └──────────────┘     │ M5 Runtime (JS)│◄──────│ M8 Device    │    └───────────┘
                       │ uses M4 Kernels│ calls │ agent (JS)   │
                       │     (WGSL)     │       │              │
                       └───────▲────────┘       └──────▲───────┘
                               └──── M10 Data pipeline ┘
              (host: adapt + sample chunks per round; device: receive chunk + feed batches)

  M11 Experiment runner + metrics (Python): wraps M7. Config in → run → per-round, per-device log out.
```

| Module | Takes in → gives out | Tested on its own by |
|---|---|---|
| **M1 IR spec** | The format document | Review; every other module tests against it |
| **M2 Exporter** (Py) | `nn.Module` + loss + optimizer + example batch → IR file | Running the exported IR in M3 matches ordinary PyTorch training |
| **M3 Reference interpreter** (Py) | IR + weights + batch → new weights | Same as above. It's also the trusted answer used for M4, M5, the simulated devices and verification |
| **M4 Kernels** (WGSL) | One kernel per ATen op | Each kernel compared to expected outputs saved from torch |
| **M5 Runtime** (JS) | IR + weights + batches + N → new weights, all on the GPU | Loads saved IR files offline, no network, and compares with M3 |
| **M6 Protocol spec** | The message document | Review |
| **M7 Coordinator** (Py) | Devices + global weights → rounds, averaging, dropoffs. Includes the HTTPS/WebSocket server. Round logic is a swappable strategy (plan, collect, combine); federated averaging first | Simulated Python devices running M3; dropoffs tested by killing them |
| **M8 Device agent** (JS) | Capability check, connection, job → M5 → result | Against a stub coordinator |
| **M9 Dashboard** | Coordinator state → what you see | Visually |
| **M10 Data pipeline** (Py + JS) | Host: dataset → arrays that match the IR's batch inputs → a probe batch and a speed-sized chunk per device per round (sampled without replacement, dropped chunks returned to the pool). Device: upload the chunk to the GPU, feed a minibatch to each local step | Host half via simulated devices (M7 tests); device half via M5 offline tests |
| **M12 iPhone app** (Swift + device JS) | Graph, weights and jobs over the protocol → results, as a device; the browser's kernel generators run in JavaScriptCore and naga turns their WGSL into Metal; mm / addmm / bmm on Metal 4 tensor ops with bfloat16 inputs; a Test mode takes bench-queue jobs (docs/superpowers/specs/2026-12-31-iphone-app-design.md) | Its macOS build against M3's fixtures and in real runs (`wgdt-join`), on the Mac M4 |
| **M11 Experiment runner + metrics** (Py) | Run config (model, data split, algorithm, N, rounds, seed) → runs M7 → a log of per-round, per-device metrics (loss, accuracy, GPU time, transfer bytes/time, dropoffs) plus torch version and device info | Same config + seed with simulated devices gives the same log |

**M3 is the key piece:** one small Python interpreter tests the exporter, provides the expected answers for kernels,
powers the simulated devices, and does live verification.

## Build order
0. **Tracing spike (throwaway):** trace the spiral MLP's training step with `make_fx` on the pinned torch version and
   list the ATen ops it produces. Confirms the capture approach and gives M4 its first op list.
   **Then specs:** IR (including batch inputs), protocol (control messages + bulk endpoints), tensor encoding.
1. **Python only:** M2 + M3. The spiral MLP exports to IR, and the interpreter matches the traced graph exactly (eager PyTorch within 1e-6).
2. **Browser only, on localhost:** M4 + M5 + the M10 device half (batch feeder). The runtime runs the saved IR and matches M3.
3. **Python only, alongside 1–2:** M7 + the M10 host half (probe → size → train cycle, chunks served over HTTPS bulk) with simulated devices, including averaging and dropoffs. M11 starts here, so every run is logged from day one.
4. **Joining the tracks:** M8 plus the LAN, with real laptops.
5. **M9** and live verification against M3.

## Suggested folder layout
```
spec/      ir.md, protocol.md, encoding.md
host/      exporter/, interp/, coordinator/, data/, experiments/
runs/      one folder per run: config + metrics log (not committed)
device/    kernels/, runtime/, agent/, data/
dashboard/
fixtures/  exported graphs + expected outputs shared by Python and JS tests
```

## Sub-project breakdown (scope over time)
1. **End-to-end pipeline on a small op set (first).** Spiral dataset, MLP `Linear(2,16) → Tanh → Linear(16,3)`,
   cross-entropy, SGD. Only the ops that model's traced graph needs (~10–15).
2. **Basic MNIST CNN.** Adds conv2d and pooling (forward and backward), reshape/flatten, and real image data
   (uint8 chunks, ~47 MB for the full training set per epoch), which puts M10 and bulk transfer under real load.
   Built as "CNNs" (2026-11-09): multi-output graph nodes plus the kernels for common CNN building blocks.
3. **More ops.** layernorm, attention, Adam (Adam is just more ops in the graph), toward bigger models.
   Built as "Transformers" (2026-11-10). Dropout, learning-rate schedules and BatchNorm came later; not built: clipping.
   What each model family needs beyond one kernel per new op (traced 2026-11-09):
   - **BatchNorm (built 2026-12-25):** its running statistics are `param` entries the graph updates without a gradient.
   - **Dropout (built 2026-11-12):** seeded random ops, so M3 replays the device's random numbers exactly.
   - **SiLU, transformers:** in-place ops removed at export (functionalization); transformers also need the
     exporter to avoid device-specific fused attention ops (`_scaled_dot_product_flash_attention_for_cpu`).
   - **Bigger models in general:** GPU buffer limits (128 MiB per binding by default), faster kernels (tiled
     matmul and conv), optimizer state (Adam), weight transfer.
4. **Performance.** Reusing GPU memory, fusing kernels, float16, downloading the next chunk while the current one trains.
   Built 2026-11-10 except float16 (parked) and tiled convolution (built 2026-12-26).
5. **Phones**, then reusing the runtime for distributed inference.

## Proof-of-concept "done" (decided)
Scope is decided: spiral MLP only. The MNIST CNN is the next milestone (sub-project 2), not part of the proof of concept.
1. **Training works:** 2 laptops + host train the spiral MLP to over 95% accuracy.
2. **GPU is correct:** device GPU results match PyTorch (M3) within float32 rounding.
3. **Sizing works:** with a fast and a slow device, per-round sizing brings their round times within ~20% of each other from round 2.
4. **Dropoffs work:** closing a laptop's tab mid-round doesn't stop training; its chunk returns to the pool; it rejoins on reconnect.
5. **Runs are logged:** M11 writes a per-round, per-device metrics log for the run.

## Status
- [x] `index.html`: single-page WebGPU matmul proof of concept (GPU vs CPU check).
- [x] Module breakdown and contracts.
- [x] Transport: WebSocket control + HTTPS bulk.
- [x] Answer the top questions (A–D) and the design questions for the proof of concept.
- [x] Tracing spike: `make_fx` captures the full step (62 nodes, 21 ops), matches eager PyTorch.
- [x] Specs v0: [IR](../spec/ir.md), [protocol](../spec/protocol.md), [tensor encoding](../spec/encoding.md).
- [x] Build step 1: M2 Exporter + M3 Reference interpreter (Python only); fixtures in `fixtures/ir/spiral_mlp/`.
- [x] M4: kernels for all 21 spiral ops, verified on GPU (headless Chrome) against M3 for all 62 nodes, on an NVIDIA RTX 5080 (Windows) and an Apple M4 (Mac).
- [x] Build step 2 (rest): M5 Runtime + device half of M10. Full-epoch GPU training matches M3; loss halves over 10 epochs on the GPU.
- [x] Build step 3a: in-process round engine (M7 core, M10 host half, M11) with simulated devices; replay and resume reproduce runs exactly.
- [x] Build step 3b: HTTPS/WebSocket server (protocol.md) and a thin M8 device agent. LAN test (PC hosts, RTX 5080 tab +
  Apple M4 Mac as clients): 98.9% accuracy in 3 rounds; a client dropped mid-run → round finished without it, run
  paused, resumed on rejoin; every round within 3.4e-5 of M3 (per-round replay). PoC criteria 1, 2, 4, 5 met;
  criterion 3 (sizing within 20% from round 2) met from round 4 (see issues.md, M7).
- [x] Build step 5a: live dashboard (M9) at `/dashboard`: devices with round time split GPU/network against the target,
  accuracy/loss/round-time/chunk charts, event feed, spiral decision boundary, QR join code, Stop button.
- [x] Build step 5b: live verification against M3 (quick check every device every round, full replay of each device's
  first round and of one device every 10 rounds); `verify` events, the dashboard's Verification column and feed.
- [x] Build step 5c: restart from the dashboard. The host stays up between runs; New run (any time) and Continue
  (+ N rounds, target off) with the same connected devices; `--once` for one run; Ctrl+C quits.
- [x] Build step 5d: live map on the dashboard (host and devices as a network map; packets with sizes, phase rings,
  health dots, bytes moved; new `sent` event).
- [x] Build step 5e: compact run log (sample indices and losses in binary files, written by a background thread);
  the object store prunes once per round.
- [x] Server-side optimizers (`strategy = "fedopt"`: sgd, momentum, adam, yogi); state saved in checkpoints,
  restored on resume and replay.
- [x] MNIST MLP (`model = "mnist-mlp"`: 784 → 128 → ReLU → 10): MNIST loader, `relu` and `le` kernels, full-size
  GPU-vs-M3 fixture, chunks capped to one GPU buffer (256 MiB). Data still float32 (about 25 KB per step).
- [x] Moving less data: gzip on bulk downloads when it helps, chunks in ≤ 2 MiB parts prefetched one ahead while
  training (protocol 2; replaces the 256 MiB chunk cap).
- [x] CNNs: graph version 2 (multi-output nodes) and kernels for common CNN building blocks (convolution with
  stride/padding/dilation/groups, max and average pooling, global average pooling, residual adds, concatenation,
  9 activations), all checked on real traced nodes against M3 (a "CNN zoo" fixture). `mnist-cnn`
  (`configs/mnist-cnn-lan.toml`) reached 98% in 4 simulated rounds.
- [x] Performance (sub-project 4, device side): a benchmark (`npm run bench`, `docs/benchmarks.md`), 2-D dispatch,
  GPU buffers shared between values never needed together, a tiled matmul that reads transposed operands in place,
  element-wise chains fused into one kernel, and a device's first chunk sized from the probe's GPU time.
  RTX 5080: 1,808 to 6,811 GFLOP/s on the benchmark. Apple M4: 1,114 GFLOP/s (target ≥ 400: met).
- [x] Transformers (sub-project 3, 2026-11-10): graph version 3 (constants and optimizer state), AdamW and Muon in
  the graph, functionalization, plain attention in place of fused SDPA, ~20 new kernels (embedding and its backward,
  layer norm, softmax, batched matmul, split, select, arange, logic and math ops), all checked on 4 real traced
  transformer graphs against M3. nanoGPT models on tiny-Shakespeare (`configs/nanogpt-baby-lan.toml`,
  `configs/nanogpt-char-lan.toml`); full checks measure the share of a round's update that differs. Simulated
  `nanogpt-baby` reaches test loss 2.0 in 7 rounds with Muon, 11 with AdamW. RTX 5080: `nanogpt-char` at 189 ms/step.
- [x] Async mode (branch `async`, 2026-11-10): FedBuff-style buffered aggregation (`mode = "async"`, `buffer = K`),
  staleness-weighted, through the existing strategies; job numbers in the protocol's `round`; exact replay and
  resume; dashboard versions; a virtual clock for simulated runs and `python -m host.experiments.compare`.
  Simulated: async beats sync on LeNet-5 (1.3-2.4x) but takes 2x on the AdamW baby GPT (docs/benchmarks.md).
- [x] Less waiting on the network (2026-11-11, lossless only): protocol 3 with byte-shuffled float tensors and zstd
  downloads (token chunks 4.2x smaller, weights 82-85% of raw), a weights cache within a memory budget the device
  reports, and in async mode the next job's data downloaded while the current job trains (88-96% of jobs).
  The weights cache rarely hits when `buffer` ≤ the device count (docs/benchmarks.md, "Network").
- [x] Learning-rate schedule and overlapping text windows (2026-11-12): `[train] lr_schedule = "cosine"` and
  `[data] window_stride` (held-out test text); Baby GPT's best test loss ~1.50 at round ~40, overfitting after
  (docs/benchmarks.md, "Learning-rate schedule and overlapping text windows").
- [x] reg8 race fixed (2026-11-11): reg8 wrote one lane of a shared `vec4f` per thread, which raced on the iPhone
  (WebKit) and at times on the Mac, so every iPhone check failed while it ran reg8; it now writes whole vec4s, passes
  M3 on the phone and is 16-29% faster than tiled there. A bench job can run a `tests/cases.js` check on a phone
  (docs/benchmarks.md, "reg8 race on the iPhone").
- [x] Matmul kernel in run logs (2026-11-12): `probe_result.matmul` (spec/protocol.md) is logged on every `probe`
  event; devices remember their choice per graph and GPU in IndexedDB, so only the first load times it.
- [x] Robust matmul choice (2026-11-12): `auto` times the kernels in warmed-up, alternating pairs and keeps reg8 only on
  a median speedup most pairs agree with (`autotune.js`); iPhone reg8 6/6, RTX and Mac tiled 6/6 (docs/benchmarks.md).
  Since 2026-12-31 that speedup is 2%, not 5%: the Mac now takes reg8 where it is 4% faster ("Full speed on the PC and the Mac?").
- [x] No-op expands and split sums (2026-11-11): same-shape expands read their source, and bias-gradient and loss sums
  run as two short sums (`lower.js`); RTX 4-9% faster, Mac 2-3%, iPhone 0-6% (noisy; docs/benchmarks.md).
- [x] Scalar fusion (2026-11-11): one-element element-wise nodes fuse into their readers (`lower.js`); Baby GPT
  b12 527 -> 440 kernels per step, 6.5% faster on the RTX, 1.7% on the Mac (docs/benchmarks.md, "Scalar fusion").
- [x] Split-K for weight gradients (2026-11-11): matmuls with few output tiles and a long K run as partial matmuls
  plus a sum (`lower.js`); Baby GPT b12 31% faster on the RTX, 7% on the Mac, 10-25% on the iPhone (docs/benchmarks.md,
  "Split-K").
- [x] Time by op on every device (2026-11-11): the bench reports each op's share of a step; phones run queued jobs
  from `device/bench/agent.html`, the Mac over SSH (docs/benchmarks.md, "Time by op").
- [x] Softmax per row (2026-11-11): one workgroup per row instead of one thread per output rereading its row;
  `nanogpt-char` 12-13% faster on the RTX and the M4, Baby GPT 6-11% on the iPhone.
- [x] Matmul kernel chosen per device (2026-11-11): `tiled` or `reg8`, whole steps timed with each when a graph loads
  (`device/autotune.js`); the iPhone picks `reg8` (16% faster), the RTX `tiled`; `matmul: 'tiled'|'reg8'` forces one
  (docs/benchmarks.md, "Matmul kernel chosen per device").
- [x] Zero-copy views (2026-11-11): `view`/`squeeze`/`unsqueeze` share their source's buffer; Baby GPT 655 -> 498
  kernels per step, 5-10% faster on the RTX and the iPhone (docs/benchmarks.md, "Phones").
- [x] Devices needed set from the dashboard (2026-11-11): a waiting run starts, a running one pauses; the value holds
  for later runs until the host quits (spec/protocol.md, `min_devices`).
- [x] Async vs sync on the LAN, with the network timings (2026-11-11, one run each): sync 1.57x faster for Baby GPT;
  LeNet-5 too quick to separate; prefetch covered all but first jobs (docs/benchmarks.md, "LAN: sync vs async").
- [x] A longer LAN comparison (2026-11-11): six 3-minute Baby GPT runs (`scripts/lan_series.py`): sync ahead for the
  first minute (1.25x to loss 1.5), the modes indistinguishable after ~2 minutes (docs/benchmarks.md, "LAN series").
- [x] Dropout (2026-11-12, accuracy plan 2): `[train] dropout`, graph version 4 (`wgdt.dropout_mask`, Threefry,
  8 masks per call), bit-exact against M3 on the RTX and the Mac; +8% per step. It doesn't help Baby GPT on the LAN
  (best test loss 1.552 without, 1.565 at 0.1, 1.601 at 0.2; docs/benchmarks.md "Dropout").
- [x] Validation set, best round and patience (2026-11-12, accuracy plan 1): `[data] val_fraction`,
  `checkpoints/best.json`, `[rounds] patience`, validation line and best-round marker on the dashboard.
- [x] DiLoCo outer optimizer and round length (2026-11-13): `server_optimizer = "nesterov"`, `key=value` overrides
  (`compare --set`, `lan_series` variants), `lan_series` on validation loss with failed runs as rows. On the LAN, 15 s
  rounds reached validation 1.45 ~25% sooner than 5 s (Baby GPT's config now 15 s); Nesterov never reached it
  (docs/benchmarks.md "DiLoCo outer optimizer and round length").
- [x] Float16 transfers (2026-11-14): `[network] weights = "float16"`, weights down and changes up as float16 (encoding
  version 2, protocol version 4; training stays float32). 52.1-55.3% of the float32 bytes per job, encode + decode
  under 150 ms on every device; Baby GPT and `nanogpt-char` configs use it. Windows full checks of long jobs still
  fail, as with float32 (docs/benchmarks.md "Float16 transfers").
- [x] Lossless coding of float16 transfers (2026-11-16): float16 tensors as 2 byte planes (protocol 5), and
  `[network] compress_uploads = true` gzips change uploads: -12 to -14% of a job's bytes, bit-identical values, no
  measurable round-time cost on the Mac + PC LAN. Off in every config until the iPhone's gzip time is measured
  (docs/benchmarks.md "Lossless coding of float16 transfers"). The `nanogpt-char` full-check failures turned out to
  be float noise amplified by an early loss spike, not a GPU fault (docs/issues.md, "Live verification").
- [x] Verification on join (2026-11-18): each device is checked once when it joins (M3 replays its first
  `verify_steps` = 16 steps and compares the losses; weights too when the round is that short); `verify_every` and
  `quick_checks` are opt-in, and no check holds up a round (docs/assumptions.md, "Live verification").
- [x] Evaluation off the round (2026-12-25): a sync round is evaluated while the next one trains, so a target stops a run
  one round late. `nanogpt-char` on the PC + Mac: 59.9 s rounds before both changes, 34.3 s now (docs/benchmarks.md,
  "Evaluation off the round").
- [x] Streaming DiLoCo (2026-12-25): `mode = "streaming"`, stage 1 on simulated devices, stage 2 on real ones
  (protocol 6: streaming jobs, `merge` and `merged`; merges applied between chunk parts). Baby GPT on the PC + Mac,
  `fragments = 2`, `merge_alpha = 0`: validation 1.45 in ~90 s, where the PC alone never reached it in 10 min
  (docs/benchmarks.md, "Streaming DiLoCo on the LAN").
- [x] Wider PyTorch model coverage (2026-12-25; docs/superpowers/specs/2026-12-25-pytorch-coverage-design.md): 57 of the
  62 models, layers and losses in `tests/host/coverage_cases.py` can train (they export and every
  operation has a kernel; not each was run on a GPU), up from 13: BatchNorm, group and instance norm,
  Conv1d, transposed convolution, upsampling, adaptive pooling, RNN / LSTM / GRU, attention dropout, stochastic depth,
  constants and tensor indexing in a model, regression losses. Most are rewritten at export (`host/exporter/rewrites.py`).
  A ResNet with BatchNorm reaches 99% on MNIST in 58 s on the PC + Mac (docs/benchmarks.md, 2026-12-26).
- [x] Wider operation coverage (2026-12-26; docs/superpowers/specs/2026-12-26-wider-ops-design.md): 288 of 299 single layers,
  functions and losses (`host/models/op_cases.py`; 122 of the first 297 before), and all 62 cases of the survey above. 3D convolution
  and pooling, sorting and `topk`, running sums, scatter, noise in a model, Fourier transforms, `x[i] = v`, frozen parameters,
  resampling, CTC and other losses. Every supported case matches PyTorch on M3 (noise by its statistics), and every node of the eight family graphs
  matches M3 on the RTX 5080 and the Mac M4. A VAE and a mixture of experts train on the PC + Mac.
- [x] Faster index writes, running sums and reductions (2026-12-26; docs/superpowers/specs/2026-12-26-faster-ops-design.md): a
  kernel may use scratch values between its parts; `index_put` and `scatter` read only the entries aimed at each output; long
  `cumsum` rows and `sum` / `mean` / `amax` / `amin` with few outputs run in blocks. STFT step 73 -> 2.4 ms and graph network step
  30 -> 0.6 ms on the Mac M4, `mnist-resnet` 9.7 -> 6.8 ms on the RTX 5080 (docs/benchmarks.md).
- [x] A third matmul kernel (2027-01-01; docs/superpowers/plans/2027-01-01-third-matmul-kernel.md): `reg8x4` (16x8 threads, 8x4 outputs
  each), chosen per device with `tiled` and `reg8`: RTX 5080 4-8% faster on its bigger models, Mac M4 8-10% on Baby GPT and `mnist-resnet`
  (docs/benchmarks.md, "A third matmul kernel").
- [x] Less time between sync rounds (2027-01-01; docs/superpowers/plans/2027-01-01-time-between-rounds.md): each device's job follows
  its own probe, and the evaluation no longer competes with packing the weights: `nanogpt-char` 18% more steps per second on the PC
  with 15 s rounds (docs/benchmarks.md).
- [ ] M12 iPhone app (docs/superpowers/plans/2026-12-31-iphone-app.md): host + M3 (`matmul_inputs`, bfloat16 rounding,
  `prepareGraph`); Swift runtime (naga, JavaScriptCore, float32 graphs, bfloat16 tensor-op matmuls, encoding); agent + app
  (`wgdt-join`, Test mode, the iPhone app); on the phone (checks, speed, Baby GPT with the PC).
- [x] Faster convolutions (2026-12-26; docs/superpowers/specs/2026-12-26-faster-conv-design.md): with 16 or more channels they run as
  tiled matmuls, forward and backward, reading straight from the image; other weight gradients run in blocks. `mnist-resnet` step
  6.7 -> 2.3 ms on the RTX 5080 and 16.2 -> 6.5 ms on the Mac M4 (docs/benchmarks.md).
