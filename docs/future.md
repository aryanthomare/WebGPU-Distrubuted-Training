# Future plans

Ideas deliberately set aside for now. Each one says why it was parked and what would bring it back.
When one is picked up, move it into [plans.md](plans.md) and its questions into [issues.md](issues.md).

## Variable batch size per device
**Idea:** let each device train with its own batch size (bigger for a desktop GPU, smaller for a phone),
on top of varying the number of local steps N.

**Why it's interesting:** larger batches use a fast GPU better (fewer, bigger dispatches), so a desktop
could do more per second; small devices could use small batches to fit memory.

**Why it's parked:** the exported training graph has the batch size built into its tensor shapes
(e.g. inputs `[32, 784]`). Supporting different sizes needs one of:
- exporting one graph per batch size (simple, but multiplies export, transfer and verification work), or
- variable shapes in the IR and runtime (the graph says `[B, 784]` and kernels read B at run time), which is
  a big change to M1, M2, M4 and M5.

**Current decision instead:** one fixed batch size B for everyone, set in the run config; the probe is one batch;
chunks are whole batches (see assumptions.md).

**Brings it back:** GPU-utilisation measurements from M11 showing small fixed batches leave fast devices idle,
or memory limits on phones needing smaller batches than desktops.

**Research angle:** changing batch size also changes the training dynamics (effective learning rate, gradient
noise), so it would need its own learning-rate rule per device and is an experiment in its own right.

## float16
**Idea:** float16 tensors for weights, data and compute.

**Why it's interesting:** halves GPU memory, and can be faster on GPUs with fast half precision.

**Why it's parked:** WebGPU's `shader-f16` is an optional feature not every device has; training in float16
needs loss scaling or mixed precision to stay accurate; and the GPU-vs-PyTorch check needs looser tolerances.
The proof of concept and MNIST CNN are small enough that float32 is fine.

**Brings it back:** the performance sub-project, or memory or GPU time showing up as the bottleneck in M11 logs.
Float16 *transfer only* (float16 on the wire, compute in float32) is built (2026-11-14; assumptions.md, "Float16
transfers"); only float16 compute stays parked.

## Non-parameter state (batchnorm)
Built: dropout on 2026-11-12, BatchNorm on 2026-12-25 (assumptions.md, "Wider PyTorch coverage").
Still refused: `momentum=None` (a cumulative average needs a batch counter) and InstanceNorm with `track_running_stats`.

## Models that still don't export
**Idea:** what is left after the wider operation coverage of 2026-12-26 (`UNSUPPORTED` in `host/models/op_cases.py`, 11 of 299):
- **Linear algebra** (`inv`, `det`, `slogdet`, `solve`, `cholesky`, `qr`, `svdvals`, `matrix_exp`, the `orthogonal`
  parametrization): each is an iterative algorithm with its own kernel.
- **`spectral_norm`:** it updates a buffer in place on every step. Only BatchNorm's running statistics may change today.
- **`fractional_max_pool2d`:** pooling windows at random places.

Some of these export and only then turn out to lack a kernel (`node device/coverage.js < graph.json` names it).

Refused in part:
- `x[mask]` read as a list, and `x[mask] = values` with one value per element: the length isn't fixed (`x[mask] = one value` works).
- Complex parameters and buffers (keep two real ones, `torch.view_as_complex`); Fourier transforms longer than 4,096, whose
  cost grows with the square of the length. An FFT kernel would lift that.
- `embedding_bag` with `offsets`, `ctc_loss` with concatenated targets, `grid_sample(mode="bicubic")`, `randint` over more
  than 65,536 numbers.

Untested: Hugging Face models (the library isn't installed), models with more than one input or target.

**Slow, not refused:** `cumprod`, `cummax` and `cummin` use one thread per row, and sorting one workgroup per row, so one very
long row leaves the GPU idle (`cumsum` runs in blocks; a block's product could overflow where the running product doesn't).

**Why it's parked:** each needs a new kind of kernel, or a change to what a step may update, for few models.

**Brings it back:** a model someone wants to train that needs one.

## In-place ops removed at export (functionalization)
Built 2026-11-10 with transformers: the exporter re-traces a step that has in-place ops through
`torch.func.functionalize`, so SiLU and transformer layers export (assumptions.md, "Transformers").

## Optimizer state kept across rounds
**Idea:** devices keep their AdamW/Muon state between rounds instead of starting it from zero, or the host averages
the state like weights and sends it with them.

**Why it's parked:** starting from zero needs no protocol change, keeps live verification and replay exact, and
doesn't triple transfer (assumptions.md, "Transformers"). Bias correction covers Adam's first steps.

**Brings it back:** runs where short rounds make Adam restart too often to converge well (compare loss per step
against one-device training), or a protocol change that already moves more state.
Simulated 2026-11-11 (each device keeping its own state between jobs, sync Baby GPT): no gain (2 Macs + 2 phones:
loss 1.428 vs 1.432 at 90 s; 2 Macs: 1.426 vs 1.418), so restarting Adam is not what limits these runs.

## Tiers: sync within groups of similar devices, async between them
**Idea:** classify devices by speed and reliability (job time against the prediction, missed deadlines, drops), run
synchronous rounds inside each group and combine the groups asynchronously (FedAT, Chai et al. 2021).
**Why it's parked:** with 2 Macs and 2 phones the phones' work is too small to matter (simulated 2026-11-11: the 2 Macs
alone beat all four); leaving slow devices out gets the same result with no new engine.
**Brings it back:** many phones (a phone-only group has no drag from faster devices), or fast but unreliable devices
whose work is worth keeping.

## Random-offset training windows
**Idea:** cut the token data at a random offset each epoch (or sample windows at any position, as nanoGPT does)
instead of fixed non-overlapping windows, so the model sees every character at every position.

**Why it's parked:** fixed windows keep a train/test split by window simple and leak-free, and replay exact.

**Brings it back:** GPT runs that overfit the fixed windows, or a data pipeline that already samples per step.

## More CNN layers
Built 2026-12-25: transposed convolution, upsampling, adaptive average pooling to any size, `ceil_mode`.
Still refused: dilation in pooling, `divisor_override`, and adaptive max pooling.

**Why it's parked:** no surveyed model uses them.

**Brings it back:** a model that uses one.

## mkcert local certificates
**Idea:** use mkcert to create a local certificate authority, install it once on each device, and issue the
host's certificate from it, so Chrome shows no warning at all.

**Why it's parked:** the self-signed certificate works with one click-through per device, which is fine for a few laptops.

**Brings it back:** tired of the warnings, or phones joining (where clicking through warnings is clumsier).

## Zero-copy layout ops
**Idea:** run `permute`, `view`, `squeeze`, `unsqueeze` as views that only change shape/stride metadata instead of copying.

**Why it's parked:** copies are simple and keep every kernel working on tightly packed tensors. Views mean every
kernel has to handle strides. In the spiral MLP these are 14 of 62 nodes but on tiny tensors.

**Brings it back:** the performance sub-project, or copies showing up as a real share of GPU time for bigger models.
The cheap middle step was built 2026-11-11: `view`/`squeeze`/`unsqueeze` on packed tensors are free (same bytes, new
shape; lower.js, plan.js), 655 -> 498 kernels per Baby GPT step, 5-10% faster (docs/benchmarks.md, "Phones").
What remains is `permute` (40 copies per Baby GPT step), which needs strided kernels.

## Matmul kernel chosen per shape (not just per device)
Built per device 2026-11-11 (docs/benchmarks.md, "Matmul kernel chosen per device"): whole steps timed with each
kernel at load. **Idea:** choose per shape instead (the spike showed the best kernel varies by shape on the RTX).
**Why it's parked:** a phone's timer resolves ~1 ms, too coarse to time one kernel within a load-time budget (choices
flipped between loads); per device already gets the phone's 16%.
**Brings it back:** `timestamp-query` available on phones (GPU-side timing), or a cache of choices per device and
shape so they can be measured once over many loads.

## `reg8x4` in the Swift runtime
**Idea:** the native client (`ios/WGDT`) times `reg8x4` too, as the browser does since 2027-01-01.
**Why it's parked:** its matmuls run on tensor ops in bfloat16 by default, so only convolutions and float32 runs would use it,
and the iPhone app is another session's work.
**Brings it back:** float32 runs of the native client, or convolution-heavy models on the phone.

## Pipelining transfers with training
**Idea:** hide transfer time by downloading data while the GPU is busy.

**Why it's parked:** in the probe → size → train cycle, the chunk size depends on the probe result, so the
next chunk can't simply be prefetched. Options for later: send the chunk's first part speculatively during
the probe, or start the next round's probe data download while the current chunk trains.

**Brings it back:** M11 logs showing network time is a large share of round time (likely with MNIST and bigger models).

**Update 2026-11-09:** brought back in part. Within a round, chunks now come in parts and the next part downloads
while the current one trains (assumptions.md, "Moving less data"). Still parked: overlapping across rounds
(sending the next round's data, or its probe, while the current chunk trains).

## Further transfer savings
(zstd downloads were built 2026-11-11 and float16 weights down and changes up 2026-11-14: assumptions.md, "Less waiting
on the network" and "Float16 transfers". Compressing uploads is below, under "Network: compressing uploads".)

**Direction (user, 2026-11-16):** keep the precision of weights and changes; no transfers below float16 (stages 2
and 3 below, 4-bit changes and top-k stay parked for that reason). Further savings come from structure: lossless
coding, syncing part of the model each round, longer rounds, and peer-to-peer distribution.

### Lossless coding of float16 sets
**Idea:** split each float16 value into its two bytes (the byte shuffle float32 already uses) before zstd, so the
sign and exponent bytes sit together; and compress uploads in the browser (`CompressionStream`, gzip/deflate) after
the same shuffle. Changes cluster near zero, so their high bytes repeat. Exactly lossless.
**Status:** built 2026-11-16 (protocol 5, branch `lossless-f16`): float16 as 2 byte planes, gzip uploads with
`[network] compress_uploads`. Per job -7.4% (Baby GPT) and -3.7% (`nanogpt-char`) from the planes, -13.5% and -11.8%
with gzip uploads (docs/benchmarks.md, "Lossless coding of float16 transfers"). Not yet on in any LAN config: waits for
the iPhone's gzip time.

### Syncing part of the model each round (Streaming DiLoCo)
**Idea:** split the weights into F groups; each round, devices upload the change of one group and the host sends that
group back, rotating, so every group is averaged every F rounds while devices keep training all weights. Bytes per
round fall about F times, and transfers spread out instead of all landing at the round boundary.
**Why it was parked:** a change to how averaging works (each group syncs less often), so it needs its own design and
a quality test; the paper's evidence is at large scale.
**Status:** design approved 2026-11-17, with devices also training through the transfer and the averaging
(docs/superpowers/specs/2026-11-17-streaming-diloco-design.md). **Built 2026-12-25**, stage 1 (simulated devices) and
stage 2 (protocol 6, the browser agent, the LAN): with `merge_alpha = 0` the RTX 5080 and the M4 together beat the RTX
5080 alone on Baby GPT (docs/benchmarks.md, "Streaming DiLoCo on the LAN"). No longer parked.

### Streaming without a barrier
**Idea:** in streaming mode, apply each device's group change when it arrives and reply with the current global
group, as async mode does, instead of waiting for every device's upload before averaging.
**Why it's parked:** the user chose the barrier first (2026-11-17): it averages devices of the same round, and async
lost to sync on Baby GPT (docs/benchmarks.md, "LAN series"). No slow device holds up the others' merges without it.
**Brings it back:** streaming with the barrier works, and a slow or flaky device delays merges for the rest.

### Longer rounds with plain averaging
**Idea:** 30-60 s rounds with `fedavg` (15 s beat 5 s: docs/benchmarks.md, "DiLoCo outer optimizer and round
length"; only Nesterov was tried at 30 s). Bytes per minute fall in proportion; no format change.
**Why it's parked:** an experiment, not a build; run it alongside the next LAN session.
**Brings it back:** any LAN session with time for a `scripts.lan_series` comparison.

### 4-bit changes, top-k changes
**Idea:** fewer bits per value, or send only the largest changes with their indices, both with error feedback.
**Why it's parked:** lower precision of changes, which the user ruled out (2026-11-16).
**Brings it back:** the user revisiting that rule.

### Stage 2: 8-bit downloads as changes
**Idea:** send weights down as 8-bit changes from the copy a device already holds. The host tracks that copy `V`
(what the device reconstructed, not the host's master), so rounding errors don't drift. Power-of-two block scales,
one per block of values.

**Why it's parked:** float16 weights already halve downloads (`nanogpt-char` 36.781 -> 19.744 MB, docs/benchmarks.md);
a device must hold exactly the copy the host thinks it holds, which needs per-device state and a fallback to a full
download after a drop or a cache miss.

**Brings it back:** downloads still the limit after stage 1, for example `nanogpt-char` on the LAN.

### Stage 3: 8-bit uploads with error feedback
**Idea:** send each round's change as 8-bit values with power-of-two block scales. The device keeps what rounding
lost and adds it to the next change (error feedback).

**Why it's parked:** float16 changes already halve uploads (`nanogpt-char` 42.985 -> 21.496 MB); 8-bit rounding is
large enough that it needs the error feedback, which needs per-device state that survives drops.

**Brings it back:** uploads still the limit after stage 2.

## Untrusted devices
**Idea:** let devices you don't own join (friends, volunteers, the internet).

**Why it's parked:** decided that only your own devices join for now. Strangers need authentication, a way to
detect bad or malicious weight updates (e.g. robust averaging, more verification), and probably rate limits.

**Brings it back:** wanting more devices than you own, or an internet deployment.

## Other round strategies
**Idea:** more implementations of M7's swappable round strategy, compared against federated averaging with M11:
- **FedNova-style step normalisation:** scale each device's weight change by its step count before averaging,
  removing the bias toward devices that took more local steps. Simulated 2026-11-11 (sync Baby GPT, AdamW, 2 Macs +
  2 phones): worse than plain averaging (loss 1.463 and 1.499 at 90 s for tau_eff = mean / max, vs 1.432): with AdamW a
  device's change doesn't grow in proportion to its steps, so dividing by steps gives the phones' short jobs more say.
- **Equal weighting:** every device counts the same, as a baseline.
- **Synchronous gradient averaging:** each device computes gradients for one step; the host averages them and
  updates every step. Classic data-parallel training; far more communication per sample.
- **Asynchronous updates:** built 2026-11-10 as `mode = "async"` (assumptions.md, "Asynchronous training").
  The original outline, kept for context: the host applies each device's update as it arrives instead of waiting for a round.
  No waiting on slow devices, but updates can be based on stale weights.
  Outline (user raised as the next direction after performance, 2026-11-10): FedBuff-style buffered aggregation
  (Nguyen et al. 2022). Each job records the global version it started from; the device returns its delta; the host
  keeps a buffer of K deltas, each scaled down by staleness (versions applied since its job started, e.g.
  1/sqrt(1 + staleness)), and applies their average through the existing server optimizer (`fedopt`), then bumps
  the version. A device gets new weights and a new job as soon as it reports. Jobs can be long (minutes), which also
  spreads the per-job weight transfer over more training. Needs: an event-driven engine instead of rounds (sizing
  aims at a per-job duration, not a shared finish), the job's start version kept until its result arrives (for
  live verification), the order of applications in the run log (so replay stays exact), and a dashboard view of
  versions instead of rounds. Protocol messages mostly stay; "round" becomes "version".

(Server-side optimizers, FedAvgM / FedAdam / FedYogi, were taken out of this list and built: see
assumptions.md, "Server-side optimizers".)

**Why it's parked:** federated averaging (weighted by samples) comes first; the strategy interface makes
these drop-in additions later.

**Brings it back:** the proof of concept works and M11 can log runs, so comparisons are possible.

## Async: learned job lengths per device
**Idea:** tune each device's job duration (and with it its share of the data) from the run logs, longer for steady
fast devices, shorter for ones that stall.
**Why it's parked:** the first async version sizes every job to `target_seconds`, which kept staleness low; the
comparison has to show where the time goes first.
**Brings it back:** LAN logs showing stalls or idle time that a different job length would remove.

## Async: other staleness rules
**Idea:** functions other than 1/sqrt(1 + s) (polynomial, hinge), or dropping results older than some staleness.
**Why it's parked:** FedBuff's function is the published default.
**Brings it back:** the simulated baby GPT, where async with AdamW took 2x sync's time with most updates 1 version
stale (docs/benchmarks.md): a harsher rule is the first thing to try.

## Async: delayed Nesterov as its own server optimizer
**Idea:** Liu et al. 2024's fix for momentum in async Local-SGD: plain steps between momentum steps every N updates.
**Why it's parked:** a buffer of K with `fedopt` momentum stepping once per buffer covers it in spirit.
**Brings it back:** async `fedopt` momentum runs that do worse than async `fedavg`.

## Async: optimizer state kept between a device's jobs
**Idea:** let a device keep its AdamW/Muon state from one job to the next instead of starting from zero.
**Why it's parked:** zero state keeps verification and replay exact without sending state (assumptions.md,
"Transformers").
**Brings it back:** AdamW async runs where restarting Adam each job is the measured cost.

## Async: overlap a device's next probe with its upload
**Idea:** send the next job's probe while the previous result uploads, hiding one round trip per job.
**Why it's parked:** small next to a 5 s job.
**Brings it back:** short jobs or slow links where per-job overhead shows in the logs.

## Network: prefetch in sync mode
**Idea:** download a device's next-round data while it trains this round.
**Why it's parked:** in sync mode every device starts a round together after averaging and chunk sizes come from
that round's probe, so it needs its own design. Async mode has it.
**Brings it back:** sync LAN runs where the data download is a visible share of the round.

## Network: compressing uploads
**Idea:** byte-shuffle + gzip in the browser (`CompressionStream`) for weight uploads.
**Why it's parked:** about 4% smaller, measured; not worth the CPU time on the device. For float16 changes zstd
saves about 10% (`nanogpt-char` uploads, 2026-11-14), still not much for a browser-side cost.
**Brings it back:** a browser zstd encoder, or models whose uploaded weights compress better.

## Network: peer-to-peer weight sharing
**Idea:** devices pass a version's weights to each other (WebRTC), so the host sends them once.
**Why it's parked:** a large subsystem (connections, NAT, trust between devices).
**Note (2026-11-16):** it eases the host's link rather than the total bytes; one of the structure ideas above.
**Brings it back:** the host's uplink being the limit with many devices.

## Network: a disk cache on the device
**Idea:** keep weights or data in the browser's storage across page reloads.
**Why it's parked:** devices keep no dataset copy by decision, and weights change every job.
**Brings it back:** long runs where devices reload often.

## Network: speculative start
**Idea:** a device fetches the newest weights while it trains and starts its next job from them at once.
**Why it's parked:** declined 2026-11-10: jobs would start from weights up to one update older (more staleness).
**Brings it back:** LAN logs showing the weights download dominating job time, with a measured cost in staleness.

## Protocol support for gradients
**Idea:** let the protocol send back either weights or gradients, with the host telling the device which.

**Why it's parked:** only federated averaging (weights back) is built now. Gradient averaging needs it,
and the exported graph would need a variant that outputs gradients instead of applying the optimizer.

**Brings it back:** implementing synchronous gradient averaging from the list above.

## Nesterov outer step with a gentler step, on a bigger model
**Idea:** DiLoCo's Nesterov outer optimizer (`server_optimizer = "nesterov"`, built) with a smaller outer lr
(0.1-0.3) or momentum (~0.5).
**Why it's parked:** at DiLoCo's 0.7 / 0.9 it never reached validation 1.45 on Baby GPT over the LAN (2026-11-13,
docs/benchmarks.md): the ~7x step overshoots when one device (the RTX) dominates the average and each round is
already 2,500+ AdamW steps; Baby GPT reaches its floor within ~10 rounds, so there is little to speed up.
**Brings it back:** a bigger model and dataset (more rounds before the floor) or more equal devices, closer to
DiLoCo's 8 equal workers.

## Matrix hardware through subgroup matrix (looked at 2026-12-30)
**Idea:** WebGPU's experimental subgroup-matrix extension uses the GPU's matrix units; the GPU Goldmines paper (arXiv 2610.17321)
lists 48.7 TFLOP/s at float16 on an RTX 5080, against ~14 for our float32 kernels on `nanogpt-char`'s matmuls.
**Why it's parked:** Chrome 159 offers no configurations on the RTX 5080 here; on the Mac M4 it offers f32 and f16 8x8x8 only behind
`--enable-unsafe-webgpu`. On NVIDIA only float16 has been shown (ONNX Runtime PR 32937, Linux Vulkan), so training would need mixed
precision; Khronos (SIGGRAPH 2026) reports no huge gain over plain code on an M1 Pro, with M5 the first Apple chip with matrix units.
The extension is still being standardized.
**Brings it back:** Chrome offering it without a flag, with float32 or float16 configurations on the devices we train on.
