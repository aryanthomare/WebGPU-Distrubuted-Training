# Issues (open questions and risks)

Answer one, then record the answer in [assumptions.md](assumptions.md) and delete it here.
Module numbers (M1–M11) refer to [plans.md](plans.md).

## Top-level (answer first, they shape everything)
- **A2. Research setup (follows from A being a research project).**
  - Should the training algorithm be swappable (federated averaging now; synchronous gradient averaging,
    async updates, different local step counts later) so they can be compared on the same hardware?
  - Reproducibility: fixed seeds, recording torch version and device info with each run.
- **B2. Round cycle: probe → size → train → average (follows from B).**
  - **A 5–10 sample probe misjudges speed.** GPU time has a large fixed cost per step (dispatch, sync) and
    network latency adds a fixed cost per round, so a tiny probe looks slow and its time doesn't scale linearly
    to a big chunk. Fix: model time = fixed cost + per-sample cost × n, fitted from the probe *and* the previous
    round's main chunk (two very different sizes give both numbers). Or smooth over several rounds.
  - Does the probe count as training (real samples, its weight updates kept) or is it timing only?
  - Cost per round: the probe adds an extra round trip before every main chunk. Probe every round,
    or every k rounds and use main-chunk timings in between?
  - Measure latency and compute separately (device reports GPU time; host measures send → result)
    so M11 can log both and the sizing uses both.
  - **Averaging rule with unequal N (research risk).** When devices take different numbers of local steps,
    plain federated averaging is biased toward the devices that took more steps ("objective inconsistency",
    the problem FedNova was designed to fix). Weight by share size, by steps × batch size, or normalise each
    update by its step count? Good first experiment for M11.
  - Does N scale only through step count, or can batch size scale too?
  - What exactly the client reports as performance: GPU compute time only, or the whole round including
    downloads/uploads? (GPU-only says how fast the GPU is; whole round says whether it meets the deadline.)
  - Config values: probe size, target round time, and a cap on how much a device's chunk can change per round
    (to stop it swinging back and forth).
  - Device memory limits cap chunk size, separate from speed.
  - Pipelining: can the next chunk download while the current one trains, so transfer time is hidden?
- **C. Trust (later).** First target is decided: own devices on the LAN, no authentication. Still open: will strangers' devices
  ever join? If so they need authentication, verification and protection against bad weight updates.
- **D. Proof-of-concept done criteria.** Proposal in [plans.md](plans.md). Confirm or change.

## Contracts
**IR spec (M1)**
- Use ATen op names directly, or our own smaller set that the exporter converts to? ATen is simpler; our own set keeps devices independent of PyTorch version changes.
- JSON vs binary? Our own format vs an existing one (ONNX, PyTorch's exported program)?
- float32 only, or float16 too?
- How batch inputs are declared (fixed batch size? a batch index as an input?).

**Protocol spec (M6)**
- Exact fields for each control message, and the URL scheme for bulk objects.
- Content ID: which hash (e.g. SHA-256), and does the device check it?
- Uploads: how a `POST` is tied to a device and round, and what the host does with uploads from an old round.
- Later, not for the proof of concept: resumable transfers (HTTP Range), compression (float16, weight deltas), WebTransport for control.

## By module
**M2 Exporter**
- Optimizer inside the graph, or applied by the device?
- Which capture tool: `make_fx`, `torch.export` or AOTAutograd? Each trades stability against what it can capture.
- Random ops (dropout), changing shapes, batchnorm running statistics: how to represent them?

**M4 Kernels / M5 Runtime**
- First op set and the plan for growing it.
- GPU memory needs: at what model size does a laptop or phone run out?
- Run in a background web worker? How to cope with Chrome slowing down background tabs?
- Also run headless in Node (the `webgpu` npm package) so kernel tests run without a browser?

**M7 Coordinator**
- Per-device work sizing: see B2.
- Minimum devices per round? Stop rule (fixed rounds vs target loss)?
- Save checkpoints so a host restart can resume?
- Self-signed warning OK, or use mkcert for proper local certificates?
- How devices find the host: typed IP, QR code, mDNS (automatic local discovery)?
- Allow only approved devices to join?

**M8 Device agent**
- What a device reports: GPU info, limits, a benchmark score?
- Stable device ID across reconnects?

**M10 Data pipeline**
- How minibatches are selected within a chunk: the runtime moves through it, or the graph takes a batch index?
  (Shuffle order is the host's job: it samples chunks without replacement.)
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

**M11 Experiment runner + metrics**
- Log format: one JSON-lines file per run, CSV, or something like TensorBoard?
- Which metrics are always logged vs optional? Does the dashboard (M9) read the same log?
- How runs are named and compared (a script that plots several runs side by side?).

**Verification (M3 in live rounds)**
- Tolerance, given that GPUs add up numbers in a different order?
- Check every round or only sample some? What happens when a device fails the check?

**M9 Dashboard**
- What to show and whether to export logs/results.

## Risks
- `make_fx` / core ATen decomposition APIs aren't fully stable, so the graph can change between torch versions.
- Browser GPU limits (buffer size, workgroup limits) vary by device and may cap model and chunk size.
- Chrome slowing down background tabs could stall training on a device that isn't in view.
- Data transfer becomes the bottleneck as datasets grow (spiral is tiny, MNIST is ~11 MB).
