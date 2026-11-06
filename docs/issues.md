# Issues (open questions and risks)

Answer one, then record the answer in [assumptions.md](assumptions.md) and delete it here.
Module numbers (M1–M11) refer to [plans.md](plans.md).

## Top-level (answer first, they shape everything)
- **B2. Round cycle: probe → size → train → average (follows from B).**
  - Default target round time (probe size is one batch, B, so that's set by the batch size).
- **C. Trust (later).** First target is decided: own devices on the LAN, no authentication. Still open: will strangers' devices
  ever join? If so they need authentication, verification and protection against bad weight updates.

## Contracts
**Protocol spec (M6)**
- Exact fields for each control message, and the URL scheme for bulk objects.
- Content ID: which hash (e.g. SHA-256), and does the device check it?
- Uploads: how a `POST` is tied to a device and round, and what the host does with uploads from an old round.
- Later, not for the proof of concept: resumable transfers (HTTP Range), compression (float16, weight deltas), WebTransport for control.

## By module
**M2 Exporter**
- Later (more-ops sub-project): with a stateful optimizer like Adam, is optimizer state averaged across devices
  like the weights, reset each round, or kept per device? Averaging it roughly triples transfer for Adam.

**M4 Kernels / M5 Runtime**
- First op set comes from the tracing spike (build order step 0). Plan for growing it: each new model's trace
  lists the ops it needs; missing ones become new kernels with torch-generated expected outputs.
- Measure later: at what model size does a laptop or phone run out of GPU memory?
- Check once running: how much does Chrome slow a worker's WebGPU work when its tab is hidden? (Sizing absorbs it either way.)
- Check: does the `webgpu` npm package run on this Windows machine (and the Mac)? Fall back to Playwright + headless Chrome if not.

**M10 Data pipeline**
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

**M9 Dashboard**
- Visual layout (decide when building it; content is decided).

## Risks
- `make_fx` / core ATen decomposition APIs aren't fully stable, so the graph can change between torch versions.
- Browser GPU limits (buffer size, workgroup limits) vary by device and may cap model and chunk size.
- Chrome slowing down background tabs could stall training on a device that isn't in view.
- Data transfer becomes the bottleneck as datasets grow (spiral is tiny, MNIST is ~11 MB).
