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
- Check once running: how much does Chrome slow a worker's WebGPU work when its tab is hidden? (Sizing absorbs it either way.)
- Mac dev setup needs Node 20+ (brew node@20 is keg-only: add its bin to PATH), Google Chrome, and a `.venv` with torch 2.13.0 + numpy + pytest (Homebrew Python refuses system pip installs, PEP 668).

**M7 Coordinator (input for the 3b plan)**
- The 3a engine calls devices one at a time and checks the deadline only after a call returns. Real devices need
  probes sent to all at once, a host-side timeout per phase, and chunk samples taken in device-ID order (at round
  start in deterministic mode; after each probe otherwise, with replay recording the samples).
- A single deadline miss removes a device until it rejoins; 3b's reconnect path must bring it back.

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
