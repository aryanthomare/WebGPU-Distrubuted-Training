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
- Mac dev setup needs Node 20+ (brew node@20 is keg-only: add its bin to PATH), Google Chrome, and a `.venv` with torch 2.13.0 + numpy + aiohttp + cryptography + pytest (Homebrew Python refuses system pip installs, PEP 668).

**M7 Coordinator**
- Evaluation, averaging and checkpoints run on the server's event loop. Fine for the spiral MLP; for bigger models
  move them off the loop, or the 5 s heartbeat could miss while the host is busy.
- Measure on real hardware: how much do fast devices idle waiting for the slowest probe each round?
- **Full verification checks cost CPU time:** M3 takes 0.26 ms per spiral step on the PC (about 6 s for a 24k-step
  chunk, three times a 2 s round). They run on one worker thread, so with bigger models (MNIST CNN) or many devices
  they can fall behind. Options then: parallel workers, checking a sample of steps, or a larger K.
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

**M10 Data pipeline**
- MNIST encoding: send images as uint8 and convert to float on the GPU, or as float32? The 60k training images
  are ~47 MB as uint8 vs ~188 MB as float32, before splitting across devices. Needs uint8 in the tensor encoding spec.

## Risks
- `make_fx` / core ATen decomposition APIs aren't fully stable, so the graph can change between torch versions.
- Browser GPU limits (buffer size, workgroup limits) vary by device and may cap model and chunk size.
- Chrome slowing down background tabs could stall training on a device that isn't in view.
- Data transfer becomes the bottleneck as datasets grow (spiral is tiny, MNIST is ~11 MB).
