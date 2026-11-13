# Accuracy: validation split, best round, dropout (design, approved in chat 2026-11-12)

First of three projects agreed 2026-11-12, in this order: accuracy, network footprint (lossy weight transfer), GPU
kernels (Mac matmul, multi-output kernels). The other two get their own designs.

## Problem
Baby GPT on the LAN reaches ~1.50 test loss at round ~40, then overfits (docs/benchmarks.md, "Learning-rate schedule
and overlapping text windows"). Lower needs regularisation or stopping at the best round. The exporter refuses random
ops, so there is no dropout, and the host keeps no best round. The one held-out set would both pick the round and
report the number.

## Success
Baby GPT (current model and settings) reaches a best-round **test** loss below the re-measured baseline by more than
the spread across seeds, in simulation and then on the LAN. Then the same check on `nanogpt-char`.
If no dropout rate helps, that is reported as the result; the bigger model is the next thing to try, not more tuning.

## Must hold
- Live verification and replay match M3 exactly on every device.
- Every existing config behaves as it does now (all new settings default to off).

## Part 1: validation split and best round (host only, no spec change)

**Split.** `[data] val_fraction`, default 0 (off).
- Text with `window_stride`: by position, train, then validation, then test (test stays the end of the text). Baby GPT:
  `val_fraction = 0.05`, `test_fraction = 0.05`.
- Other models: validation is a random slice like the test set, drawn with the run's seed.
- No training window overlaps either held-out part.

**Each round.** The host evaluates both sets and logs both. Validation drives decisions; test is only reported. With
`val_fraction = 0` the one set does both, as today.

**Best round.** When the validation loss improves, the host writes `checkpoints/best-NNNNN.wgts` (NNNNN = the round),
then `checkpoints/best.json` (round, validation loss, test loss), then deletes the older best weights, so a crash
between the writes never pairs one round's weights with another's numbers. It logs a `best` event. The weights before
any training count as round 0's. Periodic checkpoints and resume are unchanged; a resumed run
keeps its best-so-far.

**Stopping.** `[rounds] patience`, default 0 (off): stop after that many rounds with no better validation loss,
`stopped_by = "patience"`. `target_loss` and `target_accuracy` read the validation set when there is one.

**End of run.** The summary reports the best round and its test loss next to the final round's.
`host.experiments.sample` uses the best weights by default, with a flag for the final ones.

**Modes.** Sync and async (both engines evaluate after each update).

**Dashboard.** The loss chart gains the validation line and a marker on the best round.

**Tests.** Split sizes and no overlap between the three parts; best tracks the lowest validation loss; patience stops
at the right round; resume keeps the best-so-far; old configs give identical results.

## Part 2: dropout (graph version 4)

**Config.** `[train] dropout`, default 0, passed to the nanoGPT model builders, which apply it where nanoGPT does:
after the embeddings, on the attention weights, on each block's two outputs. An error on a model without dropout.
At 0 the exported graph is identical to today's.

**Export.** While tracing, each dropout call (including the one in `scaled_dot_product_attention`, refused today)
becomes `x * mask`, with `mask` from the new op. The gradient is a multiply by the same mask: nothing new.

**Op `dropout_mask`.**
- Inputs: `seed` (int32) and `step` (int32), each reinterpreted bit for bit as an unsigned 32-bit word (a negative
  seed gives the same bits in M3 and WGSL). Attributes: `p`, `stream` (the index of this dropout layer in the graph),
  the output shape, `threshold` t = round(p × 256), and `scale` = 1 / (1 − t / 256) as a float32. The rate that
  runs is t / 256 (p = 0.1 runs at 26 / 256 = 0.1016); `scale` uses it, so the expected value is kept exactly.
- 8 masks per Threefry call (changed 2026-11-12: one word per element cost M3 68-126 ms per Baby GPT step, against
  ~26 ms for the whole step). Element e: Threefry2x32 (20 rounds) with key (seed, stream) and counter
  (step, floor(e / 8)) gives words w0, w1. Byte b = e mod 8 is byte b of w0 for b < 4, else byte b − 4 of w1, least
  significant byte first. The element is `scale` when that byte >= t, else 0.
- 32-bit add, rotate and xor only, so M3 and WGSL give the same bits.
- Element-wise, so the device's fusion should fold it into the multiply that reads it (checked by kernel counts).

**Seed and step use existing roles.**
- `seed`: a `hyper` input, in the job's `hyper` object next to `lr`. The host derives it from the run seed, the round
  (async: the job) and the device, so no two jobs share masks, and logs it for replay.
- `step`: a `state` input the graph increments each step. State starts at zero when weights are set and carries
  through the probe and every chunk part, so no step repeats a mask within a job.

**Reference.** PyTorch's own masks can't be reproduced on a GPU, so for dropout M3 is the reference. The rate and
placement still come from the PyTorch model, and everything else stays checked against PyTorch.

**Spec changes.**
- `spec/ir.md`: version 4 adds `dropout_mask` (exact arithmetic, test vectors) and lets `hyper` and `state` inputs be
  `int32`. A graph without dropout stays version 3.
- `spec/protocol.md`: `hyper` may carry an integer `seed`. No new messages or fields.

**Evaluation.** The host evaluates with the model in eval mode (dropout off).

**Failures.** A device page that doesn't know version 4 refuses the graph, as for any unknown version. The exporter
refuses a dropped tensor with 2^32 elements or more, and a `p` whose threshold t is 0 or 256 (p below 1/512 or
above 1 − 1/512).

**Tests.**
- Threefry's published vectors in M3 and in the GPU kernel, and the byte order (element e against words w0, w1).
- Mask statistics in Python: fraction dropped; no correlation across neighbours, steps or streams.
- The exported step against PyTorch: exact at `p = 0`; at `p > 0` with PyTorch's dropout patched to use our mask.
- Fixtures: a small GPT with dropout through the GPU runtime against M3, on the RTX, the Mac and the iPhone.

## Part 3: measurement
1. **Baseline:** today's Baby GPT on the 90 / 5 / 5 split (batch 12, AdamW lr 1e-3, `window_stride = 8`).
2. **Sweep, simulated** (`host.experiments.compare`, rtx5080 / m4 / iphone speeds): dropout 0, 0.1, 0.2; each until the
   validation loss turns upward or 100 rounds; three seeds each. Record the best validation loss, its round, and the
   test loss at that round.
3. **Also reported:** how much later overfitting starts; dropout's step-time cost on each device.
4. **LAN:** one run at the best rate with `patience` on; live verification passing throughout. With the PC off: the Mac
   hosts, the Mac and the iPhone train (two devices, noted as such).
5. **Bigger model:** `nanogpt-char` with dropout 0.2, simulated. Its LAN run waits for the network project (80 MB a
   job today).

## Build order
Two plans, each test-first and reviewed (CLAUDE.md, "Adding a new feature"):
1. Part 1, then the baseline.
2. Part 2 (specs, M3, export, GPU kernel, config), then the sweep and the LAN run.

## Docs
Results in `docs/benchmarks.md`. "Random ops" (the dropout half) and "Patience / early stopping" leave
`docs/future.md`; batchnorm stays parked. The decisions go under Decided in `docs/assumptions.md`.
