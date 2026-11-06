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
