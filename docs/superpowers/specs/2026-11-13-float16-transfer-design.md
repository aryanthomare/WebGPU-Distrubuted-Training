# Float16 transfers: weights down, changes up (design, approved in chat 2026-11-13)

Stage 1 of "send less over the network per round", agreed 2026-11-13. Stages 2 (8-bit downloads as changes from the
copy a device holds) and 3 (8-bit uploads with error feedback) are parked; each is built only if measurements after
the stage before show the network is still the limit (Docs, below).

## Problem
Weights are ~98% of a job's bytes, and lossless compression leaves them at 82-85% of raw (AdamW changes every bit):
a `nanogpt-char` job moves ~37 MB of weights down and ~43 MB up, ~240 MB through the host per round with 3 devices,
several seconds of a 15 s round over Wi-Fi. That holds back `nanogpt-char` on the LAN and limits how many devices one
host can serve. Devices also spend CPU time on it: every download is byte-unshuffled in JavaScript, and every upload
copies the full float32 weights back from the GPU.

## Success
- Bytes per job at most 55% of today's, for Baby GPT and `nanogpt-char` (`scripts.measure_network`).
- Encode plus decode under 1% of a round on the RTX 5080, the Mac M4 and the iPhone.
- Baby GPT on the LAN (15 s rounds, 8 minutes, `float32` vs `float16`, two runs each, alternating): float16's time to
  validation loss 1.45 and best validation loss within the spread of the float32 runs.
- Every check passes, except the known long-job full-check failures (docs/issues.md).
If all hold, `float16` becomes the setting in `configs/nanogpt-baby-lan.toml` and `configs/nanogpt-char-lan.toml`.

## Must hold
- Replay keeps today's guarantee: simulated runs reproduce bit for bit; browser runs within GPU rounding. No extra
  logging.
- `[network] weights = "float32"` (the default) behaves exactly as now, byte for byte.
- Training stays float32 on every device; only the wire format changes. No optional WebGPU features.

## Design
**Downloads: weights as float16.** The host rounds its float32 master weights to float16 (the rounding rule below)
and serves that tensor set, zstd-compressed, without byte shuffle. The device turns it into float32 on the GPU (one
kernel) and trains from those values. Call them `start`: exactly representable in float16, held as float32.

**Uploads: the round's change as float16.** After training the device computes `change = trained - start` on the GPU,
picks a power-of-two scale per tensor, rounds `change * 2^s` to float16 and copies the result back (half the bytes of
today's readback). No error feedback: float16 keeps 11 bits of relative precision per value, so changes shrink by a
tiny fraction instead of rounding to zero.

**Per-tensor scale.** `s` is the integer such that the largest `|change * 2^s|` is in [2^14, 2^15) (below float16's
maximum 65,504, so overflow is impossible); `s = 0` for an all-zero tensor. Multiplying by a power of two is exact, so
the scale adds no rounding. Sent as `scale_exp` in the tensor's header entry; the decoder multiplies by `2^-s`.

**Rounding rule (in `spec/encoding.md`, with test vectors).** float32 -> float16: round to nearest, ties to even;
results below float16's smallest normal are kept as subnormals (never flushed to zero); a value that would overflow
is an encoder error (the scale prevents it for changes; a weight beyond 65,504 makes the host refuse float16 at
the start of a run, or stop the run with that error if one grows past it).
NaN and infinity are encoder errors. The device does it with integer operations in WGSL, the host with numpy integer
operations: WGSL's `pack2x16float` doesn't guarantee one rounding across GPUs, so it isn't used. Decoding (float16 ->
float32) is exact.

**Host combine keeps full precision.** The host keeps its float32 master `G`. A device's result is
`G + change` (for its job's start version in async mode), formed in float32, so the strategies (`fedavg`, `fedopt`,
async staleness weighting) are unchanged and the master never loses the bits below float16. The device trained from
`start = f16(G)`; that difference is the usual mixed-precision master-weights arrangement.

**Checks and replay.** M3 starts from the same `start`. Quick checks (losses) are unchanged. Full checks compare the
device's decoded change with M3's change put through the same scale and rounding, under today's `round_tolerance`
(float16's rounding is ~2^-12 of a change, far inside 0.05). Replay re-runs M3 from `start` and applies the same
encoding, so simulated runs stay bit-exact.

**Edge cases.**
- A tensor that didn't change: `scale_exp` 0, all zeros.
- A non-finite change (a diverged device): the device reports a failed job instead of uploading; the host's existing
  drop path returns the samples to the pool and the run continues.
- Joining mid-run, rejoining, a dropped round: nothing special; every download is a full float16 copy.
- The weights cache (protocol 3) keys on content ID as now; float16 sets are their own objects.

**Config and versions.** `[network] weights = "float32" | "float16"`, default `"float32"`; it may not change on
resume. `spec/encoding.md` version 2 adds wire dtype `float16` (logical `float32`) and `scale_exp`.
`spec/protocol.md` version 4: in a float16 run, `job` says the weights are float16 and the upload is a change set
(`"result_kind": "change"`), and the device uploads changes; a page that doesn't know version 4 is refused
(`protocol_version`).

## Tests
- Rounding vectors in the spec (ties to even, rounding up into the next power of two, subnormals, zero, -0, the
  largest finite value, the scale of an all-zero tensor): host and WGSL kernel give identical bits, on the RTX, the
  Mac and the iPhone (the phone through a bench `call` job).
- Encode/decode round trips for weights down and changes up, every tensor size the models use (odd element counts
  included: two float16 values per 32-bit word).
- Simulated float16 runs (sync, async, `fedopt`, resume) replay bit for bit; an end-to-end headless Chrome run passes
  its live checks; a non-finite change is dropped and the run goes on; a version-3 page is refused.

## Measurement
1. Bytes per job, `scripts.measure_network`, Baby GPT and `nanogpt-char`, float32 vs float16.
2. Decode and encode time on the RTX, the Mac and the iPhone (bench jobs), against today's JavaScript unshuffle.
3. The Baby GPT LAN comparison above (`scripts.lan_series` variants `sync` and `sync,weights=float16`).

## Not in this stage
- 8-bit downloads as changes from the copy a device holds (stage 2) and 8-bit uploads with error feedback (stage 3).
- Logging uploads so browser runs replay bit for bit.
- Overlapping transfers with training (the idle-time project), the iPhone's share on `nanogpt-char` (slow devices),
  host CPU load from verification checks.

## Docs
`spec/encoding.md` (version 2), `spec/protocol.md` (version 4); `docs/assumptions.md`: "lossless only" replaced by
this decision under Decided; `docs/future.md`: stages 2 and 3, each with what brings it back (stage 2: downloads
still the limit after stage 1; stage 3: uploads still the limit after stage 2); `docs/benchmarks.md`: the results;
CLAUDE.md's network line.
