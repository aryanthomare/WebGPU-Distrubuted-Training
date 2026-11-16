# Lossless coding of float16 transfers (design, approved in chat 2026-11-16)

Next step of the network project after float16 transfers (stage 1). The user ruled out going below float16
(2026-11-16, docs/future.md), so this stage saves bytes without changing a single bit of what is sent.

## Problem
A float16 job still moves ~42 MB for `nanogpt-char` and ~3.3 MB for Baby GPT. zstd saves almost nothing on float16
weights as they are laid out today, and uploads are not compressed at all. A probe (2026-11-16, real weights and
trained changes) found where the redundancy is: the high byte of each float16 value (sign, exponent, top two
mantissa bits) compresses to about 66% of its size, because exponents cluster within a tensor; the low byte is noise
(100%). Interleaved, a compressor barely sees it; grouped into planes, it does:

| Set (float16, params only) | raw | zstd today | 2 planes + zstd 3 | 2 planes + gzip 6 |
|---|---|---|---|---|
| Baby GPT weights | 1.608 MB | 92% | 87% | 86% |
| Baby GPT change (300 steps) | 1.608 MB | 92% | 87% | 86% |
| `nanogpt-char` weights | 21.490 MB | 92% | 85% | 86% |
| `nanogpt-char` change (20 steps) | 21.490 MB | 89% | 81% | 83% |

Compressing costs the compressor's time: gzip ran at 40-75 MB/s on the M4 (Python's zlib, which browsers'
`CompressionStream` resembles), so a `nanogpt-char` upload costs ~0.5 s of device CPU to save ~3.7 MB. On a fast LAN
that is more time than the bytes it saves; on a slower link, or with many devices sharing the host's link, it pays.
Downloads have no such cost: the host compresses once per round and the browser decompresses fast.

## Success
- Bytes per job (`scripts.measure_network`, uploads counted as sent): with `compress_uploads` on, at least 10% below
  today's float16 figures for Baby GPT and `nanogpt-char`; downloads alone smaller for both.
- Device time added per job, on the RTX 5080, the Mac M4 and the iPhone, for both models: decode of shuffled
  weights no slower than today's float16 decode by more than 1% of a 15 s round (150 ms); the upload's shuffle and
  gzip measured and reported.
- A LAN config turns `compress_uploads` on only if the upload's shuffle plus gzip takes under 2% of its round
  (300 ms for 15 s rounds) on the slowest device that config uses.
- Every check passes, except the known long-job full-check failures (docs/issues.md).

## Must hold
- Lossless: the tensors a device trains from and the change the host combines are bit-identical to today's float16
  path. Checks, replay (simulated runs bit for bit; browser runs within GPU rounding) and training results unchanged.
- `[network] weights = "float32"` runs behave exactly as now, byte for byte.
- No optional WebGPU features; `CompressionStream("gzip")` only (Chrome, Safari 16.4+; no zstd in browsers).

## Design
**Two-plane shuffle for float16.** `spec/encoding.md` (still version 2) allows `"shuffle": 2` on a tensor whose
wire dtype is `float16`: its `2n` bytes are stored as plane 0 (the low byte of every value, in element order) then
plane 1 (the high bytes), so value i's bytes are `data[i]`, `data[n + i]`. `scale_exp` is unaffected. `"shuffle": 4`
stays float32-only; any other value or combination is a decode error, as now. A version-2 decoder from before this
change refuses such a set with that error; `spec/protocol.md` version 5 keeps old pages away from it.

**Downloads.** In a float16 run the host encodes the weights set with every float16 tensor shuffled (2 planes) and
the float32 ones as today (4 planes). The store's gzip and zstd copies and the 10% rule are unchanged; with the
planes the zstd copy is kept. The device decodes shuffled float16 tensors without a JavaScript unshuffle pass on the
weights (the GPU decode reads the planes, or the planes go to the GPU and a kernel undoes them; the plan picks one).

**Uploads.** In a float16 run the device's change set is always 2-plane shuffled (lossless, same size; it is what
makes gzip worth it). If the `job` says `"upload_encoding": "gzip"`, the device compresses the set with
`CompressionStream("gzip")` and posts it with `Content-Type: application/gzip` (revised 2026-11-16 from
`Content-Encoding: gzip`: aiohttp inflates a `Content-Encoding` body itself, before the handler, accepting a truncated
gzip and refusing other encodings with its own 400, so the host could neither cap it nor answer as below). The host
inflates the body before anything else, refusing (413) once the inflated bytes pass today's limit (1.1x the expected
weights size), so a small body cannot inflate without bound; a body that isn't one complete gzip member (corrupt,
truncated, trailing bytes) is a 422. Everything after that (decode, the change checks, the content ID, which is
taken from the inflated set) is as today. An upload with any other `Content-Type` is accepted as now.

**Config.** `[network] compress_uploads = true | false`, default `false`; `true` requires `weights = "float16"` (a
config error otherwise) and may not change on resume. When `true`, every float16 `job` carries
`"upload_encoding": "gzip"`.

**Simulated devices and replay.** Simulated devices encode their changes the same way (shuffled; the gzip step is
skipped: it is lossless and only the wire sees it). Replay decodes the same tensors, so nothing it compares changes.

**Protocol 5.** A float16 run's `probe` weights may hold shuffled float16 tensors; a `job` may carry
`upload_encoding`; uploads may be gzip-encoded. A page that doesn't send `protocol: 5` is refused
(`protocol_version`), as with every bump.

## Tests
- Encoding: shuffled float16 round trips (host and device decoders) for odd and even element counts, zero-element
  tensors and scaled changes; `shuffle: 2` on float32, `shuffle: 4` on float16, and other values are decode errors on
  both sides; a shuffled set is deterministic and has its own content ID.
- The test-vector fixtures (`fixtures/transfer/`) gain shuffled sets; host and device decode them to the same bits.
- Device: decoding shuffled weights gives the same float32 buffers as decoding the unshuffled set; the change set
  uploaded with and without gzip decodes on the host to identical tensors.
- Host upload path: a gzip body inflates and decodes; a body that inflates past the limit is 413 without inflating
  all of it; corrupt, truncated or trailing-byte gzip is 422; an uncompressed upload still works.
- Config: `compress_uploads` without float16 is refused; a resume that changes it is refused.
- Simulated float16 runs (sync, async) with `compress_uploads` replay bit for bit; an end-to-end headless Chrome run
  passes its live checks with `compress_uploads` on; a version-4 page is refused.

## Measurement
1. Bytes per job, `scripts.measure_network`, Baby GPT and `nanogpt-char`, float16 before vs after, uploads raw and
   gzip.
2. Device time on the RTX, the Mac and the iPhone (bench jobs): decode of shuffled vs unshuffled weights; the
   upload's shuffle and `CompressionStream` gzip, for both models.
3. From 2, `compress_uploads` in `configs/nanogpt-baby-lan.toml`, `nanogpt-baby-lan-async.toml` and
   `nanogpt-char-lan.toml` by the 300 ms rule above.

## Not in this stage
- Syncing part of the model each round (Streaming DiLoCo), longer rounds, peer-to-peer distribution
  (docs/future.md); any transfer below float16 (ruled out).
- Compressing float32 uploads; zstd uploads (no browser support); streaming upload bodies.
- A custom entropy coder for the high-byte plane.

## Docs
`spec/encoding.md` (two-plane shuffle), `spec/protocol.md` (version 5: shuffled float16 weights, `upload_encoding`,
gzip uploads, the 413/422 cases); `docs/benchmarks.md`: the results; `docs/future.md`: "Lossless coding of float16
sets" marked built with its numbers; `docs/assumptions.md` if a config default changes; CLAUDE.md's network line.
