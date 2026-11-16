# Tensor encoding spec

**Status:** draft v0 (version 2 added for float16 transfers). **Implemented by:** host (Python: M2, M3, M7, M10, M11) and device (JS: M5, M8, M10).
Used by: [ir.md](ir.md) (dtype names), [protocol.md](protocol.md) (every bulk object that holds tensors).

## New choices this draft makes (review these)
Everything else follows decisions already in [docs/assumptions.md](../docs/assumptions.md).
1. **One format for everything:** a *tensor set* file. A single tensor is a set with one entry.
2. **A small JSON header followed by raw data**, not a pure binary header. It's easy to read when debugging and matches the IR's use of JSON.
3. **Little-endian, row-major, packed.** No strides.
4. **Every tensor's data starts on a 256-byte boundary**, so the device can upload a whole file into one GPU buffer and bind each tensor directly (256 is WebGPU's usual `minStorageBufferOffsetAlignment`).
5. **Deterministic bytes:** the same tensors always encode to the same bytes, so their SHA-256 content ID is stable.

## What it encodes
| Object | Tensors in the set | Names |
|---|---|---|
| Global weights / result weights | every parameter | `state_dict` keys, e.g. `0.weight`, `0.bias` |
| Probe batch | `x`, `y` with first dimension B | IR batch input names |
| Data chunk | `x`, `y` with first dimension a multiple of B | IR batch input names |

The IR graph itself is JSON and is **not** a tensor set ([ir.md](ir.md)).

## Dtypes
Each tensor has a **logical dtype** (what PyTorch and the IR see) and a **wire dtype** (what the bytes and GPU kernels use).

| Logical dtype | Wire dtype | Bytes | Rule |
|---|---|---|---|
| `float32` | `float32` | 4 | as is |
| `int32` | `int32` | 4 | as is |
| `int64` | `int32` | 4 | encoder **fails** if any value is outside [−2³¹, 2³¹−1] |
| `bool` | `uint32` | 4 | `false` → 0, `true` → 1; decoder treats any non-zero as `true` |
| `uint8` | `uint8` | 1 | **reserved** for MNIST images; not used in the proof of concept |
| `float32` | `float16` | 2 | **version 2.** Rounded as in "Float16" below; decoded exactly, then scaled by `2^-scale_exp` |

Any other dtype (float64, complex…) is an encoder error, and so is a float16 *logical* dtype: float16 exists only on
the wire, for tensors whose logical dtype is `float32`. Decoders restore the logical dtype, so M3 gets `int64` back as
`int64`.

## File layout
```
offset 0   magic        4 bytes   ASCII "WGTS"
offset 4   version      u32 LE    1, or 2 when any tensor has wire dtype float16
offset 8   header_len   u32 LE    length of the header JSON in bytes
offset 12  header       header_len bytes, UTF-8 JSON
           padding      zero bytes up to the next multiple of 256
data       tensor data  each tensor at its `offset` (relative to the data start), zero padding between
```

The header:
```json
{"tensors":[
  {"dtype":"float32","name":"0.weight","nbytes":128,"offset":0,"shape":[16,2],"wire_dtype":"float32"},
  {"dtype":"float32","name":"0.bias","nbytes":64,"offset":256,"shape":[16],"wire_dtype":"float32"}
]}
```
- `offset` is relative to the start of the data region and is a multiple of 256.
- `nbytes` = product of `shape` × the wire dtype's size. A scalar has `shape: []` and one element.
  A tensor with a zero dimension has `nbytes: 0`.
- Data is **row-major (C order), packed, little-endian**.

## Float16 (version 2)
A `float32` tensor may be stored as wire `float16` (2 bytes per value, little-endian, same row-major packing; an
odd element count leaves the last 2 bytes of its word unused, and the next tensor still starts on a 256-byte
boundary). Its header entry reads `"dtype":"float32","wire_dtype":"float16","nbytes":2*numel` and may carry an
integer `"scale_exp": s` (default 0; |s| <= 255). The decoded value is `float16 value * 2^-s`, a `float32`.
`scale_exp` on any other wire dtype is a decode error. A float16 tensor may carry `"shuffle": 2` (Byte shuffle).

**Rounding (float32 x, scale s -> float16 bits).** Let `y = x * 2^s` (exact: a power of two only moves the exponent).
- Round to nearest, ties to even, to float16's spacing at that magnitude: 2^(k-10) for 2^k <= |y| < 2^(k+1) with
  k >= -14, and 2^-24 below 2^-14. Results below float16's smallest normal 2^-14 are kept as **subnormals**, never
  flushed to zero; a tiny value rounds to the nearest multiple of 2^-24, which may be zero (sign kept: `-0` is
  `0x8000`). A carry out of the mantissa moves to the next power of two (`2 - 2^-12` -> `2.0`; the largest
  subnormal's neighbour up is the smallest normal 2^-14).
- A result that rounds to more than 65,504 (the largest finite float16, `0x7BFF`) is an **encoder error**, and so are
  NaN and infinity. Float16 infinity and NaN patterns are a decode error.
- An encoder also refuses a tensor whose decoded value would not be a finite float32 (a maximum near float32's own
  maximum, where rounding up to 2^15 and unscaling overflows); a decoder rejects a file whose value times `2^-s` is
  beyond float32's range (for example a hand-edited `scale_exp` of -200).
- Decoding is exact: float16 -> float64 is exact, and the product with `2^-s` is exact except below float32's normal
  range, where it rounds to the nearest float32.
- The host implements this with integer operations on the float32 bit patterns (`host/transfer.py`); the device with
  `u32` operations in WGSL (`pack2x16float` is not used: its rounding isn't the same on every GPU). Both must give
  the bits of the vectors below.

**Scale.** For a tensor of changes, `s` is the integer with `2^14 <= max|x| * 2^s < 2^15` (so overflow is impossible);
`s = 0` for an all-zero or empty tensor. Weights sent down as float16 are exactly representable, use `s = 0`, and
omit `scale_exp`. Changes sent up always carry `scale_exp`, zero included.

**Versions.** An encoder writes version 2 if and only if some tensor is wire float16, and version 1 otherwise (so a
file with no float16 tensor has the same bytes as before). A decoder accepts 1 and 2; wire float16 or `scale_exp` in a
version 1 file is a decode error.

## Float16 test vectors
`fixtures/transfer/f16_vectors.json`, written by `python -m scripts.make_f16_vectors`:
`{"cases":[{"x":[float32 bit patterns as integers],"s":int,"bits":[uint16]}],"scale":[{"x":[...],"s":int}]}`.
For each case, `bits[i]` is the float16 bits of `x[i] * 2^s`; for each `scale` entry, `s` is the scale of the tensor
`x`. The cases cover ties to even in both directions, rounding up into the next power of two, 65,504, the smallest
subnormal 2^-24 and values just below it, 0 and -0, a negative of every value, `s` = 20, -3 and 163 (a float32
subnormal); the scales cover an all-zero tensor, a maximum of exactly 2^14, just below 2^15, exactly 2^15 and a
subnormal maximum. Host and device must reproduce every entry.

## Byte shuffle (lossless, optional per tensor)
Float weights barely compress as they are: the bytes of neighbouring values look unrelated. Grouping the bytes by
position makes the sign/exponent bytes of all values sit together, which a compressor can use (measured on nanoGPT
weights with zstd: 92.7% -> 85.8% of raw). Float16 values likewise: their high byte (sign, exponent, top two mantissa
bits) compresses to about 66% of its size because exponents cluster within a tensor, while the low byte is noise
(measured 2026-11-16 on Baby GPT and `nanogpt-char` weights and changes: 92% -> 85-87% of raw with zstd).

- A header entry may carry `"shuffle": 4`. It is allowed only on tensors whose wire dtype is `float32`. The
  tensor's `nbytes` bytes are then stored as 4 planes of `nbytes / 4` bytes each: plane k (k = 0..3) holds byte k of
  every value, in element order. So value i's little-endian bytes are `data[i]`, `data[n + i]`, `data[2n + i]`,
  `data[3n + i]` with n = the element count.
- A header entry may carry `"shuffle": 2`. It is allowed only on tensors whose wire dtype is `float16`. The tensor's
  `2n` bytes are then stored as plane 0 (the low byte of every value, in element order) then plane 1 (the high
  bytes): value i's little-endian bytes are `data[i]`, `data[n + i]`. `scale_exp` is unaffected.
- Decoders undo it; the decoded tensor is bit-identical to the unshuffled one. Any other `shuffle` value, or
  `shuffle` on another wire dtype, is a decode error.
- The host shuffles the float tensors of the sets it serves (weights, probe batches, chunk parts), float16 ones
  included. Devices upload float32 sets unshuffled and change sets (float16) with `"shuffle": 2`; the host decodes
  every form.
- A shuffled set is a different byte string, so it has its own content ID. An encoder is still deterministic: the
  same tensors and the same shuffle choice give the same bytes.

## Deterministic encoding
The same tensors must always produce byte-identical files:
- The tensor order is the order given by the caller: `state_dict` order for weights, `x` then `y` for batches.
- The header JSON is written with **sorted keys and no whitespace** (Python: `json.dumps(h, sort_keys=True, separators=(",", ":"))`).
- All padding bytes are zero.
- Tensors are packed in order, each at the first 256-aligned offset after the previous one.

**Content ID** = lowercase hex SHA-256 of the whole file ([protocol.md](protocol.md)).

## Decoder checks
A decoder must reject the file, with an error naming the problem, if any of these hold:
- The magic isn't `WGTS`, or the version is unknown.
- `header_len` runs past the end of the file, or the header isn't valid UTF-8 JSON of the shape above.
- A name appears twice, a dtype/wire-dtype pair isn't in the table above, or `nbytes` doesn't match the shape.
- An `offset` isn't a multiple of 256, or a tensor's data runs past the end of the file.
- `scale_exp` is present on a tensor whose wire dtype isn't float16, or isn't an integer with |s| <= 255; `shuffle` is
  present with any value other than 4 on a float32 tensor or 2 on a float16 tensor (or on any other wire dtype); a
  float16 tensor is in a version 1 file; a float16 value is infinity or NaN.

## Examples
A probe batch for the spiral MLP (B = 8): `x` is `float32 [8,2]` (64 bytes at offset 0), `y` is logical `int64`,
wire `int32 [8]` (32 bytes at offset 256). The file is 12 + header + padding up to 256, then 256 + 32 data bytes.

## Tests
`fixtures/encoding/` holds files written by the Python encoder, each with the expected decoded tensors as JSON.
Both decoders (Python and JS) must decode them exactly, and the Python encoder must re-encode them byte for byte.
Cases: a weight set; a batch with int64 labels; a bool tensor; a scalar; an int64 value out of range (must fail);
a corrupted file for each decoder check.

## Versioning
`version` changes whenever the layout or the dtype table changes. Adding `uint8` for MNIST is **version 1**
(it's already reserved). Version 2 adds wire dtype `float16` and `scale_exp`; sets without a float16 tensor stay
version 1.
