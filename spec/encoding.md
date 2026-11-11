# Tensor encoding spec

**Status:** draft v0. **Implemented by:** host (Python: M2, M3, M7, M10, M11) and device (JS: M5, M8, M10).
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

Any other dtype (float16, float64, complex…) is an encoder error. Decoders restore the logical dtype, so M3 gets
`int64` back as `int64`.

## File layout
```
offset 0   magic        4 bytes   ASCII "WGTS"
offset 4   version      u32 LE    1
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

## Byte shuffle (lossless, optional per tensor)
Float weights barely compress as they are: the bytes of neighbouring values look unrelated. Grouping the bytes by
position makes the sign/exponent bytes of all values sit together, which a compressor can use (measured on nanoGPT
weights with zstd: 92.7% -> 85.8% of raw).

- A header entry may carry `"shuffle": 4`. It is allowed only on tensors whose wire dtype is `float32`. The
  tensor's `nbytes` bytes are then stored as 4 planes of `nbytes / 4` bytes each: plane k (k = 0..3) holds byte k of
  every value, in element order. So value i's little-endian bytes are `data[i]`, `data[n + i]`, `data[2n + i]`,
  `data[3n + i]` with n = the element count.
- Decoders undo it; the decoded tensor is bit-identical to the unshuffled one. Any other `shuffle` value, or
  `shuffle` on another wire dtype, is a decode error.
- The host shuffles the float tensors of the sets it serves (weights, probe batches, chunk parts). Devices upload
  unshuffled sets; the host decodes both.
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
(it's already reserved). float16 would be version 2.
