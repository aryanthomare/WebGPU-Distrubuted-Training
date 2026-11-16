"""Tensor sets <-> bytes, per spec/encoding.md."""
import hashlib
import json
import struct
from collections.abc import Mapping

import numpy as np
import torch

from host.transfer import SCALE_EXP_LIMIT, f16_bits, f16_values, scale_exp

MAGIC = b"WGTS"
VERSION = 1          # float32/int/bool/uint8 sets
VERSION_F16 = 2      # sets with at least one float16 tensor; decoders accept both
ALIGN = 256
_PREFIX = struct.Struct("<4sII")  # magic, version, header_len

# logical dtype name -> (logical torch dtype, wire dtype name, wire torch dtype)
DTYPES = {
    "float32": (torch.float32, "float32", torch.float32),
    "int32": (torch.int32, "int32", torch.int32),
    "int64": (torch.int64, "int32", torch.int32),
    "bool": (torch.bool, "uint32", torch.uint32),
    "uint8": (torch.uint8, "uint8", torch.uint8),
}
_BY_TORCH = {v[0]: k for k, v in DTYPES.items()}
_WIRE_SIZE = {"float32": 4, "float16": 2, "int32": 4, "uint32": 4, "uint8": 1}
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1


class EncodingError(ValueError):
    pass


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _wire_bytes(name: str, t: torch.Tensor) -> tuple[str, bytes]:
    logical = _BY_TORCH.get(t.dtype)
    if logical is None:
        raise EncodingError(f"tensor {name!r}: dtype {t.dtype} is not supported")
    t = t.detach().contiguous().cpu()
    if logical == "int64" and t.numel() and (t.min() < _INT32_MIN or t.max() > _INT32_MAX):
        raise EncodingError(f"tensor {name!r}: int64 value outside the int32 range")
    wire = t.to(DTYPES[logical][2])
    # torch has no uint32 -> numpy for every build; go through int64 for bool
    arr = wire.to(torch.int64).numpy().astype("<u4") if logical == "bool" else wire.numpy()
    return logical, arr.astype(arr.dtype.newbyteorder("<")).tobytes()


def _shuffle(raw: bytes, planes: int) -> bytes:
    """Byte planes: byte 0 of every value, then byte 1, ... (spec/encoding.md, "Byte shuffle"); 4 for float32 values,
    2 for float16 ones."""
    return np.frombuffer(raw, np.uint8).reshape(-1, planes).T.tobytes()


def _unshuffle(raw: bytes, planes: int) -> bytes:
    return np.frombuffer(raw, np.uint8).reshape(planes, -1).T.tobytes()


_PLANES = {"float32": 4, "float16": 2}  # the shuffle each wire dtype may carry


def _entry(name, logical, wire, nbytes, offset, t) -> dict:
    return {"dtype": logical, "name": name, "nbytes": nbytes, "offset": offset, "shape": list(t.shape),
            "wire_dtype": wire}


def _f16_wire(name: str, t: torch.Tensor, s: int | None) -> tuple[int, bytes]:
    """float32 tensor -> (scale, little-endian float16 bytes); s=None picks the tensor's own scale."""
    x = t.detach().cpu().contiguous().numpy()
    try:
        s = scale_exp(x) if s is None else s
        bits = f16_bits(x, s)
        f16_values(bits, s)  # refuse a tensor whose scaled value would decode beyond float32 (max|x| near 3.4e38)
        return s, bits.astype("<u2").tobytes()
    except ValueError as e:
        raise EncodingError(f"tensor {name!r}: {e}") from None


def _exact_f16(t: torch.Tensor) -> bytes | None:
    """The float16 bytes of a float32 tensor whose values are all exactly float16 values (`representable`), else
    None. One rounding pass: the bits are kept only if they decode to the input's float32 bits."""
    x = t.detach().cpu().contiguous().numpy()
    try:
        bits = f16_bits(x)
    except ValueError:  # NaN, infinity or beyond 65,504: not a float16 value
        return None
    if not np.array_equal(f16_values(bits).view(np.uint32), x.view(np.uint32)):
        return None
    return bits.astype("<u2").tobytes()


def _pack(entries: list[dict], blobs: list[tuple[int, bytes]], version: int) -> bytes:
    header = json.dumps({"tensors": entries}, sort_keys=True, separators=(",", ":")).encode()
    pre = _PREFIX.pack(MAGIC, version, len(header)) + header
    data_start = _align(len(pre))
    data_len = blobs[-1][0] + len(blobs[-1][1]) if blobs else 0
    out = bytearray(data_start + data_len)
    out[:len(pre)] = pre
    for off, raw in blobs:
        out[data_start + off:data_start + off + len(raw)] = raw
    return bytes(out)


def encode_tensor_set(tensors: Mapping[str, torch.Tensor], shuffle: bool = False, half: bool = False) -> bytes:
    """shuffle: store float tensors as byte planes (lossless; compresses better): 4 for wire float32, 2 for wire
    float16. Decoders undo it.

    half: float32 tensors whose values are all exactly float16 values go as wire float16 (lossless, scale 0); the rest
    stay float32. The file is version 2 if any tensor is float16, else version 1 (the same bytes
    as without `half`)."""
    entries, blobs, offset, any_f16 = [], [], 0, False
    for name, t in tensors.items():
        raw = _exact_f16(t) if half and t.dtype == torch.float32 else None
        if raw is not None:
            entries.append(_entry(name, "float32", "float16", len(raw), offset, t))
            any_f16 = True
            if shuffle:
                entries[-1]["shuffle"] = 2
                raw = _shuffle(raw, 2)
        else:
            logical, raw = _wire_bytes(name, t)
            entries.append(_entry(name, logical, DTYPES[logical][1], len(raw), offset, t))
            if shuffle and logical == "float32":
                entries[-1]["shuffle"] = 4
                raw = _shuffle(raw, 4)
        blobs.append((offset, raw))
        offset = _align(offset + len(raw))
    return _pack(entries, blobs, VERSION_F16 if any_f16 else VERSION)


def encode_change(change: Mapping[str, torch.Tensor], shuffle: bool = False) -> bytes:
    """A round's change: every tensor as wire float16, scaled by its own power of two (`scale_exp`, always written).
    shuffle: as 2 byte planes (`"shuffle": 2`), as devices upload them."""
    entries, blobs, offset = [], [], 0
    for name, t in change.items():
        if t.dtype != torch.float32:
            raise EncodingError(f"tensor {name!r}: a change must be float32, not {t.dtype}")
        s, raw = _f16_wire(name, t, None)
        entries.append(_entry(name, "float32", "float16", len(raw), offset, t) | {"scale_exp": s})
        if shuffle:
            entries[-1]["shuffle"] = 2
            raw = _shuffle(raw, 2)
        blobs.append((offset, raw))
        offset = _align(offset + len(raw))
    return _pack(entries, blobs, VERSION_F16)


def decode_tensor_set(data: bytes) -> dict[str, torch.Tensor]:
    if len(data) < _PREFIX.size:
        raise EncodingError("file too short for the magic/version/header_len prefix")
    magic, version, hlen = _PREFIX.unpack_from(data, 0)
    if magic != MAGIC:
        raise EncodingError(f"bad magic {magic!r}, expected {MAGIC!r}")
    if version not in (VERSION, VERSION_F16):
        raise EncodingError(f"unknown version {version}")
    if _PREFIX.size + hlen > len(data):
        raise EncodingError("header_len runs past the end of the file")
    try:
        header = json.loads(data[_PREFIX.size:_PREFIX.size + hlen].decode("utf-8"))
        entries = header["tensors"]
        assert isinstance(entries, list)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AssertionError) as e:
        raise EncodingError(f"header is not valid tensor-set JSON: {e}") from None
    data_start = _align(_PREFIX.size + hlen)
    out: dict[str, torch.Tensor] = {}
    for e in entries:
        if not isinstance(e, dict):
            raise EncodingError(f"header entry {e!r} is not an object")
        name = e.get("name")
        if not isinstance(name, str):
            raise EncodingError(f"tensor name {name!r} is not a string")
        shape = e.get("shape")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise EncodingError(f"tensor {name!r}: shape {shape!r} must be a list of non-negative integers")
        if name in out:
            raise EncodingError(f"duplicate tensor name {name!r}")
        logical, wire_name = e.get("dtype"), e.get("wire_dtype")
        f16 = logical == "float32" and wire_name == "float16"
        if logical not in DTYPES or (DTYPES[logical][1] != wire_name and not f16):
            raise EncodingError(f"tensor {name!r}: dtype/wire_dtype pair {logical}/{wire_name} is not allowed")
        nbytes, off = e.get("nbytes"), e.get("offset")
        if type(nbytes) is not int or nbytes != _numel(shape) * _WIRE_SIZE[wire_name]:
            raise EncodingError(f"tensor {name!r}: nbytes {nbytes} does not match shape {shape}")
        if type(off) is not int or off < 0 or off % ALIGN:
            raise EncodingError(f"tensor {name!r}: offset {off} is not a multiple of {ALIGN}")
        start = data_start + off
        if start + nbytes > len(data):
            raise EncodingError(f"tensor {name!r}: data runs past the end of the file")
        planes = e.get("shuffle")
        if planes is not None and (type(planes) is not int or _PLANES.get(wire_name) != planes):
            raise EncodingError(f"tensor {name!r}: shuffle {planes!r} is not allowed (4 on float32, 2 on float16)")
        scale = e.get("scale_exp")
        if f16 and version == VERSION:
            raise EncodingError(f"tensor {name!r}: float16 needs version {VERSION_F16}, the file says version {version}")
        if scale is not None and not f16:
            raise EncodingError(f"tensor {name!r}: scale_exp is allowed on float16 tensors only")
        if f16:
            if scale is not None and (type(scale) is not int or abs(scale) > SCALE_EXP_LIMIT):
                raise EncodingError(f"tensor {name!r}: scale_exp {scale!r} must be an integer in "
                                    f"[-{SCALE_EXP_LIMIT}, {SCALE_EXP_LIMIT}]")
            try:
                raw = data[start:start + nbytes]
                bits = np.frombuffer(_unshuffle(raw, 2) if planes else raw, "<u2")
                out[name] = torch.from_numpy(f16_values(bits, scale or 0).reshape(shape))
            except ValueError as err:
                raise EncodingError(f"tensor {name!r}: bad float16 data: {err}") from None
            continue
        raw = _unshuffle(data[start:start + nbytes], 4) if planes else data[start:start + nbytes]
        wire = torch.frombuffer(bytearray(raw), dtype=DTYPES[logical][2]) if nbytes else \
            torch.empty(0, dtype=DTYPES[logical][2])
        t = wire.reshape(shape)
        out[name] = t != 0 if logical == "bool" else t.to(DTYPES[logical][0])
    return out


def all_float16(data: bytes) -> bool:
    """True when every tensor of a set that `decode_tensor_set` accepted travels as wire float16 (a change set)."""
    hlen = _PREFIX.unpack_from(data, 0)[2]
    entries = json.loads(data[_PREFIX.size:_PREFIX.size + hlen].decode("utf-8"))["tensors"]
    return all(e["wire_dtype"] == "float16" for e in entries)


def content_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
