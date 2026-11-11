"""Tensor sets <-> bytes, per spec/encoding.md."""
import hashlib
import json
import struct
from collections.abc import Mapping

import numpy as np
import torch

MAGIC = b"WGTS"
VERSION = 1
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
_WIRE_SIZE = {"float32": 4, "int32": 4, "uint32": 4, "uint8": 1}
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


def _shuffle(raw: bytes) -> bytes:
    """4 byte planes: byte 0 of every value, then byte 1, 2, 3 (spec/encoding.md, "Byte shuffle")."""
    return np.frombuffer(raw, np.uint8).reshape(-1, 4).T.tobytes()


def _unshuffle(raw: bytes) -> bytes:
    return np.frombuffer(raw, np.uint8).reshape(4, -1).T.tobytes()


def encode_tensor_set(tensors: Mapping[str, torch.Tensor], shuffle: bool = False) -> bytes:
    """shuffle: store float32 tensors as byte planes (lossless; compresses better). Decoders undo it."""
    entries, blobs, offset = [], [], 0
    for name, t in tensors.items():
        logical, raw = _wire_bytes(name, t)
        entries.append({"dtype": logical, "name": name, "nbytes": len(raw), "offset": offset,
                        "shape": list(t.shape), "wire_dtype": DTYPES[logical][1]})
        if shuffle and logical == "float32":
            entries[-1]["shuffle"] = 4
            raw = _shuffle(raw)
        blobs.append((offset, raw))
        offset = _align(offset + len(raw))
    header = json.dumps({"tensors": entries}, sort_keys=True, separators=(",", ":")).encode()
    pre = _PREFIX.pack(MAGIC, VERSION, len(header)) + header
    data_start = _align(len(pre))
    data_len = blobs[-1][0] + len(blobs[-1][1]) if blobs else 0
    out = bytearray(data_start + data_len)
    out[:len(pre)] = pre
    for off, raw in blobs:
        out[data_start + off:data_start + off + len(raw)] = raw
    return bytes(out)


def decode_tensor_set(data: bytes) -> dict[str, torch.Tensor]:
    if len(data) < _PREFIX.size:
        raise EncodingError("file too short for the magic/version/header_len prefix")
    magic, version, hlen = _PREFIX.unpack_from(data, 0)
    if magic != MAGIC:
        raise EncodingError(f"bad magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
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
        if logical not in DTYPES or DTYPES[logical][1] != wire_name:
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
        if planes is not None and (planes != 4 or type(planes) is not int or wire_name != "float32"):
            raise EncodingError(f"tensor {name!r}: shuffle {planes!r} is not allowed (4, on float32 only)")
        raw = _unshuffle(data[start:start + nbytes]) if planes else data[start:start + nbytes]
        wire = torch.frombuffer(bytearray(raw), dtype=DTYPES[logical][2]) if nbytes else \
            torch.empty(0, dtype=DTYPES[logical][2])
        t = wire.reshape(shape)
        out[name] = t != 0 if logical == "bool" else t.to(DTYPES[logical][0])
    return out


def content_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
