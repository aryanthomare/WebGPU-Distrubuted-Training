import json
import struct

import pytest
import torch

from host.encoding import EncodingError, content_id, decode_tensor_set, encode_tensor_set


def probe():
    return {"x": torch.arange(16, dtype=torch.float32).reshape(8, 2), "y": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])}


def test_probe_layout():
    data = encode_tensor_set(probe())
    assert data[:4] == b"WGTS"
    assert struct.unpack_from("<I", data, 4)[0] == 1
    hlen = struct.unpack_from("<I", data, 8)[0]
    header = json.loads(data[12:12 + hlen])
    assert header == {"tensors": [
        {"dtype": "float32", "name": "x", "nbytes": 64, "offset": 0, "shape": [8, 2], "wire_dtype": "float32"},
        {"dtype": "int64", "name": "y", "nbytes": 32, "offset": 256, "shape": [8], "wire_dtype": "int32"}]}
    assert data[12:12 + hlen] == json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    assert len(data) == 256 + 256 + 32
    assert data[12 + hlen:256] == bytes(256 - 12 - hlen)


def test_round_trip_all_dtypes():
    ts = {"f": torch.randn(3, 4), "i32": torch.tensor([1, -2], dtype=torch.int32), "i64": torch.tensor([5, -7]),
          "b": torch.tensor([True, False, True]), "u8": torch.tensor([0, 255], dtype=torch.uint8),
          "scalar": torch.tensor(0.1), "empty": torch.zeros(0, 2)}
    out = decode_tensor_set(encode_tensor_set(ts))
    assert list(out) == list(ts)
    for k in ts:
        assert out[k].dtype == ts[k].dtype and out[k].shape == ts[k].shape and torch.equal(out[k], ts[k])


def test_bool_wire_is_uint32():
    data = encode_tensor_set({"b": torch.tensor([True, False])})
    assert data[256:264] == struct.pack("<II", 1, 0)


def test_deterministic_and_content_id():
    a, b = encode_tensor_set(probe()), encode_tensor_set(probe())
    assert a == b and content_id(a) == content_id(b) and len(content_id(a)) == 64


def test_non_contiguous_is_row_major():
    w = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    assert encode_tensor_set({"w": w}) == encode_tensor_set({"w": w.contiguous()})


@pytest.mark.parametrize("t", [torch.tensor([2**31]), torch.tensor([-2**31 - 1]), torch.zeros(2, dtype=torch.float64)])
def test_encoder_rejects(t):
    with pytest.raises(EncodingError):
        encode_tensor_set({"t": t})


def _rebuild(data: bytes, edit_header=None, *, magic=b"WGTS", version=1, hlen=None, trunc=0) -> bytes:
    """Re-assemble a tensor set file from a good one, optionally corrupting parts of it."""
    old_hlen = struct.unpack_from("<I", data, 8)[0]
    header = json.loads(data[12:12 + old_hlen])
    body = data[256:]  # data region of the probe file starts at 256
    if edit_header:
        edit_header(header)
    hb = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    pre = magic + struct.pack("<II", version, len(hb) if hlen is None else hlen) + hb
    out = pre + bytes(256 - len(pre)) + body
    return out[:len(out) - trunc] if trunc else out


def _dup(h):
    h["tensors"][1]["name"] = "x"


def _bad_pair(h):
    h["tensors"][1]["wire_dtype"] = "float32"


def _bad_nbytes(h):
    h["tensors"][0]["nbytes"] = 60


def _bad_offset(h):
    h["tensors"][1]["offset"] = 100


@pytest.mark.parametrize("corrupt, message", [
    (lambda d: _rebuild(d, magic=b"XXXX"), "magic"),
    (lambda d: _rebuild(d, version=2), "version"),
    (lambda d: _rebuild(d, hlen=10**6), "header"),
    (lambda d: d[:12] + b"{not json" + d[21:], "header"),
    (lambda d: _rebuild(d, _dup), "duplicate"),
    (lambda d: _rebuild(d, _bad_pair), "dtype"),
    (lambda d: _rebuild(d, _bad_nbytes), "nbytes"),
    (lambda d: _rebuild(d, _bad_offset), "offset"),
    (lambda d: _rebuild(d, trunc=8), "past the end"),
    # review fixes: malformed entries must raise EncodingError, never a raw TypeError/RuntimeError or garbage
    (lambda d: _rebuild(d, lambda h: h["tensors"][1].update(offset=-256)), "offset"),
    (lambda d: _rebuild(d, lambda h: h["tensors"][0].update(shape=None)), "shape"),
    (lambda d: _rebuild(d, lambda h: h["tensors"][0].update(shape=[-2, -2])), "shape"),
    (lambda d: _rebuild(d, lambda h: h["tensors"][0].update(shape=[2.0, 2])), "shape"),
    (lambda d: _rebuild(d, lambda h: h["tensors"].__setitem__(0, "x")), "entry"),
    (lambda d: _rebuild(d, lambda h: h["tensors"][0].update(name=5)), "name"),
])
def test_decoder_rejects(corrupt, message):
    with pytest.raises(EncodingError, match=message):
        decode_tensor_set(corrupt(encode_tensor_set(probe())))
