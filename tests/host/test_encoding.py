import json
import struct

import pytest
import torch

import numpy as np

from host.encoding import (EncodingError, all_float16, content_id, decode_tensor_set, encode_change,
                           encode_tensor_set)
from host.transfer import f16_values, start_weights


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
    (lambda d: _rebuild(d, version=3), "version"),  # 1 and 2 are known (float16 is version 2)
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


# ---- byte shuffle (spec/encoding.md) ----
from pathlib import Path  # noqa: E402

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"


def _header(data):
    hlen = struct.unpack_from("<I", data, 8)[0]
    return json.loads(data[12:12 + hlen]), hlen


def _patch_header(data, change):
    header, hlen = _header(data)
    change(header["tensors"])
    new = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    assert (12 + len(new) + 255) // 256 == (12 + hlen + 255) // 256, "the patched header must keep the data offset"
    start = (12 + hlen + 255) // 256 * 256
    return data[:8] + struct.pack("<I", len(new)) + new + bytes(start - 12 - len(new)) + data[start:]


def test_shuffle_round_trip_is_bit_identical():
    odd = torch.tensor([float("nan"), -0.0, 0.0, float("inf"), 1e-45, -3.5], dtype=torch.float32)
    odd.view(torch.int32)[0] = 0x7FC12345  # a NaN with a payload
    tensors = {"w": torch.randn(7, 5), "odd": odd, "empty": torch.zeros(0, 3), "scalar": torch.tensor(2.5),
               "ids": torch.arange(10), "mask": torch.tensor([True, False, True])}
    data = encode_tensor_set(tensors, shuffle=True)
    entries, _ = _header(data)
    assert {e["name"]: e.get("shuffle") for e in entries["tensors"]} == {
        "w": 4, "odd": 4, "empty": 4, "scalar": 4, "ids": None, "mask": None}
    got = decode_tensor_set(data)
    assert list(got) == list(tensors)
    for k, t in tensors.items():
        assert got[k].dtype == t.dtype and got[k].shape == t.shape
        same = torch.equal(got[k].view(torch.int32), t.view(torch.int32)) if t.dtype == torch.float32 else \
            torch.equal(got[k], t)
        assert same, k
    assert len(data) == len(encode_tensor_set(tensors))
    assert data != encode_tensor_set(tensors) and encode_tensor_set(tensors, shuffle=True) == data


def test_shuffle_default_is_unchanged():
    data = (FIX / "weights.wgts").read_bytes()
    assert encode_tensor_set(decode_tensor_set(data)) == data


def test_shuffled_fixture_is_current():
    weights = decode_tensor_set((FIX / "weights.wgts").read_bytes())
    assert (FIX / "weights.shuffled.wgts").read_bytes() == encode_tensor_set(weights, shuffle=True)


def test_bad_shuffle_is_refused():
    data = encode_tensor_set({"w": torch.randn(4), "ids": torch.arange(4, dtype=torch.int32)}, shuffle=True)
    with pytest.raises(EncodingError, match="shuffle"):
        decode_tensor_set(_patch_header(data, lambda ts: ts[0].update(shuffle=2)))
    with pytest.raises(EncodingError, match="shuffle"):
        decode_tensor_set(_patch_header(data, lambda ts: ts[1].update(shuffle=4)))


# ---- float16 wire dtype, version 2 (spec/encoding.md) ----

def test_half_sends_representable_floats_as_float16_and_keeps_others():  # Review Focus 1
    mask = torch.tensor([0.0, float("-inf")])
    w = start_weights({"w": torch.randn(5)})["w"]
    data = encode_tensor_set({"w": w, "mask": mask, "i": torch.tensor([3])}, half=True)
    header = json.loads(data[12:12 + struct.unpack_from("<I", data, 8)[0]])
    wire = {e["name"]: e["wire_dtype"] for e in header["tensors"]}
    assert wire == {"w": "float16", "mask": "float32", "i": "int32"}
    out = decode_tensor_set(data)
    assert torch.equal(out["w"], w) and torch.equal(out["mask"], mask)


def test_half_rounds_each_float32_tensor_once(monkeypatch):  # final review, Important 1 (b)
    import host.encoding
    import host.transfer
    w = start_weights({"w": torch.randn(5)})["w"]
    calls, real = [], host.transfer.f16_bits

    def counting(x, s=0):
        calls.append(s)
        return real(x, s)

    monkeypatch.setattr(host.transfer, "f16_bits", counting)
    monkeypatch.setattr(host.encoding, "f16_bits", counting)
    t = {"w": w, "odd": torch.tensor([0.1, 0.2]), "i": torch.tensor([3])}
    data = encode_tensor_set(t, shuffle=True, half=True)
    assert len(calls) == 2  # w and odd: rounded once each, no second pass for w's bytes
    out = decode_tensor_set(data)
    assert all(torch.equal(out[k], t[k]) for k in t)


def test_float32_sets_keep_version_1_and_their_bytes():
    t = {"w": torch.randn(7)}
    assert encode_tensor_set(t, half=False) == encode_tensor_set(t)
    assert struct.unpack_from("<I", encode_tensor_set(t), 4)[0] == 1
    # half=True with nothing representable is still a version 1 file with the same bytes
    assert encode_tensor_set(t, half=True) == encode_tensor_set(t)
    assert encode_tensor_set(t, shuffle=True, half=True) == encode_tensor_set(t, shuffle=True)


def test_half_shuffles_the_float32_tensors_it_keeps():
    w = start_weights({"w": torch.randn(5)})["w"]
    odd = torch.tensor([0.1, 0.2, 0.3])
    data = encode_tensor_set({"w": w, "odd": odd}, shuffle=True, half=True)
    header, _ = _header(data)
    assert {e["name"]: (e["wire_dtype"], e.get("shuffle")) for e in header["tensors"]} == {
        "w": ("float16", 2), "odd": ("float32", 4)}
    assert struct.unpack_from("<I", data, 4)[0] == 2
    out = decode_tensor_set(data)
    assert torch.equal(out["w"], w) and torch.equal(out["odd"], odd)


def test_float16_layout():
    w = torch.tensor([1.0, -2.0, 0.5])  # odd count: 6 bytes
    data = encode_tensor_set({"w": w, "v": torch.tensor([4.0])}, half=True)
    header, hlen = _header(data)
    assert header["tensors"][0] == {"dtype": "float32", "name": "w", "nbytes": 6, "offset": 0, "shape": [3],
                                    "wire_dtype": "float16"}
    assert header["tensors"][1]["offset"] == 256 and "scale_exp" not in header["tensors"][0]
    start = (12 + hlen + 255) // 256 * 256
    assert data[start:start + 6] == struct.pack("<3H", 0x3C00, 0xC000, 0x3800)


def test_change_sets_round_trip_with_their_scale():
    c = {"a": torch.randn(3) * 1e-5, "zero": torch.zeros(4), "odd": torch.randn(1)}
    out = decode_tensor_set(encode_change(c))
    for k in c:
        assert torch.allclose(out[k], c[k], rtol=2**-11, atol=0)


def test_change_header_carries_scale_exp_always():
    data = encode_change({"a": torch.tensor([1.0, -3.0]), "zero": torch.zeros(2), "e": torch.zeros(0, 3)})
    header, _ = _header(data)
    assert struct.unpack_from("<I", data, 4)[0] == 2
    by = {e["name"]: e for e in header["tensors"]}
    assert all(e["wire_dtype"] == "float16" and e["dtype"] == "float32" for e in by.values())
    assert by["a"]["scale_exp"] == 13 and by["zero"]["scale_exp"] == 0 and by["e"]["scale_exp"] == 0
    assert by["e"]["nbytes"] == 0 and list(by["e"]["shape"]) == [0, 3]


def test_change_matches_sim_change_exactly():
    from host.transfer import sim_change
    start = start_weights({"w": torch.randn(4, 3), "b": torch.randn(3)})
    trained = {k: v + torch.randn(v.shape) * 1e-3 for k, v in start.items()}
    got = decode_tensor_set(encode_change({k: trained[k] - start[k] for k in start}))
    want = sim_change(trained, start)
    assert all(torch.equal(got[k], want[k]) for k in start)


def test_change_refuses_what_it_cannot_encode():
    with pytest.raises(EncodingError, match="nan"):
        encode_change({"nan": torch.tensor([float("nan")])})
    with pytest.raises(EncodingError, match="ids"):
        encode_change({"ids": torch.tensor([1])})


def _rewrite(data, fn):
    """A copy of `data` with `fn` applied to the header entries (the edit must keep the data offset)."""
    return _patch_header(data, fn)


@pytest.mark.parametrize("edit", ["scale_on_float32", "shuffle_on_float16", "scale_not_int", "scale_bool",
                                  "scale_too_big", "float16_in_version_1", "float16_for_int"])
def test_bad_float16_headers_are_refused(edit):
    f32 = encode_tensor_set({"w": torch.randn(4)})
    f16 = encode_change({"w": torch.randn(4)})
    cases = {
        "scale_on_float32": (f32, lambda ts: ts[0].update(scale_exp=0), "scale_exp"),
        "shuffle_on_float16": (f16, lambda ts: ts[0].update(shuffle=4), "shuffle"),
        "scale_not_int": (f16, lambda ts: ts[0].update(scale_exp=1.5), "scale_exp"),
        "scale_bool": (f16, lambda ts: ts[0].update(scale_exp=True), "scale_exp"),
        "scale_too_big": (f16, lambda ts: ts[0].update(scale_exp=10**6), "scale_exp"),
        "float16_for_int": (encode_tensor_set({"i": torch.tensor([1])}), lambda ts: ts[0].update(wire_dtype="float16"),
                            "dtype"),
    }
    if edit == "float16_in_version_1":
        data = bytearray(f16)
        struct.pack_into("<I", data, 4, 1)
        with pytest.raises(EncodingError, match="version"):
            decode_tensor_set(bytes(data))
        return
    data, fn, message = cases[edit]
    with pytest.raises(EncodingError, match=message):
        decode_tensor_set(_rewrite(data, fn))


def test_truncated_float16_data_is_refused():
    data = encode_change({"w": torch.randn(9)})
    with pytest.raises(EncodingError, match="past the end"):
        decode_tensor_set(data[:-20])


def test_non_finite_float16_bits_are_refused():
    data = bytearray(encode_change({"w": torch.ones(2)}))
    _, hlen = _header(bytes(data))
    start = (12 + hlen + 255) // 256 * 256
    struct.pack_into("<H", data, start, 0x7C00)
    with pytest.raises(EncodingError, match="float16"):
        decode_tensor_set(bytes(data))


def test_float16_decode_never_yields_infinity():  # fix round 1, finding 1
    import warnings
    data = encode_change({"w": torch.tensor([1.0, -2.0])})
    bad = _patch_header(data, lambda ts: ts[0].update(scale_exp=-200))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no numpy cast RuntimeWarning either
        with pytest.raises(EncodingError, match="float32"):
            decode_tensor_set(bad)


def test_change_that_cannot_round_trip_is_refused():  # fix round 1, finding 2
    with pytest.raises(EncodingError, match="float32"):
        encode_change({"c": torch.tensor([3.4028235e38, 1.0])})
    big = torch.tensor([3.0e38, -1.0])  # largest scale that still round-trips
    assert torch.isfinite(decode_tensor_set(encode_change({"c": big}))["c"]).all()


# ---- two-plane shuffle of float16 tensors (spec/encoding.md, "Byte shuffle"; lossless float16 plan, Task 1) ----

def _data(data, n_bytes):
    _, hlen = _header(data)
    start = (12 + hlen + 255) // 256 * 256
    return data[start:start + n_bytes]


@pytest.mark.parametrize("n", [0, 1, 2, 3, 1025])
def test_f16_shuffle_round_trip(n):
    bits = (np.arange(n, dtype=np.uint32) * 7919 % 0x7BFF).astype(np.uint16)
    w = {"w": torch.from_numpy(f16_values(bits)), "i": torch.arange(3)}
    plain, shuffled = encode_tensor_set(w, half=True), encode_tensor_set(w, shuffle=True, half=True)
    entry = _header(shuffled)[0]["tensors"][0]
    assert (entry["shuffle"], entry["wire_dtype"], entry["nbytes"]) == (2, "float16", 2 * n)
    raw = np.frombuffer(_data(plain, 2 * n), np.uint8)
    assert _data(shuffled, 2 * n) == raw.reshape(-1, 2).T.tobytes()  # plane 0: low bytes, plane 1: high bytes
    for k in w:
        assert torch.equal(decode_tensor_set(shuffled)[k], decode_tensor_set(plain)[k])
    assert shuffled == encode_tensor_set(w, shuffle=True, half=True) and shuffled != plain


def test_change_shuffle_round_trip():
    torch.manual_seed(1)
    change = {"a": torch.randn(5, 3) * 1e-3, "b": torch.zeros(4), "c": torch.randn(1) * 5}
    plain, shuffled = encode_change(change), encode_change(change, shuffle=True)
    assert all(e["shuffle"] == 2 and "scale_exp" in e for e in _header(shuffled)[0]["tensors"])
    assert all(torch.equal(decode_tensor_set(shuffled)[k], decode_tensor_set(plain)[k]) for k in change)
    assert all_float16(shuffled) and content_id(shuffled) != content_id(plain)


@pytest.mark.parametrize("which,planes", [(0, 2), (1, 4), (1, 3), (1, True)])
def test_shuffle_on_wrong_wire_dtype_is_refused(which, planes):
    data = encode_tensor_set({"f32": torch.tensor([0.1, 0.2]), "f16": torch.tensor([1.0, 2.0])}, half=True)
    assert [e["wire_dtype"] for e in _header(data)[0]["tensors"]] == ["float32", "float16"]
    with pytest.raises(EncodingError, match="shuffle"):
        decode_tensor_set(_patch_header(data, lambda ts: ts[which].update(shuffle=planes)))


def test_float32_sets_unchanged():
    torch.manual_seed(0)
    w = {"w": torch.randn(4, 3), "i": torch.arange(3)}
    assert encode_tensor_set(w, shuffle=True) == encode_tensor_set(w, shuffle=True, half=False)
    # pinned on the base commit (c7b8c96), before float16 planes existed
    assert content_id(encode_tensor_set(w, shuffle=True)) == \
        "d38b5b2518ff0b913a58f27f5c862505eb73fa8069a9e75b2a57e71a312f7ca0"
