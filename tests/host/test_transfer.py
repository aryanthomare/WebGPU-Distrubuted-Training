import json
from pathlib import Path

import numpy as np
import pytest
import torch

from host.transfer import f16_bits, f16_values, representable, scale_exp, sim_change, start_weights
from scripts import make_f16_vectors

VECTORS = Path(__file__).resolve().parents[2] / "fixtures" / "transfer" / "f16_vectors.json"


def test_rounding_matches_numpy_float16_for_normal_values():
    x = np.random.default_rng(0).normal(0, 100, 100_000).astype(np.float32)
    assert np.array_equal(f16_bits(x), x.astype(np.float16).view(np.uint16))  # numpy rounds RNE too


@pytest.mark.parametrize("x, bits", [
    (1 + 2**-11, 0x3C00),             # tie, rounds to even (down)
    (1 + 3 * 2**-11, 0x3C02),         # tie, rounds to even (up)
    (2 - 2**-12, 0x4000),             # rounds up into the next power of two
    (65504.0, 0x7BFF), (2**-24, 0x0001), (2**-25, 0x0000), (1.5 * 2**-25, 0x0001),
    (-0.0, 0x8000), (-2**-24, 0x8001),
])
def test_rounding_edges(x, bits):
    assert f16_bits(np.array([x], np.float32))[0] == bits


@pytest.mark.parametrize("bad", [65520.0, float("inf"), float("nan")])
def test_unencodable_values_raise(bad):
    with pytest.raises(ValueError):
        f16_bits(np.array([bad], np.float32))


def test_scale_puts_the_largest_value_in_the_top_binade():
    for m in (1e-7, 3e-3, 0.5, 2**14, 2**15 - 1, 300.0):
        s = scale_exp(np.array([m, -m / 3], np.float32))
        assert 2**14 <= m * 2.0**s < 2**15
    assert scale_exp(np.zeros(4, np.float32)) == 0


def test_round_trip_is_close_and_scaled_back():
    x = np.random.default_rng(1).normal(0, 1e-4, 10_000).astype(np.float32)
    s = scale_exp(x)
    back = f16_values(f16_bits(x, s), s)
    assert np.all(np.abs(back - x) <= np.abs(x) * 2**-11 + 2.0 ** (-25 - s))  # half float16's subnormal step


def test_start_weights_and_sim_change():
    params = {"w": torch.tensor([0.1, -2.5, 1e-6])}
    start = start_weights(params)
    assert all(representable(t) for t in start.values())
    trained = {"w": start["w"] + torch.tensor([1e-3, -2e-3, 0.0])}
    change = sim_change(trained, start)
    assert torch.allclose(change["w"], trained["w"] - start["w"], rtol=2**-11, atol=0)
    with pytest.raises(ValueError, match="float16"):
        start_weights({"big": torch.tensor([7e4])})


# ---- beyond the brief's tests ----

def test_every_float16_bit_pattern_round_trips():
    bits = np.arange(0x10000, dtype=np.uint16)
    finite = bits[(bits & 0x7C00) != 0x7C00]
    values = f16_values(finite)
    assert np.array_equal(values, finite.view(np.float16).astype(np.float32))
    assert np.array_equal(f16_bits(values), finite)


def test_rounding_matches_numpy_on_random_bit_patterns_across_the_range():
    # exponents from far below float16's subnormals to just under its overflow, ties included via low-bit patterns
    rng = np.random.default_rng(3)
    u = rng.integers(0, 2**32, 400_000, dtype=np.uint64).astype(np.uint32)
    exp = rng.integers(0, 143, u.size).astype(np.uint32)  # biased exponent 0..142: |x| < 2^16
    x = ((u & np.uint32(0x807FFFFF)) | (exp << np.uint32(23))).view(np.float32)
    x = x[np.abs(x) < np.float32(65520)]
    assert np.array_equal(f16_bits(x), x.astype(np.float16).view(np.uint16))


def test_scaled_rounding_matches_numpy_on_exact_products():
    # multiplying by a power of two is exact in float32 (no overflow/underflow here), so numpy gives the same bits
    x = np.random.default_rng(2).normal(0, 1e-4, 50_000).astype(np.float32)
    for s in (0, 3, 17, 20):
        scaled = (x * np.float32(2.0**s)).astype(np.float32)
        assert np.array_equal(f16_bits(x, s), scaled.astype(np.float16).view(np.uint16))


def test_subnormal_float32_inputs_scale_into_range():
    x = np.array([2.0**-149, -3 * 2.0**-149, 2.0**-130], np.float32)
    s = scale_exp(x)
    assert s == 14 + 130
    back = f16_values(f16_bits(x, s), s)
    assert np.array_equal(back, x)


def test_non_finite_inputs_to_scale_exp_raise():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            scale_exp(np.array([1.0, bad], np.float32))


def test_f16_values_refuses_non_finite_bits():
    with pytest.raises(ValueError):
        f16_values(np.array([0x7C00], np.uint16))


def test_f16_values_refuses_a_result_beyond_float32():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="float32"):
            f16_values(np.array([0x7800], np.uint16), -113)  # 2^15 * 2^113 = 2^128
        with pytest.raises(ValueError, match="float32"):
            sim_change({"c": torch.tensor([3.4028235e38, 1.0])}, {"c": torch.zeros(2)})
    assert np.isfinite(f16_values(np.array([0x7BFF], np.uint16), -112)).all()  # 65504 * 2^112 < 2^128


def test_representable():
    assert representable(torch.tensor([0.0, -0.0, 1.5, 65504.0, 2.0**-24]))
    assert not representable(torch.tensor([0.1]))
    assert not representable(torch.tensor([float("inf")]))
    assert not representable(torch.tensor([float("nan")]))
    assert not representable(torch.tensor([65520.0]))
    assert not representable(torch.tensor([1.0], dtype=torch.float64))


def test_sim_change_matches_encoding_arithmetic_and_keeps_shape():
    start = start_weights({"w": torch.randn(3, 5)})
    trained = {"w": start["w"] + torch.randn(3, 5) * 1e-3, "z": torch.zeros(2)}
    out = sim_change(trained, {"w": start["w"], "z": torch.zeros(2)})
    assert out["w"].shape == (3, 5) and out["w"].dtype == torch.float32
    assert torch.equal(out["z"], torch.zeros(2))
    diff = (trained["w"] - start["w"]).numpy()
    s = scale_exp(diff)
    assert np.array_equal(out["w"].numpy(), f16_values(f16_bits(diff, s), s))


def test_sim_change_refuses_a_non_finite_change():
    with pytest.raises(ValueError):
        sim_change({"w": torch.tensor([float("nan")])}, {"w": torch.zeros(1)})


# ---- the committed vectors (spec/encoding.md, "Float16 test vectors") ----

def test_vector_fixture_is_current():
    assert VECTORS.read_text() == make_f16_vectors.render(make_f16_vectors.build())


def test_vectors_hold_the_spec_values():
    doc = json.loads(VECTORS.read_text())
    got = {(c["s"], x): b for c in doc["cases"] for x, b in zip(c["x"], c["bits"])}
    f = lambda v: int(np.array([v], np.float32).view(np.uint32)[0])  # noqa: E731
    assert got[(0, f(1 + 2**-11))] == 0x3C00 and got[(0, f(1 + 3 * 2**-11))] == 0x3C02
    assert got[(0, f(65504.0))] == 0x7BFF and got[(0, f(-0.0))] == 0x8000
    assert got[(0, f(2**-24))] == 1 and got[(0, f(-(2**-24)))] == 0x8001
    assert {c["s"] for c in doc["cases"]} >= {0, 20, -3}
    # hand-checked against the spec rule (max |x| * 2^s in [2^14, 2^15)): a scale_exp bug can't rewrite them
    assert [e["s"] for e in doc["scale"]] == [0, 0, 0, -1, 163, 38, -113]
    for c in doc["cases"]:
        x = np.array(c["x"], np.uint32).view(np.float32)
        assert list(f16_bits(x, c["s"])) == c["bits"]
    for e in doc["scale"]:
        assert scale_exp(np.array(e["x"], np.uint32).view(np.float32)) == e["s"]


def test_device_fixtures_are_current():
    """The files the device is tested against (sizes.json, sets.json and the tensor sets); the spiral sets come from
    an M3 run, so they are checked by decoding: start is float16, change is the float16 encoding of a float32 change."""
    d = VECTORS.parent
    assert (d / "sizes.json").read_text() == json.dumps(make_f16_vectors.build_sizes(), separators=(",", ":")) + "\n"
    sets = {n: (d / n).read_bytes() for n in ("change_small.wgts", "mixed.wgts", "mixed_plain.wgts", "spiral_start.wgts",
                                              "spiral_change.wgts")}
    built = make_f16_vectors.build_sets()
    for n in ("change_small.wgts", "mixed.wgts", "mixed_plain.wgts", "spiral_start.wgts"):
        assert sets[n] == built[n], n
    assert json.loads((d / "sets.json").read_text()) == {k: make_f16_vectors.describe(v) for k, v in sets.items()}
