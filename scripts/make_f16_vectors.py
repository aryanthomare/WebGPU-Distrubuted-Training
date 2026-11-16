"""Write fixtures/transfer/: float32 -> float16 rounding and scale vectors (spec/encoding.md), and the files the device
is tested against.

- f16_vectors.json: the bits come from host.transfer.f16_bits; tests/host/test_transfer.py checks the values that
  matter against the spec. The WGSL kernel is held to the same file.
- sizes.json: odd and even tensor sizes for the GPU kernels (two float16 values per 32-bit word): decode vectors of
  1, 2, 3 and 1,025 values, and changes (trained, start) of 1, 3 and 1,025 values plus an unchanged tensor.
- sets.json with change_small.wgts, mixed.wgts, spiral_start.wgts, spiral_change.wgts: tensor sets written by
  host/encoding.py (a change set with odd sizes, a version 2 set mixing float16 with float32 and int64, the spiral
  MLP's float16 weights as a float16 run sends them, and M3's change for its probe + chunk from those weights), with
  the expected bits and scales of every float16 tensor.

Run from the repo root: python -m scripts.make_f16_vectors
"""
import json
from pathlib import Path

import numpy as np
import torch

from host.encoding import decode_tensor_set, encode_change, encode_tensor_set
from host.transfer import f16_bits, f16_values, scale_exp, start_weights

DIR = Path(__file__).resolve().parents[1] / "fixtures" / "transfer"
OUT = DIR / "f16_vectors.json"
SPIRAL = DIR.parent / "ir" / "spiral_mlp"
SUB = 2.0**-24       # float16's smallest subnormal
TOP = np.float32(2.0**15)

# (x values, s). Every value also appears negated.
CASES = [
    # ties to even, both directions; just over / under a tie; rounding up into the next power of two
    ([1 + 2**-11, 1 + 3 * 2**-11, 1 + 2**-11 + 2**-23, 1 + 2**-11 - 2**-24, 2 - 2**-12, 2 - 2**-12 - 2**-23,
      1024 + 0.5, 1025 + 0.5], 0),
    # largest finite, the biggest float32 that still rounds to it, smallest normal, largest subnormal
    ([65504.0, np.nextafter(np.float32(65520.0), np.float32(0)), 65488.0, 2.0**-14, 1023 * SUB], 0),
    # subnormals: smallest, just below it (to 0.5 ulp -> 0 and just over -> 2^-24), ties, rounding up into normal
    ([SUB, np.nextafter(np.float32(SUB), np.float32(0)), 2**-25, np.nextafter(np.float32(2**-25), np.float32(0)),
      np.nextafter(np.float32(2**-25), np.float32(1)), 1.5 * SUB, 2.5 * SUB, 1023.5 * SUB, 1022.5 * SUB,
      2.0**-149, 2.0**-126], 0),
    ([0.0], 0),     # and -0 below
    # scaled: a value needing s = 20, ties and an overflow-adjacent value at s = 20, and s = -3
    ([1.2345e-5, 7.5e-6, 2.0**-20 * (1 + 2**-11), 2.0**-20 * (1 + 3 * 2**-11), 2.0**-6 * (2 - 2**-12)], 20),
    ([65568.0, 400000.0, 2.0**18, 2.0**16 * (1 + 2**-11), 123456.0], -3),
    # a float32 subnormal scaled into float16's range
    ([2.0**-149, 3 * 2.0**-149, 2.0**-148], 163),
]
# max |x| of each tensor; the expected scale is computed (tests pin the ones that matter)
SCALES = [
    [0.0, 0.0, -0.0, 0.0],
    [2.0**14, -1.0, 0.25],                    # max exactly 2^14 -> s = 0
    [np.nextafter(np.float32(2**15), np.float32(0)), 3.0],  # max just below 2^15 -> s = 0
    [2.0**15, 1.0],                           # max exactly 2^15 -> s = -1
    [2.0**-149, -2.0**-149],                  # a subnormal max -> s = 163
    [1e-7, -3e-8, 5e-8],
    [3.0e38, -1.0],
]


def _bits32(values) -> list[int]:
    return [int(v) for v in np.array(values, np.float32).view(np.uint32)]


def build() -> dict:
    cases = []
    for values, s in CASES:
        x = np.array(values, np.float32)
        x = np.concatenate([x, -x]) if values != [0.0] else np.array([0.0, -0.0], np.float32)
        cases.append({"x": _bits32(x), "s": s, "bits": [int(b) for b in f16_bits(x, s)]})
    scale = [{"x": _bits32(v), "s": scale_exp(np.array(v, np.float32))} for v in SCALES]
    return {"cases": cases, "scale": scale}


def render(doc: dict) -> str:
    """One case per line, so the file diffs readably."""
    def rows(items):
        return ",\n".join("  " + json.dumps(c, separators=(",", ":")) for c in items)
    return '{"cases":[\n' + rows(doc["cases"]) + '\n],\n"scale":[\n' + rows(doc["scale"]) + "\n]}\n"


def _random_f16(rng, n: int) -> np.ndarray:
    """n finite float16 bit patterns: random ones, with 0, -0, subnormals and the largest value mixed in."""
    bits = rng.integers(0, 0x10000, n).astype(np.uint16)
    bits[(bits & 0x7C00) == 0x7C00] &= 0xBFFF  # no infinity or NaN: drop the exponent's top bit
    special = np.array([0, 0x8000, 1, 0x83FF, 0x0400, 0x7BFF, 0xFBFF, 0x3C00], np.uint16)
    bits[:min(n, len(special))] = special[:n]
    return bits


def _change(rng, n: int, noise: float) -> dict:
    start = f16_values(_random_f16(rng, n) & 0xBFFF)  # weights of moderate size (exponent field < 16)
    trained = (start + rng.standard_normal(n).astype(np.float32) * np.float32(noise)).astype(np.float32)
    diff = trained - start
    s = scale_exp(diff)
    return {"trained": _bits32(trained), "start": _bits32(start), "s": s, "bits": [int(b) for b in f16_bits(diff, s)]}


def build_sizes() -> dict:
    rng = np.random.default_rng(16)
    decode = []
    for n in (0, 1, 2, 3, 1025):
        bits = _random_f16(rng, n)
        decode.append({"bits": [int(b) for b in bits], "values": _bits32(f16_values(bits))})
    encode = [_change(rng, n, noise) for n, noise in ((0, 1e-3), (1, 1e-3), (3, 0.5), (1025, 1e-4))]
    zero = f16_values(_random_f16(rng, 2))
    encode.append({"trained": _bits32(zero), "start": _bits32(zero), "s": 0, "bits": [0, 0]})  # unchanged: s = 0
    return {"decode": decode, "encode": encode}


def _spiral_round() -> tuple[dict, dict]:
    """The spiral MLP's float16 start weights, and M3's change after its probe + chunk from them."""
    from host.interp import run_chunk
    torch.set_num_threads(1)
    ir = json.loads((SPIRAL / "graph.json").read_text())
    lr = json.loads((SPIRAL / "expected.json").read_text())["lr"]
    start = start_weights(decode_tensor_set((SPIRAL / "weights.wgts").read_bytes()))
    after_probe, _ = run_chunk(ir, start, decode_tensor_set((SPIRAL / "probe.wgts").read_bytes()), {"lr": lr})
    trained, _ = run_chunk(ir, after_probe, decode_tensor_set((SPIRAL / "chunk.wgts").read_bytes()), {"lr": lr})
    return start, {k: trained[k] - start[k] for k in start}


def build_sets() -> dict[str, bytes]:
    g = torch.Generator().manual_seed(16)
    small = {"a": torch.randn(3, generator=g) * 1e-3, "b": torch.tensor([-2.5e-6]), "c": torch.randn(2, 5, generator=g),
             "d": torch.tensor(7.0), "z": torch.zeros(4)}
    mixed = {"half": torch.tensor([1.0, -0.5, 2.0**-24]), "full": torch.tensor([0.1, 3.0]),
             "y": torch.tensor([3, -1], dtype=torch.int64)}
    start, change = _spiral_round()
    # mixed, spiral_start and spiral_change are the wire forms (float16 as 2 byte planes); change_small and
    # mixed_plain keep float16 in element order, which decoders still accept
    return {"change_small.wgts": encode_change(small), "mixed.wgts": encode_tensor_set(mixed, shuffle=True, half=True),
            "mixed_plain.wgts": encode_tensor_set(mixed, half=True),
            "spiral_start.wgts": encode_tensor_set(start, shuffle=True, half=True),
            "spiral_change.wgts": encode_change(change, shuffle=True)}


def describe(data: bytes) -> dict:
    """Every float16 tensor of a set: shape, scale_exp (null when absent), shuffle (null when absent) and bits in
    element order, read from the header and data."""
    hlen = int.from_bytes(data[8:12], "little")
    start = -(-(12 + hlen) // 256) * 256
    out = {}
    for e in json.loads(data[12:12 + hlen])["tensors"]:
        if e["wire_dtype"] == "float16":
            raw = np.frombuffer(data, np.uint8, count=e["nbytes"], offset=start + e["offset"])
            if e.get("shuffle") == 2:
                raw = raw.reshape(2, -1).T
            bits = np.ascontiguousarray(raw).view("<u2").ravel()
            out[e["name"]] = {"shape": e["shape"], "scale_exp": e.get("scale_exp"), "shuffle": e.get("shuffle"),
                              "bits": [int(b) for b in bits]}
    return out


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(build()))
    (DIR / "sizes.json").write_text(json.dumps(build_sizes(), separators=(",", ":")) + "\n")
    sets = build_sets()
    for name, data in sets.items():
        (DIR / name).write_bytes(data)
    (DIR / "sets.json").write_text(json.dumps({k: describe(v) for k, v in sets.items()}, separators=(",", ":")) + "\n")
    print(f"wrote {DIR}")


if __name__ == "__main__":
    main()
