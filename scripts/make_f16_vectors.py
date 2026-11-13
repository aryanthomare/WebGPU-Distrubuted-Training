"""Write fixtures/transfer/f16_vectors.json: float32 -> float16 rounding and scale vectors (spec/encoding.md).

The bits come from host.transfer.f16_bits; tests/host/test_transfer.py checks the values that matter against the spec.
The WGSL kernel is held to the same file. Run from the repo root: python -m scripts.make_f16_vectors
"""
import json
from pathlib import Path

import numpy as np

from host.transfer import f16_bits, scale_exp

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "transfer" / "f16_vectors.json"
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


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(build()))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
