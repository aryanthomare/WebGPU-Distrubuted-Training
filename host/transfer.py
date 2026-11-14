"""Float16 transfers: exact float32 <-> float16 arithmetic and the per-tensor scale (spec/encoding.md).

The rounding is done with integer operations on the float32 bit patterns, never numpy's float16, so the WGSL kernel
that does the same with u32 arithmetic can be held to these exact bits (fixtures/transfer/f16_vectors.json).
"""
import numpy as np
import torch

F16_MAX = 65504.0
SCALE_EXP_LIMIT = 255  # |scale_exp| the decoder accepts; real scales lie in [-113, 163]


def _decompose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """float32 array -> (sign, M, E, K) as int32 with |x| = M * 2^E exactly, M < 2^24, and K = floor(log2 |x|) for
    x != 0 (anything for x == 0). Non-finite values raise."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.int32)
    exp = (u >> 23) & 0xFF
    if np.any(exp == 0xFF):
        raise ValueError("cannot encode NaN or infinity as float16")
    frac = u & 0x7FFFFF
    normal = exp != 0
    m = np.where(normal, frac | 0x800000, frac)
    e = np.where(normal, exp, 1) - 150  # float32 subnormals share exponent field 1's scale
    k = exp - 127  # a normal M has 24 bits
    sub = np.flatnonzero(~normal & (frac != 0))
    if sub.size:  # a subnormal's M is shorter: its bit length (exact through float64)
        k[sub] = np.frexp(m[sub].astype(np.float64))[1].astype(np.int32) - 1 + e[sub]
    return (u >> 31) & 1, m, e, k


def f16_bits(x: np.ndarray, s: int = 0) -> np.ndarray:
    """Round-to-nearest-even of x * 2^s as float16 bits (uint16), same shape as x.

    Subnormal results are kept. NaN, infinity and results beyond 65,504 (rounding included) raise ValueError.
    All in int32: M < 2^24, a right shift past 25 bits leaves nothing either way, and a left shift (an exact value)
    gives fewer than 2^11 units of float16's spacing.
    """
    x = np.asarray(x, dtype=np.float32)
    sign, m, e, k = _decompose(x.reshape(-1))
    e += s
    k += s                                                       # floor(log2 |x * 2^s|) for m > 0
    q = np.maximum(k - 10, -24)                                  # exponent of float16's spacing at this magnitude
    shift = q - e                                                # m * 2^-shift is the value in units of that spacing
    right = np.clip(shift, 0, 25)
    kept = m >> right
    rem = m - (kept << right)
    half = np.where(right > 0, np.int32(1) << np.maximum(right - 1, 0), 0)
    up = (right > 0) & ((rem > half) | ((rem == half) & ((kept & 1) == 1)))
    r = np.where(shift > 0, kept + up, m << np.clip(-shift, 0, 24))
    bits = np.where(m == 0, 0, ((q + 24) << 10) + r)  # a carry out of the mantissa bumps the exponent by itself
    if np.any(bits > 0x7BFF):
        raise ValueError(f"value above float16's maximum {F16_MAX:g} after scaling by 2^{s}")
    return (bits | (sign << 15)).astype(np.uint16).reshape(x.shape)


def _f16_table() -> np.ndarray:
    """Every float16 bit pattern's value as float64 (exact); NaN for the infinity and NaN patterns."""
    b = np.arange(1 << 16, dtype=np.int64)
    exp, frac = (b >> 10) & 31, b & 1023
    mag = np.ldexp(np.where(exp > 0, frac | 1024, frac).astype(np.float64), np.maximum(exp, 1) - 25)
    value = np.where(b >> 15 == 1, -mag, mag)
    value[exp == 31] = np.nan
    return value


_F16_64 = _f16_table()
_F16_32 = _F16_64.astype(np.float32)  # exact: every finite float16 value is a float32 value


def f16_values(bits: np.ndarray, s: int = 0) -> np.ndarray:
    """float16 bits -> float32 of value * 2^-s (float16 -> float64 is exact; the final rounding only matters below
    float32's normal range). Infinity and NaN patterns, and a result beyond float32's range, raise ValueError."""
    b = np.asarray(bits, dtype=np.uint16)
    if np.any((b & 0x7C00) == 0x7C00):
        raise ValueError("float16 infinity or NaN")
    if s == 0:
        return _F16_32[b]
    with np.errstate(over="ignore"):
        out = np.ldexp(_F16_64[b], -s).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"float16 value * 2^{-s} is beyond float32's range")
    return out


def scale_exp(x: np.ndarray) -> int:
    """The integer s with max |x| * 2^s in [2^14, 2^15); 0 for an all-zero (or empty) tensor."""
    x = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("cannot scale a tensor with NaN or infinity")
    top = float(np.max(np.abs(x))) if x.size else 0.0
    if top == 0.0:
        return 0
    return 15 - int(np.frexp(top)[1])  # top = f * 2^ex with f in [0.5, 1)


def representable(t: torch.Tensor) -> bool:
    """True when t is float32 and every value is finite and exactly a float16 value."""
    if t.dtype != torch.float32:
        return False
    x = t.detach().cpu().contiguous().numpy()
    if not np.all(np.isfinite(x)) or (x.size and np.max(np.abs(x)) > F16_MAX):
        return False
    return bool(np.array_equal(f16_values(f16_bits(x)).view(np.uint32), x.view(np.uint32)))


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


def start_weights(params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Each tensor rounded through float16 (what a device downloads and trains from), as float32."""
    out = {}
    for name, t in params.items():
        try:
            out[name] = torch.from_numpy(f16_values(f16_bits(_to_numpy(t))))
        except ValueError as e:
            raise ValueError(f"weight {name!r} cannot be sent as float16 (|w| > {F16_MAX:g} or not finite): {e}") \
                from None
    return out


def sim_change(trained: dict[str, torch.Tensor], start: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """trained - start per tensor, put through its scale and float16 and back: what the host gets from a device."""
    out = {}
    for name, t in trained.items():
        diff = _to_numpy(t - start[name])
        s = scale_exp(diff)
        out[name] = torch.from_numpy(f16_values(f16_bits(diff, s), s))
    return out
