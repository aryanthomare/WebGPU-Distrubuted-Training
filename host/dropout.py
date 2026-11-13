"""Dropout masks, the same bits in M3 and on every device (spec/ir.md, op `wgdt.dropout_mask.default`).

Threefry2x32-20 (Salmon et al., Random123), counter-based: element e's mask depends only on (seed, stream, step, e),
so no random state is carried. One call gives 8 masks, one byte each. Importing this module registers the op
`torch.ops.wgdt.dropout_mask`, which the exporter traces and M3 runs."""
import struct

import torch

M32 = 0xFFFFFFFF
ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)


def threefry2x32(k0: int, k1: int, c0: torch.Tensor, c1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Threefry2x32 with 20 rounds on key (k0, k1) and counters (c0, c1): uint32 values held in int64 tensors."""
    k0, k1 = k0 & M32, k1 & M32
    ks = (k0, k1, k0 ^ k1 ^ 0x1BD11BDA)
    x0 = (c0.to(torch.int64) + ks[0]) & M32
    x1 = (c1.to(torch.int64) + ks[1]) & M32
    for i in range(20):
        x0 = (x0 + x1) & M32
        r = ROTATIONS[i % 8]
        x1 = (((x1 << r) | (x1 >> (32 - r))) & M32) ^ x0
        if i % 4 == 3:
            j = (i + 1) // 4
            x0 = (x0 + ks[j % 3]) & M32
            x1 = (x1 + ks[(j + 1) % 3] + j) & M32
    return x0, x1


def threshold(p: float) -> int:
    """The byte threshold t = round(p * 256) for drop rate p: the rate that runs is t / 256."""
    t = round(p * 256)
    if not 0 < t < 256:
        raise ValueError(f"dropout {p} rounds to {t}/256: it must be between 1/512 and 1 - 1/512")
    return t


def scale_of(t: int) -> float:
    """1 / (1 - t / 256) rounded to float32, so the mask keeps the expected value exactly. Plain Python: the exporter
    calls it while tracing, where a torch.tensor would become a graph constant."""
    return struct.unpack("<f", struct.pack("<f", 1 / (1 - t / 256)))[0]


def _mask(seed: int, step: int, shape: list[int], stream: int, t: int, scale: float) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    calls = -(-n // 8)
    w0, w1 = threefry2x32(seed, stream, torch.full((calls,), step & M32, dtype=torch.int64),
                          torch.arange(calls, dtype=torch.int64))
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int64)
    keep = torch.cat([(w0[:, None] >> shifts) & 0xFF, (w1[:, None] >> shifts) & 0xFF], dim=1).flatten()[:n] >= t
    return torch.where(keep, torch.tensor(scale, dtype=torch.float32), torch.tensor(0.0)).reshape(shape)


def mask(seed: int, step: int, shape: list[int], p: float, stream: int) -> torch.Tensor:
    """The float32 dropout mask of `shape` for drop rate p: `scale` where kept, 0 where dropped."""
    t = threshold(p)
    return _mask(seed, step, shape, stream, t, scale_of(t))


@torch.library.custom_op("wgdt::dropout_mask", mutates_args=())
def dropout_mask(seed: torch.Tensor, step: torch.Tensor, shape: list[int], p: float, stream: int, threshold: int,
                 scale: float) -> torch.Tensor:
    """The graph op: `threshold` and `scale` are the node's own, so M3 runs exactly what the device runs."""
    return _mask(int(seed), int(step), shape, stream, threshold, scale)


@dropout_mask.register_fake
def _(seed, step, shape, p, stream, threshold, scale):
    return torch.empty(shape, dtype=torch.float32)
