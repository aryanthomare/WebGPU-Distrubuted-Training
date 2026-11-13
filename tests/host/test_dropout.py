"""Dropout masks (host/dropout.py; spec/ir.md, op wgdt.dropout_mask.default): Threefry2x32-20, 8 masks per call."""
import time

import pytest
import torch

from host.dropout import mask, threefry2x32, threshold

M = 0xFFFFFFFF


def test_threefry_known_answers():  # Random123 kat_vectors
    for key, ctr, want in [((0, 0), (0, 0), (0x6B200159, 0x99BA4EFE)),
                           ((M, M), (M, M), (0x1CB996FC, 0xBB002BE7)),
                           ((0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), (0xC4923A9C, 0x483DF7A0))]:
        w0, w1 = threefry2x32(*key, torch.tensor([ctr[0]]), torch.tensor([ctr[1]]))
        assert (int(w0), int(w1)) == want


def test_byte_order():
    m = mask(7, 3, [64], 0.5, 1)  # t = 128, scale 2
    w0, w1 = threefry2x32(7, 1, torch.full((8,), 3), torch.arange(8))
    for e in range(64):
        word = (w0 if e % 8 < 4 else w1)[e // 8].item()
        byte = (word >> (8 * (e % 4))) & 0xFF
        assert m[e].item() == (2.0 if byte >= 128 else 0.0), e


def test_rate_and_scale():
    m = mask(11, 0, [1 << 20], 0.1, 0)  # t = 26
    scale = torch.tensor(256 / 230, dtype=torch.float32).item()
    assert abs((m == 0).float().mean().item() - 26 / 256) < 0.002
    assert abs(m.mean().item() - 1) < 0.003
    assert set(m.unique().tolist()) == {0.0, scale} and m.dtype == torch.float32


def _corr(a, b):
    return torch.corrcoef(torch.stack([a, b]))[0, 1].abs().item()


def test_independence():
    a = mask(5, 0, [1 << 18], 0.5, 0)
    assert _corr(a[:-1], a[1:]) < 0.01
    assert _corr(a, mask(5, 1, [1 << 18], 0.5, 0)) < 0.01
    assert _corr(a, mask(5, 0, [1 << 18], 0.5, 1)) < 0.01


def test_unsigned_bits():
    assert torch.equal(mask(-1, 0, [256], 0.3, 2), mask(0xFFFFFFFF, 0, [256], 0.3, 2))
    assert torch.equal(mask(9, 2**31 + 5, [256], 0.3, 2), mask(9, -2147483643, [256], 0.3, 2))


def test_threshold_refuses():
    assert threshold(0.1) == 26
    for p in (0.001, 0.999):
        with pytest.raises(ValueError):
            threshold(p)


def test_custom_op_matches_mask():
    op = torch.ops.wgdt.dropout_mask.default
    got = op(torch.tensor(-3, dtype=torch.int32), torch.tensor(4, dtype=torch.int32), [3, 5], 0.2, 1, 51, 256 / 205)
    assert torch.equal(got, mask(-3, 4, [3, 5], 0.2, 1))


def test_cost():  # one Baby GPT b12 step: embeddings, 4 attention-weight masks, 8 block-output masks
    sizes = [98_304] + [196_608] * 4 + [98_304] * 8
    assert sum(sizes) == 1_671_168
    runs = []
    for _ in range(3):  # best of 3: the tests run in parallel, so one run can be slowed by its neighbours
        t = time.perf_counter()
        for stream, n in enumerate(sizes):
            mask(123, 7, [n], 0.1, stream)
        runs.append((time.perf_counter() - t) * 1000)
    ms = min(runs)
    print(f"Baby GPT b12 step masks: {ms:.1f} ms")
    assert ms < 60  # ~11-24 ms alone; a slow mask (a Python loop per element) would take seconds
