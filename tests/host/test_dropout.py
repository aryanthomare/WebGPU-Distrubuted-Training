"""Dropout masks (host/dropout.py; spec/ir.md, op wgdt.dropout_mask.default): Threefry2x32-20, 8 masks per call."""
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from host.dropout import mask, scale_of, threefry2x32, threshold
from host.exporter import export
from host.interp import run_step, validate_ir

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


# ---- dropout anywhere in a model: the seed is an input when the traced model asks for a mask ----
X, Y = torch.randn(6, 16, generator=torch.Generator().manual_seed(0)), torch.arange(6) % 4


class Drops(nn.Module):
    """Linear, `fn(module, h)`, Linear."""

    def __init__(self, fn, **modules):
        super().__init__()
        self.fn, self.a, self.b = fn, nn.Linear(16, 16), nn.Linear(16, 4)
        for name, m in modules.items():
            setattr(self, name, m)

    def forward(self, x):
        return self.b(self.fn(self, self.a(x)))


def masks(model):
    """(the graph, its mask nodes, one M3 step's loss with seed 5)."""
    res = export(model, F.cross_entropy, X, Y)
    validate_ir(res.ir)
    state = {}
    _, loss = run_step(res.ir, {**res.weights, **res.consts}, {"x": X, "y": Y}, {"lr": 0.1, "seed": 5}, state=state)
    return res, [n for n in res.ir["nodes"] if n["op"] == "wgdt.dropout_mask.default"], loss.item()


def eager(model, fn):
    with torch.no_grad():
        return F.cross_entropy(model.b(fn(model.a(X))), Y).item()


def test_functional_dropout_without_a_dropout_module():  # Review Focus 4
    model = Drops(lambda s, h: F.dropout(h, 0.3, s.training)).train()
    res, nodes, loss = masks(model)
    assert res.ir["version"] == 4 and len(nodes) == 1
    assert loss == pytest.approx(eager(model, lambda h: h * mask(5, 0, [6, 16], 0.3, 0)), rel=1e-5)
    for quiet in (model.eval(), Drops(lambda s, h: h, d=nn.Dropout(0.3)).train(), Drops(lambda s, h: s.d(h), d=nn.Dropout(0.3).eval())):
        ir = export(quiet, F.cross_entropy, X, Y).ir
        assert ir["version"] == 2 and not [i for i in ir["inputs"] if i["role"] in ("hyper", "state") and i["dtype"] == "int32"]


def test_attention_dropout_drops_attention_weights():
    def attend(s, h, weights_mask=None):
        q = h.view(6, 1, 2, 8)
        if weights_mask is None:
            return F.scaled_dot_product_attention(q, q, q, dropout_p=0.25).reshape(6, 16)
        w = torch.softmax(q @ q.transpose(-2, -1) / 8 ** 0.5, -1) * weights_mask
        return (w @ q).reshape(6, 16)
    model = Drops(attend).train()
    _, nodes, loss = masks(model)
    assert [n["out"]["shape"] for n in nodes] == [[6, 1, 2, 2]]
    assert loss == pytest.approx(eager(model, lambda h: attend(None, h, mask(5, 0, [6, 1, 2, 2], 0.25, 0))), rel=1e-5)


def test_stochastic_depth_drops_whole_rows():
    from torchvision.ops import StochasticDepth
    model = Drops(lambda s, h: h + s.sd(h.view(6, 1, 4, 4)).view(6, 16), sd=StochasticDepth(0.4, "row")).train()
    _, nodes, loss = masks(model)
    assert [n["out"]["shape"] for n in nodes] == [[6, 1, 1, 1]]
    kept = (mask(5, 0, [6, 1], 0.4, 0) > 0).float()
    assert 0 < kept.sum() < 6 and loss == pytest.approx(eager(model, lambda h: h + h * kept / 0.6), rel=1e-5)


@pytest.mark.parametrize("p, kept", [(1 / 600, 1.0), (1.0, 0.0)])
def test_a_rate_that_rounds_to_all_or_nothing(p, kept):
    model = Drops(lambda s, h: h * torch.empty(6, 1).bernoulli_(1 - p)).train()
    res, nodes, loss = masks(model)
    assert not nodes and loss == pytest.approx(eager(model, lambda h: h * kept), rel=1e-5)


def test_dropout_between_lstm_layers_and_mixed_streams():
    model = Drops(lambda s, h: s.d(s.r(s.d(h).view(6, 2, 8))[0].reshape(6, 16)), d=nn.Dropout(0.1),
                  r=nn.LSTM(8, 8, num_layers=2, dropout=0.5, batch_first=True)).train()
    _, nodes, _ = masks(model)
    assert [n["args"][4] for n in nodes] == [0, 1, 2] and [n["args"][5] for n in nodes] == [26, 128, 26]
    assert scale_of(128) == 2.0
