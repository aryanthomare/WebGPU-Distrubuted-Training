"""host/exporter/rewrites.py: operations turned into supported ones at export, each against ordinary PyTorch."""
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from eager import assert_step_matches

from host.coordinator.evaluate import evaluate
from host.exporter import ExportError, export
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp
from scripts import make_fixtures as fixtures

G = torch.Generator().manual_seed(0)
X, TARGET = torch.randn(4, 16, generator=G), torch.randn(4, 16, generator=G)
IR = Path(__file__).resolve().parents[2] / "fixtures" / "ir"


class Fn(nn.Module):
    """Linear(16, 16) and then a function, so gradients flow back through the function."""

    def __init__(self, fn):
        super().__init__()
        self.a, self.fn = nn.Linear(16, 16), fn

    def forward(self, x):
        return self.fn(self.a(x), x)


def step(fn, tol=1e-5):
    return assert_step_matches(lambda: Fn(fn), X, TARGET, lambda out, y: (out * y).sum(), tol)


def _filled(h, x):  # an in-place slice assignment
    y = torch.zeros_like(h)
    y[:, 2:10] = h[:, :8]
    return y


BASIC = {
    "mean": lambda h, x: h * h.mean(),
    "std": lambda h, x: h / h.std(-1, keepdim=True),
    "var of everything, biased": lambda h, x: h * h.var(correction=0),
    "vector norm": lambda h, x: F.normalize(h, dim=-1),
    "norm of everything": lambda h, x: h * torch.linalg.vector_norm(h),
    "clamp by tensors": lambda h, x: torch.clamp(h, min=x - 0.5, max=x + 0.5),
    "rsqrt": lambda h, x: h * torch.rsqrt(h * h + 1),
    "isnan": lambda h, x: torch.where(h.isnan(), x, h),
    "repeat": lambda h, x: h.repeat(1, 2)[:, 8:24],
    "repeat a new dim": lambda h, x: h.repeat(3, 1, 1).sum(0),
    "pad": lambda h, x: F.pad(h, (2, 1), value=0.5)[:, :16],
    "negative pad": lambda h, x: F.pad(h, (-2, 2)),
    "in-place slice assignment": _filled,
    "in-place write next to the input": lambda h, x: _filled(h, x) + x.masked_fill(x > 0, 0.0) + h.clone().clamp_(-1, 1),
}


@pytest.mark.parametrize("name", BASIC)
def test_basic_maths_matches_pytorch(name):
    step(BASIC[name])


I, J = torch.tensor([3, -1, 0, 3]), torch.tensor([[0, 5], [-2, 5]])  # negative and repeated


def _added(h, x):
    return torch.zeros_like(h).index_add(0, torch.tensor([1, 1, 3, 0]), h)


INDEXING = {
    "rows and a constant": lambda h, x: h[I] * torch.arange(16.0) + x * torch.tensor([[2.0], [1.0], [0.5], [3.0]]),
    "columns": lambda h, x: h[:, J].flatten(1) @ torch.ones(4, 16),
    "pairs": lambda h, x: h[I[:, None], J.view(1, 4)] @ torch.ones(4, 16),
    "split pairs": lambda h, x: h.view(4, 2, 8)[I, :, -I.abs() - 1].repeat(1, 8),
    "a later dim": lambda h, x: h.view(4, 4, 4)[:, I].flatten(1),
    "one row": lambda h, x: h[torch.tensor(-1)] + x,
    "index_select": lambda h, x: h.index_select(1, torch.arange(15, -1, -1)),
    "index_add": _added,
    "index_put, adding": lambda h, x: torch.zeros(4, 16).index_put((torch.tensor([-1, 0, -1, 2]),), h, accumulate=True),
    "index_put, broadcast": lambda h, x: x.index_put((I[:, None], J.view(1, 4)), h[:, :1], accumulate=True) * h,
}


@pytest.mark.parametrize("name", INDEXING)
def test_indexing_matches_pytorch(name):
    step(INDEXING[name])


def test_an_open_ended_slice_beside_in_place_writes():
    ir = step(lambda h, x: _filled(h, x)[:, 4:].repeat(1, 2)[:, 8:])
    assert max(v for n in ir["nodes"] if "slice" in n["op"] for v in n["args"] if isinstance(v, int)) <= 24


@pytest.mark.parametrize("fn, word", [(lambda h, x: h * h[x > 0].sum(), "boolean mask"),
                                      (lambda h, x, n=int((X > 0).sum()): x.index_put((x > 0,), h.reshape(-1)[:n]), "per element of the mask")])
def test_other_indexing_is_refused(fn, word):
    with pytest.raises(ExportError, match=word):
        step(fn)


def test_constants_become_const_inputs():
    c = torch.arange(16.0)
    res = export(Fn(lambda h, x: h[I] * c + x / c.exp()), lambda out, y: (out * y).sum(), X, TARGET)
    const = [i for i in res.ir["inputs"] if i["role"] == "const"]
    assert res.ir["version"] == 3 and [i["state_dict"] for i in const] == list(res.consts) == [f"const.{n}" for n in range(len(const))]
    assert sum(torch.equal(v, c) for v in res.consts.values()) == 1  # used twice, sent once


IMAGES, CLASSES = torch.randn(3, 4, 7, 7, generator=G), torch.tensor([1, 0, 3])


class Between(nn.Module):
    """A 1x1 convolution, the layer, and a sum per channel with fixed random weights: gradients flow through the layer."""

    def __init__(self, layer, size=None):
        super().__init__()
        self.first, self.layer, self.size = nn.Conv2d(4, 4, 1), layer, size

    def forward(self, x):
        x = self.first(x)
        y = self.layer(x if self.size is None else x[:, :, :self.size, :self.size])
        weights = torch.tensor([math.cos(k) for k in range(y[0].numel())]).view(y[0].shape)
        return (y * weights).flatten(2).sum(2)[:, :4]


def flat(layer):  # a 1D layer on (N, 4, 49)
    return nn.Sequential(nn.Flatten(2), layer)


up = lambda **kw: lambda: nn.Upsample(**kw)  # noqa: E731
LAYERS = {
    "adaptive pool 7 to 3": (lambda: nn.AdaptiveAvgPool2d(3), None),
    "adaptive pool 6 to 2": (lambda: nn.AdaptiveAvgPool2d((2, 4)), 6),
    "adaptive pool 2 to 7": (lambda: nn.AdaptiveAvgPool2d(7), 2),
    "adaptive pool to the same size": (lambda: nn.AdaptiveAvgPool2d(7), None),
    "nearest x2": (up(scale_factor=2), None),
    "nearest x1.7": (up(scale_factor=1.7), None),
    "nearest to 5": (up(size=(5, 9)), None),
    "nearest-exact": (up(size=(5, 9), mode="nearest-exact"), None),
    "bilinear x2": (up(scale_factor=2, mode="bilinear"), None),
    "bilinear x1.3": (up(scale_factor=1.3, mode="bilinear"), None),
    "bilinear, corners aligned": (up(size=(4, 12), mode="bilinear", align_corners=True), None),
    "bicubic": (up(scale_factor=2, mode="bicubic"), None),
    "transposed convolution": (lambda: nn.ConvTranspose2d(4, 6, 2, 2), None),
    "transposed, every option": (lambda: nn.ConvTranspose2d(4, 6, 3, (2, 3), (1, 2), (1, 0), groups=2, dilation=(1, 2)), None),
    "transposed, no bias": (lambda: nn.ConvTranspose2d(4, 4, 3, bias=False), None),
    "Conv1d": (lambda: flat(nn.Conv1d(4, 6, 5, stride=3, padding=2, dilation=2, groups=2)), None),
    "ConvTranspose1d": (lambda: flat(nn.ConvTranspose1d(4, 6, 4, stride=2, padding=1, output_padding=1)), None),
    "1D pooling": (lambda: flat(nn.Sequential(nn.MaxPool1d(3, 2), nn.AvgPool1d(3, 2, 1))), None),
    "GroupNorm": (lambda: nn.GroupNorm(2, 4), None),
    "GroupNorm, not affine": (lambda: nn.GroupNorm(4, 4, affine=False), None),
    "InstanceNorm": (lambda: nn.InstanceNorm2d(4), None),
    "max pool, ceil": (lambda: nn.MaxPool2d(3, 2, ceil_mode=True), 6),
    "average pool, ceil": (lambda: nn.AvgPool2d(3, 2, 1, ceil_mode=True), 6),
}


@pytest.mark.parametrize("name", LAYERS)
def test_image_layer_matches_pytorch(name):
    make, size = LAYERS[name]
    assert_step_matches(lambda: Between(make(), size), IMAGES, CLASSES, F.cross_entropy, 2e-5)


TOKENS = torch.randint(0, 20, (3, 6), generator=G)


class Tokens(nn.Module):
    def __init__(self, middle, **embedding):
        super().__init__()
        self.e, self.middle, self.head = nn.Embedding(20, 8, **embedding), middle, nn.Linear(12 if middle else 8, 5)

    def forward(self, x):
        x = self.e(x)
        return self.head((self.middle(x)[0] if self.middle else x).mean(1))


@pytest.mark.parametrize("name, make", {
    "RNN": lambda: Tokens(nn.RNN(8, 12, nonlinearity="relu")), "LSTM": lambda: Tokens(nn.LSTM(8, 12, num_layers=2, batch_first=True)),
    "LSTM both ways": lambda: Tokens(nn.LSTM(8, 6, bidirectional=True, batch_first=True)), "GRU": lambda: Tokens(nn.GRU(8, 12, batch_first=True)),
    "padded embedding": lambda: Tokens(None, padding_idx=3)}.items(), ids=lambda v: v if isinstance(v, str) else "")
def test_sequence_model_matches_pytorch(name, make):
    model = make()
    before = model(TOKENS)
    assert (TOKENS == 3).any()
    assert_step_matches(make, TOKENS, torch.tensor([0, 4, 2]), F.cross_entropy)
    export(model, F.cross_entropy, TOKENS, torch.tensor([0, 4, 2]))
    assert torch.equal(model(TOKENS), before)  # tracing leaves the model's own weights in place


@pytest.mark.parametrize("n, cats", [(7, 1), (8, 3), (50, 10)])  # a kernel reads at most 7 tensors
def test_cat_of_many(n, cats):
    ir = step(lambda h, x: torch.cat([h[:, k % 16:k % 16 + 1] * (k + 1) for k in range(n)], 1)[:, -7:].repeat(1, 3)[:, :16])
    sizes = [len(node["args"][0]) for node in ir["nodes"] if node["op"] == "aten.cat.default"]
    assert len([s for s in sizes if s > 1]) <= cats and max(sizes) <= 7


def _exports():
    """Every committed fixture graph with the export that wrote it."""
    x, y = make_spiral()
    yield "spiral_mlp", lambda x=x, y=y: export(spiral_mlp(seed=0), spiral_loss, x[:8], y[:8])

    def rows(model, features=784, classes=10, b=8):
        g = torch.Generator().manual_seed(0)
        x, y = torch.rand(6 * b, features, generator=g), torch.randint(0, classes, (6 * b,), generator=g)
        return export(model(seed=0), spiral_loss, x[:b], y[:b])
    yield "mnist_mlp", lambda: rows(fixtures.mnist_mlp)
    yield "mnist_cnn", lambda: rows(fixtures.mnist_cnn)
    yield "cnn_zoo", lambda: rows(fixtures.cnn_zoo)
    yield "bench_mlp", lambda: rows(lambda seed: fixtures.bench_mlp(seed, width=24, hidden=96), 24, 65, 64)
    for name, (model, optimizer, _) in fixtures.TOKEN_FIXTURES.items():
        x, y = torch.randint(0, 65, (4, 16)), torch.randint(0, 65, (4, 16))  # two tensors: the tracer tells inputs apart by identity
        yield name, lambda m=model, o=optimizer, x=x, y=y: export(m(), fixtures.lm_loss, x, y, optimizer=o)
    for name, (model, optimizer, _, data) in fixtures.LAYER_FIXTURES.items():
        x, y = data(torch.Generator().manual_seed(0), 4)
        loss = fixtures.lm_loss if data is fixtures._tokens else spiral_loss
        yield name, lambda m=model, o=optimizer, x=x, y=y, loss=loss: export(m(), loss, x, y, optimizer=o)


@pytest.mark.parametrize("name, make", list(_exports()), ids=[n for n, _ in _exports()])
def test_existing_graphs_unchanged(name, make):
    assert json.dumps(make().ir, indent=1, allow_nan=False) + "\n" == (IR / name / "graph.json").read_text(encoding="utf-8")


def test_evaluate_with_float_targets():
    model = nn.Linear(16, 16)
    m = evaluate(model, F.mse_loss, dict(model.named_parameters()), X, TARGET)
    assert m["accuracy"] == 0.0 and abs(m["loss"] - F.mse_loss(model(X), TARGET).item()) < 1e-6
