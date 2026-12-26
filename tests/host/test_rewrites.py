"""host/exporter/rewrites.py: operations turned into supported ones at export, each against ordinary PyTorch."""
import json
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
                                      (lambda h, x: x.index_put((I,), h), "accumulate")])
def test_other_indexing_is_refused(fn, word):
    with pytest.raises(ExportError, match=word):
        step(fn)


def test_constants_become_const_inputs():
    c = torch.arange(16.0)
    res = export(Fn(lambda h, x: h[I] * c + x / c.exp()), lambda out, y: (out * y).sum(), X, TARGET)
    const = [i for i in res.ir["inputs"] if i["role"] == "const"]
    assert res.ir["version"] == 3 and [i["state_dict"] for i in const] == list(res.consts) == [f"const.{n}" for n in range(len(const))]
    assert sum(torch.equal(v, c) for v in res.consts.values()) == 1  # used twice, sent once


def test_other_norms_are_refused():
    with pytest.raises(ExportError, match="norm of order 1"):
        step(lambda h, x: h * torch.linalg.vector_norm(h, 1))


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


@pytest.mark.parametrize("name, make", list(_exports()), ids=[n for n, _ in _exports()])
def test_existing_graphs_unchanged(name, make):
    assert json.dumps(make().ir, indent=1, allow_nan=False) + "\n" == (IR / name / "graph.json").read_text(encoding="utf-8")


def test_evaluate_with_float_targets():
    model = nn.Linear(16, 16)
    m = evaluate(model, F.mse_loss, dict(model.named_parameters()), X, TARGET)
    assert m["accuracy"] == 0.0 and abs(m["loss"] - F.mse_loss(model(X), TARGET).item()) < 1e-6
