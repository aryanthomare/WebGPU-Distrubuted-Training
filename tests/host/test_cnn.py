"""CNNs: graph version 2 (multi-output nodes) through the exporter, validator and M3, and the CNN models."""
import copy

import pytest
import torch
from torch import nn

from host.exporter import ExportError, export, trace_step
from host.interp import IRError, run_chunk, run_step, validate_ir
from host.models import MODELS
from host.models.cnn import cnn_zoo, mnist_cnn
from host.models.mnist import mnist_mlp
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

NEW_CNN_OPS = {f"aten.{o}" for o in [
    "convolution.default", "convolution_backward.default", "max_pool2d_with_indices.default",
    "max_pool2d_with_indices_backward.default", "avg_pool2d.default", "avg_pool2d_backward.default", "cat.default",
    "slice.Tensor", "expand.default", "mean.dim", "add.Tensor", "div.Scalar", "clamp.default",
    "gt.Scalar", "ge.Scalar", "lt.Scalar", "bitwise_or.Tensor", "erf.default", "log1p.default", "sigmoid.default",
    "elu.default", "gelu.default", "leaky_relu.default", "hardtanh.default"]}

X, Y = torch.rand(8, 784, generator=torch.Generator().manual_seed(0)), torch.arange(8) % 10


def cnn_ir():
    return export(mnist_cnn(0), spiral_loss, X, Y)


def test_mnist_cnn_exports_with_multi_output_nodes():
    ir = cnn_ir().ir
    assert ir["version"] == 2 and MODELS["mnist-cnn"][0] is mnist_cnn
    assert not any("getitem" in n["op"] for n in ir["nodes"])
    pools = [n for n in ir["nodes"] if n["op"] == "aten.max_pool2d_with_indices.default"]
    assert len(pools) == 2 and all([o["dtype"] for o in n["outs"]] == ["float32", "int64"] for n in pools)
    backs = [n for n in ir["nodes"] if n["op"] == "aten.convolution_backward.default"]
    assert [n["outs"][0] is None for n in backs].count(True) == 1   # the first conv needs no input gradient
    assert all("out" not in n for n in pools + backs)


def test_m3_matches_the_traced_cnn_graph_exactly():
    model = mnist_cnn(0)
    res = export(model, spiral_loss, X, Y)
    gm = trace_step(model, spiral_loss, X, Y, tracing_mode="real").gm
    new_g, _, loss_g = gm(dict(res.weights), {}, {}, X, Y, torch.tensor(0.1))
    new_m, loss_m = run_step(res.ir, res.weights, {"x": X, "y": Y}, {"lr": 0.1})
    assert torch.equal(loss_m, loss_g)
    assert all(torch.equal(new_m[k], new_g[k]) for k in res.weights)


def test_cnn_trains_on_m3():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(320, 784, generator=g)
    y = (x[:, :392].sum(1) > x[:, 392:].sum(1)).long()
    res = cnn_ir()
    w, means = res.weights, []
    for c in range(5):
        w, losses = run_chunk(res.ir, w, {"x": x[c * 64:(c + 1) * 64], "y": y[c * 64:(c + 1) * 64]}, {"lr": 0.1})
        means.append(sum(losses) / len(losses))
    assert means[-1] < means[0], means


def test_zoo_uses_exactly_the_supported_ops():
    xs, ys = make_spiral()
    base = set(export(spiral_mlp(), spiral_loss, xs[:8], ys[:8]).ir["ops"])
    base |= set(export(mnist_mlp(), spiral_loss, X, Y).ir["ops"])
    zoo = set(export(cnn_zoo(0), spiral_loss, X, Y).ir["ops"])
    assert zoo == base | NEW_CNN_OPS, (sorted(zoo - base - NEW_CNN_OPS), sorted((base | NEW_CNN_OPS) - zoo))


def test_silu_exports_since_in_place_ops_are_removed():
    # SiLU's backward traces in-place ops; the exporter now traces such models again functionalized (transformers work)
    m = nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 4, 3), nn.SiLU(), nn.Flatten(), nn.Linear(4 * 26 * 26, 10))
    res = export(m, spiral_loss, X, Y)
    validate_ir(res.ir)
    assert not [op for op in res.ir["ops"] if op.split(".")[1].endswith("_")]
    _, loss = run_step(res.ir, res.weights, {"x": X, "y": Y}, {"lr": 0.1})
    assert abs(float(loss) - float(spiral_loss(m(X), Y))) < 1e-6


def _multi(ir):
    return next(n for n in ir["nodes"] if "outs" in n)


@pytest.mark.parametrize("mutate, message", [
    (lambda ir: _multi(ir)["outs"].__setitem__(0, copy.deepcopy(_multi(ir)["outs"][1])), "duplicate name"),
    (lambda ir: _multi(ir).__setitem__("out", {"dtype": "float32", "shape": []}), "exactly one of out and outs"),
    (lambda ir: _multi(ir).pop("outs"), "exactly one of out and outs"),
    (lambda ir: ir["nodes"][-1]["args"].__setitem__(0, {"ref": _multi(ir)["name"]}), "unknown ref"),
    (lambda ir: ir.__setitem__("version", 1), "unknown version"),
])
def test_validate_multi_output_rules(mutate, message):
    ir = copy.deepcopy(cnn_ir().ir)
    mutate(ir)
    with pytest.raises(IRError, match=message):
        validate_ir(ir)


def test_cnn_lan_config_loads():
    from pathlib import Path
    from host.experiments.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "mnist-cnn-lan.toml")
    assert (cfg.model, cfg.target_accuracy, cfg.name) == ("mnist-cnn", 0.98, "mnist-cnn-lan")


class _Split(nn.Module):                                  # final review Important 1: an open-ended channel split
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3)
        self.head = nn.Linear(8 * 26 * 26, 10)

    def forward(self, x):
        h = self.conv(x.view(-1, 1, 28, 28))
        return self.head(torch.cat([h[:, 4:].relu(), h[:, :4].tanh()], 1).flatten(1))


def test_open_ended_slices_export_and_run_exactly():
    model = _Split()
    res = export(model, spiral_loss, X, Y)                # x[:, 4:] traces with end = 2**63 - 1
    ends = [n["args"][3] for n in res.ir["nodes"] if n["op"] == "aten.slice.Tensor"]
    assert ends and all(e <= 8 for e in ends)
    gm = trace_step(model, spiral_loss, X, Y, tracing_mode="real").gm
    new_g, _, loss_g = gm(dict(res.weights), {}, {}, X, Y, torch.tensor(0.1))
    new_m, loss_m = run_step(res.ir, res.weights, {"x": X, "y": Y}, {"lr": 0.1})
    assert torch.equal(loss_m, loss_g) and all(torch.equal(new_m[k], new_g[k]) for k in res.weights)


def test_lenet5_exports_with_supported_ops_and_runs_exactly():   # the classic LeNet-5 (LeCun et al., 1998)
    from host.models.cnn import lenet5
    model = lenet5(0)
    assert sum(p.numel() for p in model.parameters()) == 61706 and MODELS["lenet5"][0] is lenet5
    res = export(model, spiral_loss, X, Y)
    xs, ys = make_spiral()
    supported = set(export(cnn_zoo(0), spiral_loss, X, Y).ir["ops"]) | set(
        export(spiral_mlp(), spiral_loss, xs[:8], ys[:8]).ir["ops"])   # every op the GPU tests cover
    assert set(res.ir["ops"]) <= supported, sorted(set(res.ir["ops"]) - supported)
    gm = trace_step(model, spiral_loss, X, Y, tracing_mode="real").gm
    new_g, _, loss_g = gm(dict(res.weights), {}, {}, X, Y, torch.tensor(0.1))
    new_m, loss_m = run_step(res.ir, res.weights, {"x": X, "y": Y}, {"lr": 0.1})
    assert torch.equal(loss_m, loss_g) and all(torch.equal(new_m[k], new_g[k]) for k in res.weights)
