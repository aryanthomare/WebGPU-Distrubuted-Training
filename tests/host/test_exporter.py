import json

import pytest
import torch
import torch.nn as nn

from host.encoding import encode_tensor_set
from host.exporter import ExportError, export
from host.interp import run_step
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp


def spiral_export():
    x, y = make_spiral()
    return export(spiral_mlp(), spiral_loss, x[:8], y[:8])


def test_spiral_ir_structure():
    ir = spiral_export().ir
    assert (ir["format"], ir["version"], ir["torch_version"], ir["batch_size"]) == ("wgdt-ir", 2, "2.13.0", 8)
    roles = [(i["role"], i.get("state_dict") or i.get("batch_name") or i.get("hyper_name")) for i in ir["inputs"]]
    assert roles == [("param", "0.weight"), ("param", "0.bias"), ("param", "2.weight"), ("param", "2.bias"),
                     ("batch", "x"), ("batch", "y"), ("hyper", "lr")]
    assert ir["inputs"][5]["dtype"] == "int64" and ir["inputs"][6]["shape"] == []
    assert len(ir["nodes"]) == 62 and len(ir["ops"]) == 21            # pinned torch 2.13.0, from the spike
    assert ir["ops"] == sorted({n["op"] for n in ir["nodes"]})
    params = [i["name"] for i in ir["inputs"] if i["role"] == "param"]
    assert [o["replaces"] for o in ir["outputs"] if o["role"] == "param"] == params
    assert [o["role"] for o in ir["outputs"]].count("loss") == 1
    json.dumps(ir, allow_nan=False)                                     # strict JSON (Review Focus 2)


def test_values_are_tagged():
    nodes = {n["op"]: n for n in spiral_export().ir["nodes"]}
    assert nodes["aten.permute.default"]["args"][1] == [1, 0]
    assert nodes["aten._to_copy.default"]["kwargs"] == {"dtype": {"dtype": "float32"}}   # device kwarg dropped
    assert all(isinstance(a, dict) and "ref" in a for a in nodes["aten.addmm.default"]["args"])


def test_nested_names_link_by_state_dict():                            # Review Focus 1
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(2, 4))
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            return self.head(torch.tanh(self.encoder(x)))

    net = Net()
    res = export(net, spiral_loss, torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))
    assert [i["state_dict"] for i in res.ir["inputs"] if i["role"] == "param"] == list(dict(net.named_parameters()))
    assert list(res.weights) == list(dict(net.named_parameters()))


class _Noise(nn.Module):  # a random op other than dropout (dropout is traced as masks: graph version 4)
    def forward(self, x):
        return x + torch.rand_like(x)


def test_random_ops_are_refused():
    model = nn.Sequential(nn.Linear(2, 16), _Noise(), nn.Linear(16, 3)).train()
    with pytest.raises(ExportError, match="random"):
        export(model, spiral_loss, torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))


def test_spiral_shapes_and_determinism():
    x, y = make_spiral()
    assert x.shape == (900, 2) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and set(y.tolist()) == {0, 1, 2}
    x2, y2 = make_spiral()
    assert torch.equal(x, x2) and torch.equal(y, y2)
    m1, m2 = spiral_mlp(), spiral_mlp()
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


# ---- models and losses that would train differently from PyTorch without a word ----
class _Cached(nn.Module):
    """A parameter also reached through a plain Python list."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(2, 3))
        self.cached = [self.w]

    def forward(self, x):
        return x @ self.cached[0]


class _Ema(nn.Module):
    """A buffer replaced in the forward pass, not changed in place."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 3)
        self.register_buffer("ema", torch.zeros(3))

    def forward(self, x):
        y = self.a(x)
        self.ema = 0.9 * self.ema + 0.1 * y.detach().mean(0)
        return y - self.ema


def _frozen():
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Linear(4, 3))
    model[1].weight.requires_grad_(False)
    return model


@pytest.mark.parametrize("make, word", [
    (_Cached, "w: .*by reference"),
    (_Ema, "ema: .*replaced"),
    (_frozen, "1.weight: .*requires_grad"),
    (lambda: nn.Sequential(nn.Linear(2, 16), nn.Unflatten(1, (1, 4, 4)), nn.Conv2d(1, 3, 3, padding=1, padding_mode="circular"),
                           nn.AdaptiveAvgPool2d(1), nn.Flatten()), "as_strided"),
])
def test_silently_wrong_models_are_refused(make, word):
    with pytest.raises(ExportError, match=word):
        export(make(), nn.functional.cross_entropy, torch.randn(4, 2), torch.tensor([0, 1, 2, 0]))


def test_a_loss_that_reads_the_models_own_parameters_is_refused():  # its penalty would stay at its first value
    model = nn.Linear(2, 3)
    loss = lambda o, y: nn.functional.cross_entropy(o, y) + 0.1 * sum(p.pow(2).sum() for p in model.parameters())  # noqa: E731
    with pytest.raises(ExportError, match="weight: .*by reference"):
        export(model, loss, torch.randn(4, 2), torch.tensor([0, 1, 2, 0]))


def test_a_frozen_teacher_is_a_constant():  # its tensors are not the model's own
    teacher = nn.Linear(2, 3)
    res = export(nn.Linear(2, 3), lambda o, y: (o - teacher.weight.sum()).pow(2).mean(), torch.randn(4, 2), torch.tensor([0, 1, 2, 0]))
    assert torch.equal(res.consts["const.0"], teacher.weight)


@pytest.mark.parametrize("shared", [nn.Linear(4, 4), nn.BatchNorm1d(4)])
def test_a_layer_registered_twice_exports_real_weights(shared):
    model = nn.Sequential(nn.Linear(2, 4), shared, nn.ReLU(), shared, nn.Linear(4, 3))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x, y = torch.randn(4, 2), torch.tensor([0, 1, 2, 0])
    res = export(model, nn.functional.cross_entropy, x, y)
    assert encode_tensor_set(res.weights)
    assert all(type(p) is nn.Parameter for p in model.parameters())  # the model is left as it was
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    got, _ = run_step(res.ir, {**res.weights, **res.consts}, {"x": x, "y": y}, {"lr": 0.1})
    opt = torch.optim.SGD(model.parameters(), 0.1)
    nn.functional.cross_entropy(model(x), y).backward()
    opt.step()
    want = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    assert all(torch.allclose(got[k], want[k], atol=1e-6) for k in got)
