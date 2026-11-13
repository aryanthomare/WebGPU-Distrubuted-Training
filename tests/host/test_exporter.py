import json

import pytest
import torch
import torch.nn as nn

from host.exporter import ExportError, export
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


@pytest.mark.parametrize("layer, word", [(_Noise(), "random"), (nn.BatchNorm1d(16), "in-place")])
def test_refused_layers(layer, word):
    model = nn.Sequential(nn.Linear(2, 16), layer, nn.Linear(16, 3)).train()
    with pytest.raises(ExportError, match=word):
        export(model, spiral_loss, torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))


def test_spiral_shapes_and_determinism():
    x, y = make_spiral()
    assert x.shape == (900, 2) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and set(y.tolist()) == {0, 1, 2}
    x2, y2 = make_spiral()
    assert torch.equal(x, x2) and torch.equal(y, y2)
    m1, m2 = spiral_mlp(), spiral_mlp()
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
