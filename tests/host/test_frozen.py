"""Frozen parameters (requires_grad=False): `const` inputs of the graph, sent with the weights and never trained."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from eager import device_problems, eager_update

from host.exporter import export
from host.interp import run_step

X, Y = torch.randn(4, 16, generator=torch.Generator().manual_seed(0)), torch.tensor([1, 2, 3, 1])


def model():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 10))
    m[0].requires_grad_(False)
    m[1].bias.requires_grad_(False)
    return m


def test_only_the_trained_parameters_change_and_match_pytorch():
    res = export(model(), F.cross_entropy, X, Y)
    assert {"0.weight", "0.bias", "1.bias"} <= set(res.consts) and "0.weight" not in res.weights
    assert not device_problems(res.ir)
    got, loss = run_step(res.ir, {**res.weights, **res.consts}, {"x": X, "y": Y}, {"lr": 0.1})
    trained = [n for n, p in model().named_parameters() if p.requires_grad]
    assert set(got) == {*trained, "1.running_mean", "1.running_var"}
    m = model()
    F.cross_entropy(m(X), Y).backward()
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert torch.allclose(got[n], p - 0.1 * p.grad, atol=1e-6), n
    assert torch.allclose(got["1.running_mean"], m[1].running_mean, atol=1e-6)


def test_optimizers_keep_no_state_for_a_frozen_parameter():
    for optimizer in ({"name": "adamw"}, {"name": "muon"}):
        ir = export(model(), F.cross_entropy, X, Y, optimizer=optimizer).ir
        assert not [i for i in ir["inputs"] if i["role"] == "state" and i["state_name"].endswith(("0.weight", "0.bias"))
                    and ".0." in f".{i['state_name']}"]


def test_a_model_with_nothing_frozen_has_no_constants():
    res = export(nn.Linear(16, 10), F.cross_entropy, X, Y)
    assert not res.consts and res.ir["version"] == 2
