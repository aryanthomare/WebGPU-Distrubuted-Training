import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from host.coordinator.evaluate import evaluate
from host.coordinator.strategy import FedAvg, Result, make_strategy
from host.encoding import decode_tensor_set
from host.experiments.config import RunConfig
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"


def r(device, value, samples):
    return Result(device_id=device, weights={"w": torch.tensor([value])}, samples=samples, losses=[])


def test_weighted_mean():
    out = FedAvg().combine({"w": torch.tensor([9.0])}, [r("a", 0.0, 300), r("b", 4.0, 100)])
    assert torch.allclose(out["w"], torch.tensor([1.0]))


def test_order_independent():
    g = {"w": torch.tensor([0.0])}
    results = [r("a", 0.1, 7), r("b", 0.2, 3), r("c", 0.7, 11)]
    assert torch.equal(FedAvg().combine(g, results)["w"], FedAvg().combine(g, results[::-1])["w"])


def test_no_results_keeps_weights():                    # Review Focus 3
    g = {"w": torch.tensor([3.0])}
    assert torch.equal(FedAvg().combine(g, [])["w"], g["w"])
    assert isinstance(make_strategy(RunConfig()), FedAvg)


def test_evaluate_spiral():
    x, y = make_spiral()
    weights = decode_tensor_set((FIX / "weights.wgts").read_bytes())
    m = evaluate(spiral_mlp(), spiral_loss, weights, x, y)
    assert 0 <= m["accuracy"] <= 1 and math.isfinite(m["loss"])
    zeros = {k: torch.zeros_like(v) for k, v in weights.items()}
    zeros["2.bias"] = torch.tensor([5.0, 0.0, 0.0])
    assert evaluate(spiral_mlp(), spiral_loss, zeros, x, y)["accuracy"] == (y == 0).float().mean().item()


# server-side optimizers (fedopt): a result at 1.0 against global 0.0 gives delta = 1
g = {"w": torch.tensor([0.0])}


def opt(name, **kw):
    return make_strategy(replace(RunConfig(), strategy="fedopt", server_optimizer=name, **kw))


def test_sgd_scales_the_step():
    assert opt("sgd", server_lr=0.5).combine(g, [r("a", 1.0, 10)])["w"].item() == 0.5


def test_sgd_lr_1_is_fedavg():
    res = [r("a", 0.3, 7), r("b", 0.9, 3)]
    assert torch.allclose(opt("sgd").combine(g, res)["w"], FedAvg().combine(g, res)["w"], rtol=0, atol=1e-7)


def test_momentum_accumulates():                      # m=1, w=1; then delta=1 again: m=1.9, w=2.9
    s = opt("momentum")
    w = s.combine(g, [r("a", 1.0, 1)])
    w = s.combine(w, [r("a", w["w"].item() + 1.0, 1)])
    assert w["w"].item() == pytest.approx(2.9, rel=1e-6) and s.steps == 2


def test_nesterov_looks_ahead():  # m=1, w=0.7*(0.9*1+1)=1.33; then delta=1: m=1.9, w=1.33+0.7*(0.9*1.9+1)=3.227
    s = opt("nesterov")
    w = s.combine(g, [r("a", 1.0, 1)])
    assert w["w"].item() == pytest.approx(1.33, rel=1e-6)
    w = s.combine(w, [r("a", w["w"].item() + 1.0, 1)])
    assert w["w"].item() == pytest.approx(3.227, rel=1e-6) and s.steps == 2


def test_nesterov_state_round_trip():
    a = opt("nesterov")
    w = a.combine(g, [r("a", 1.0, 1)])
    b = opt("nesterov")
    b.load_state(a.state(), a.steps)
    nxt = [r("a", 0.4, 1)]
    assert torch.equal(a.combine(w, nxt)["w"], b.combine(w, nxt)["w"])


def test_nesterov_refuses_adam_keys():
    with pytest.raises(ValueError, match="server_beta1"):
        make_strategy(replace(RunConfig(), strategy="fedopt", server_optimizer="nesterov", server_beta1=0.9))


@pytest.mark.parametrize("name, v", [("adam", 0.99 * 1e-6 + 0.01), ("yogi", 1e-6 + 0.01)])
def test_adaptive_first_step(name, v):                # m = 0.1; v from tau^2 = 1e-6
    w = opt(name).combine(g, [r("a", 1.0, 1)])["w"].item()
    assert w == pytest.approx(0.01 * 0.1 / (math.sqrt(v) + 1e-3), rel=1e-5)


def test_yogi_v_shrinks_gently():                     # v > delta^2: yogi takes off only (1-b2)*delta^2, adam 1% of v
    s = opt("yogi")
    s.combine(g, [r("a", 1.0, 1)])
    v1 = s.state()["v/w"].item()
    s.combine({"w": torch.tensor([5.0])}, [r("a", 5.001, 1)])   # delta^2 ~ 1e-6 < v1
    assert s.state()["v/w"].item() == pytest.approx(v1 - 0.01 * 1e-6, rel=1e-4)


def test_no_results_takes_no_step():
    s = opt("adam")
    w = s.combine(g, [r("a", 1.0, 1)])
    before = s.state()
    assert torch.equal(s.combine(w, [])["w"], w["w"]) and s.steps == 1
    assert all(torch.equal(before[k], s.state()[k]) for k in before)


def test_state_round_trip():
    a = opt("yogi")
    w = a.combine(g, [r("a", 1.0, 1)])
    b = opt("yogi")
    b.load_state(a.state(), a.steps)
    nxt = [r("a", 0.4, 1)]
    assert torch.equal(a.combine(w, nxt)["w"], b.combine(w, nxt)["w"]) and b.steps == 2


@pytest.mark.parametrize("kw, word", [
    ({"strategy": "fedopt"}, "server_optimizer"),
    ({"strategy": "fedopt", "server_optimizer": "lamb"}, "lamb"),
    ({"strategy": "fedopt", "server_optimizer": "sgd", "server_beta1": 0.9}, "server_beta1"),
    ({"server_lr": 0.5}, "server_lr"),                # fedavg takes no server_* keys
])
def test_bad_server_settings_are_refused(kw, word):
    with pytest.raises(ValueError, match=word):
        make_strategy(replace(RunConfig(), **kw))
