import math
from pathlib import Path

import torch

from host.coordinator.evaluate import evaluate
from host.coordinator.strategy import STRATEGIES, FedAvg, Result
from host.encoding import decode_tensor_set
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
    assert STRATEGIES["fedavg"] is FedAvg


def test_evaluate_spiral():
    x, y = make_spiral()
    weights = decode_tensor_set((FIX / "weights.wgts").read_bytes())
    m = evaluate(spiral_mlp(), spiral_loss, weights, x, y)
    assert 0 <= m["accuracy"] <= 1 and math.isfinite(m["loss"])
    zeros = {k: torch.zeros_like(v) for k, v in weights.items()}
    zeros["2.bias"] = torch.tensor([5.0, 0.0, 0.0])
    assert evaluate(spiral_mlp(), spiral_loss, zeros, x, y)["accuracy"] == (y == 0).float().mean().item()
