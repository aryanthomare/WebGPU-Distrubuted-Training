"""The MNIST VAE (noise in the training step) and the mixture of experts (top-k routing)."""
import torch
from eager import device_problems

from host.exporter import export
from host.interp import run_chunk
from host.models import MODELS

X = (torch.rand(8, 784, generator=torch.Generator().manual_seed(0)) > 0.9).float()  # mostly black, like digits


def test_the_vae_samples_in_training_only_and_its_loss_falls():
    make, loss, _ = MODELS["mnist-vae"]
    model = make(0).eval()
    assert torch.equal(model(X), model(X))  # evaluation reads the mean
    res = export(make(0), loss, X, X.clone(), optimizer={"name": "adamw"})
    assert res.ir["version"] == 4 and not device_problems(res.ir)
    start = {**res.weights, **res.consts}
    rows = {"x": X.repeat(20, 1), "y": X.repeat(20, 1)}
    _, a = run_chunk(res.ir, start, rows, {"lr": 3e-3, "seed": 1})
    _, b = run_chunk(res.ir, start, rows, {"lr": 3e-3, "seed": 2})
    assert a[0] != b[0] and a[-1] < 0.6 * a[0]


def test_the_mixture_uses_two_experts_a_row_and_every_expert_can_learn():
    make, loss, _ = MODELS["mnist-moe"]
    model, y = make(0), torch.arange(8) % 10
    gates = model.gates(model.first(X))
    assert ((gates > 0).sum(-1) == 2).all() and torch.allclose(gates.sum(-1), torch.ones(8))
    res = export(make(0), loss, X, y)
    assert not device_problems(res.ir) and "aten.sort.stable" in res.ir["ops"]
    _, losses = run_chunk(res.ir, {**res.weights, **res.consts}, {"x": X.repeat(20, 1), "y": y.repeat(20)}, {"lr": 0.1})
    assert losses[-1] < 0.5 * losses[0]
