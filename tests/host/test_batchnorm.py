"""BatchNorm: its running mean and variance as untrained params, through the exporter, M3, the round strategies and runs."""
import json
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
from eager import NODE, device_problems

from host.coordinator.engine import Coordinator
from host.coordinator.sim import SimDevice
from host.coordinator.strategy import Result, make_strategy
from host.experiments.config import RunConfig
from host.experiments.replay import compare
from host.exporter import ExportError, export
from host.interp import run_step, validate_ir
from host.models import MODELS
from host.models.cnn import mnist_resnet
from host.models.spiral import spiral_loss

G = torch.Generator().manual_seed(0)
X, Y = torch.randn(3, 8, 16, generator=G), torch.randint(0, 4, (3, 8), generator=G)


def mlp():
    return nn.Sequential(nn.Linear(16, 12), nn.BatchNorm1d(12), nn.ReLU(), nn.Linear(12, 4))


def cnn():
    return nn.Sequential(nn.Unflatten(1, (1, 4, 4)), nn.Conv2d(1, 6, 3), nn.BatchNorm2d(6, momentum=0.3, affine=False),
                         nn.Flatten(), nn.Linear(24, 4))


class Twice(nn.Module):  # one layer called twice in a forward pass
    def __init__(self):
        super().__init__()
        self.a, self.norm, self.b = nn.Linear(16, 16), nn.BatchNorm1d(16), nn.Linear(16, 4)

    def forward(self, x):
        return self.b(self.norm(torch.tanh(self.a(self.norm(x)))))


def three_steps(make):
    """(M3's params after 3 steps, eager PyTorch's params and buffers), and checks each loss."""
    torch.manual_seed(0)
    model = make()
    res = export(model, spiral_loss, X[0], Y[0])
    validate_ir(res.ir)
    if NODE:
        assert not device_problems(res.ir)
    opt, w = torch.optim.SGD(model.parameters(), 0.1), res.weights
    for x, y in zip(X, Y):
        w, loss = run_step(res.ir, {**w, **res.consts}, {"x": x, "y": y}, {"lr": 0.1})
        opt.zero_grad()
        want = spiral_loss(model(x), y)
        want.backward()
        opt.step()
        assert abs(loss.item() - want.item()) < 1e-5
    return res, w, {**dict(model.named_parameters()), **dict(model.named_buffers())}


@pytest.mark.parametrize("make", [mlp, cnn, Twice])  # Twice: the statistics update twice a step, in order
def test_step_matches_pytorch(make):
    res, got, want = three_steps(lambda: make().train())
    assert len(res.stats) == 2 and set(got) == {k for k in want if not k.endswith("num_batches_tracked")}
    assert list(res.weights)[-2:] == res.stats and not res.consts
    for k, w in got.items():
        assert torch.allclose(w, want[k], rtol=1e-5, atol=1e-5), k


def test_frozen_layer_keeps_its_statistics():
    def make():
        model = nn.Sequential(nn.Linear(16, 12), nn.BatchNorm1d(12), nn.Linear(12, 12), nn.BatchNorm1d(12), nn.Linear(12, 4)).train()
        with torch.no_grad():
            model[1].running_mean.fill_(0.5), model[1].running_var.fill_(2.0)
        model[1].eval()
        return model
    res, got, want = three_steps(make)
    assert res.stats == ["3.running_mean", "3.running_var"] and set(res.consts) == {"1.running_mean", "1.running_var"}
    assert all(torch.allclose(w, want[k], rtol=1e-5, atol=1e-5) for k, w in got.items())


def test_unused_layer_keeps_its_statistics():
    class Unused(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.norm = nn.Linear(16, 4), nn.BatchNorm1d(4)

        def forward(self, x):
            return self.a(x)
    res, got, want = three_steps(lambda: Unused().train())
    inputs = {i["name"] for i in res.ir["inputs"]}
    assert not [o for o in res.ir["outputs"] if o["ref"] in inputs]
    assert all(torch.equal(got[k], want[k]) for k in res.stats)


def test_export_leaves_the_model_as_it_was():
    model = mlp().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    export(model, spiral_loss, X[0], Y[0])
    assert list(model.state_dict()) == list(before) and all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    with pytest.raises(ExportError):
        export(model, lambda out, y: torch.linalg.vector_norm(out, 1), X[0], Y[0])
    assert list(model.state_dict()) == list(before)


@pytest.mark.parametrize("layer, word", [
    (nn.BatchNorm1d(16, momentum=None), "momentum"),
    (nn.Sequential(nn.Unflatten(1, (4, 4)), nn.InstanceNorm1d(4, track_running_stats=True), nn.Flatten()), "InstanceNorm")])
def test_other_running_statistics_are_refused(layer, word):
    with pytest.raises(ExportError, match=word):
        export(nn.Sequential(nn.Linear(16, 16), layer, nn.Linear(16, 4)).train(), spiral_loss, X[0], Y[0])


def test_one_value_per_channel_is_refused():  # as in PyTorch: there is no variance of one value
    with pytest.raises(ExportError, match="more than one value"):
        export(mlp().train(), spiral_loss, X[0][:1], Y[0][:1])


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_optimizers_skip_statistics(optimizer):
    res = export(mlp().train(), spiral_loss, X[0], Y[0], optimizer={"name": optimizer})
    state = [i["state_name"] for i in res.ir["inputs"] if i["role"] == "state"]
    assert state and not [s for s in state if "running" in s]
    w, _ = run_step(res.ir, res.weights, {"x": X[0], "y": Y[0]}, {"lr": 0.1}, state={})
    plain = export(mlp().train(), spiral_loss, X[0], Y[0])
    want, _ = run_step(plain.ir, res.weights, {"x": X[0], "y": Y[0]}, {"lr": 0.1})
    assert all(torch.equal(w[k], want[k]) for k in res.stats)


STATS = ["n.running_mean", "n.running_var"]


@pytest.mark.parametrize("kw", [{}, {"strategy": "fedopt", "server_optimizer": "adam"},
                                {"strategy": "fedopt", "server_optimizer": "sgd", "server_lr": 3.0}])
def test_statistics_are_averaged_whatever_the_strategy(kw):
    g = {"w": torch.zeros(2), "n.running_mean": torch.zeros(2), "n.running_var": torch.ones(2)}
    r = lambda d, v, n: Result(d, {"w": torch.ones(2), STATS[0]: torch.full((2,), -v), STATS[1]: torch.full((2,), v)}, n, [])  # noqa: E731
    s = make_strategy(replace(RunConfig(), **kw), STATS)
    out = s.combine(g, [r("a", 0.5, 300), r("b", 2.5, 100)])
    assert torch.equal(out[STATS[0]], torch.full((2,), -1.0)) and torch.equal(out[STATS[1]], torch.ones(2))
    assert not [k for k in s.state() if "running" in k]
    # a stale or rounded change can take a variance below zero, whose square root would be NaN
    assert torch.equal(s.combine(g, [r("a", -0.5, 1)])[STATS[1]], torch.zeros(2))


# ---- runs ----
@pytest.fixture
def digits(monkeypatch):
    """640 images of 4 noisy patterns, with the MNIST ResNet, registered as model "resnet-test" (no download)."""
    g = torch.Generator().manual_seed(1)
    y = torch.arange(640) % 4
    x = torch.rand(4, 784, generator=g)[y] * 0.5 + torch.rand(640, 784, generator=g) * 0.5
    monkeypatch.setitem(MODELS, "resnet-test", (mnist_resnet, spiral_loss, lambda: (x, y)))


RUN = RunConfig(name="bn", model="resnet-test", batch_size=8, lr=0.05, target_seconds=0.2, max_rounds=3, checkpoint_every=1,
                timing_override=True, fixed_s=0.05, per_sample_s=2e-3, test_fraction=0.2)


def devices():
    return [SimDevice("a", 0.05, 2e-3), SimDevice("b", 0.05, 2e-3)]


def test_simulated_run_trains_replays_and_resumes(tmp_path, digits):
    c = Coordinator(RUN, devices(), tmp_path / "a")
    s = c.run()
    losses = [e["loss"] for e in map(json.loads, (s.run_dir / "events.jsonl").read_text().splitlines()) if e["event"] == "eval"]
    assert len(losses) == 3 and losses[-1] < losses[0], losses
    assert compare(s.run_dir)["max_rel_err"] < 1e-6
    stop = Coordinator(replace(RUN, max_rounds=2), devices(), tmp_path / "b").run()
    config = stop.run_dir / "config.json"  # the same run, stopped after round 2
    config.write_text(json.dumps({**json.loads(config.read_text()), "max_rounds": 3}))
    again = Coordinator(RUN, devices(), tmp_path / "b", resume_from=stop.run_dir)
    again.run()
    assert all(torch.equal(again.weights[k], c.weights[k]) for k in c.weights)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_float16_run_keeps_variances_positive(tmp_path, digits, mode):
    from host.coordinator.async_engine import make_coordinator
    cfg = replace(RUN, weights="float16", max_rounds=2, mode=mode, buffer=1 if mode == "async" else RUN.buffer)
    c = make_coordinator(cfg, devices(), tmp_path)
    c.run()
    variances = [v for k, v in c.weights.items() if k.endswith("running_var")]
    assert len(variances) == 9 and all((v >= 0).all() for v in variances)
