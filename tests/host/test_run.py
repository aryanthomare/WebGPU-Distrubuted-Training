import pytest
import torch

from host.exporter import export, trace_step
from host.interp import InputError, run_chunk, run_step
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp


def spiral():
    x, y = make_spiral()
    res = export(spiral_mlp(), spiral_loss, x[:8], y[:8])
    return res.ir, res.weights, x, y


def test_step_matches_traced_graph_exactly():
    x, y = make_spiral()
    model = spiral_mlp()
    res = export(model, spiral_loss, x[:8], y[:8])
    gm = trace_step(model, spiral_loss, x[:8], y[:8], tracing_mode="real").gm
    new_g, _, loss_g = gm(dict(res.weights), {}, {}, x[:8], y[:8], torch.tensor(0.1))
    new_m, loss_m = run_step(res.ir, res.weights, {"x": x[:8], "y": y[:8]}, {"lr": 0.1})
    assert torch.equal(loss_m, loss_g)
    assert all(torch.equal(new_m[k], new_g[k]) for k in res.weights)


def test_chunk_matches_eager_sgd():
    ir, w, x, y = spiral()
    w_m, losses = run_chunk(ir, w, {"x": x[:40], "y": y[:40]}, {"lr": 0.1})
    ref, eager = spiral_mlp(), []
    for i in range(5):
        loss = spiral_loss(ref(x[i * 8:(i + 1) * 8]), y[i * 8:(i + 1) * 8])
        ref.zero_grad()
        loss.backward()
        eager.append(loss.item())
        with torch.no_grad():
            for p in ref.parameters():
                p -= 0.1 * p.grad
    assert len(losses) == 5 and max(abs(a - b) for a, b in zip(losses, eager)) < 1e-6
    assert all(torch.allclose(w_m[k], v, atol=1e-6) for k, v in ref.state_dict().items())


def test_chunk_rows_must_be_multiple_of_batch():                     # Review Focus 4
    ir, w, x, y = spiral()
    with pytest.raises(InputError, match="multiple of 8"):
        run_chunk(ir, w, {"x": x[:20], "y": y[:20]}, {"lr": 0.1})


@pytest.mark.parametrize("change, word", [
    (lambda w: w.pop("0.bias"), "missing"),
    (lambda w: w.__setitem__("extra", torch.zeros(1)), "unexpected"),
    (lambda w: w.__setitem__("0.weight", torch.zeros(2, 16)), "shape")])
def test_weights_must_match_graph(change, word):                      # Review Focus 3
    ir, w, x, y = spiral()
    w = dict(w)
    change(w)
    with pytest.raises(InputError, match=word):
        run_step(ir, w, {"x": x[:8], "y": y[:8]}, {"lr": 0.1})


def test_step_frees_values_after_their_last_reader(monkeypatch):  # final review Critical 1: big graphs' host memory
    import weakref
    from host.coordinator.engine import build_run
    from host.experiments.config import RunConfig
    import host.interp.run as run
    setup = build_run(RunConfig())
    batch = {"x": setup.x[setup.train_idx[:8]], "y": setup.y[setup.train_idx[:8]]}
    made, alive = [], []
    real = run.resolve_op

    def spy(op):
        f = real(op)

        def g(*a, **k):
            alive[:] = [r() is not None for r in made]  # how many earlier node values still exist at this node
            out = f(*a, **k)
            if isinstance(out, torch.Tensor):
                made.append(weakref.ref(out))
            return out
        return g

    monkeypatch.setattr(run, "resolve_op", spy)
    run.run_step(setup.ir, setup.weights, batch, {"lr": 0.1})
    assert sum(alive) < len(alive) / 2, f"{sum(alive)} of {len(alive)} values still held at the last node"
