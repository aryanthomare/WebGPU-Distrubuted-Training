import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set
from host.exporter import export
from host.interp import run_chunk
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp
from scripts.make_fixtures import make_mnist_fixtures, make_spiral_fixtures

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"
# The committed fixtures are the reference. Only the traced graph is byte-identical on every machine: seeded data
# (sin/cos), weight init and computed results differ in the last bits between CPUs (x86 vs ARM, seen up to ~4e-7),
# so regenerated tensor files are compared with a tolerance. Exactness vs the traced graph is covered same-process
# in test_run.py.
EXACT_FILES = ["graph.json"]
TENSOR_FILES = ["after_chunk.wgts", "after_probe.wgts", "chunk.wgts", "epoch.wgts", "probe.wgts", "weights.wgts"]
TOL = 1e-6
# 112 steps let last-bit CPU differences grow, so the epoch result gets a looser cross-machine tolerance
EPOCH_FILES = {"after_epoch.wgts"}
EPOCH_TOL = 1e-5


def _close(a: dict, b: dict, tol: float = TOL) -> bool:
    return list(a) == list(b) and all(torch.allclose(a[k], b[k], rtol=0, atol=tol) for k in a)


def test_fixtures_regenerate(tmp_path):
    make_spiral_fixtures(tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(f.name for f in FIX.iterdir())
    for name in EXACT_FILES:
        assert (tmp_path / name).read_bytes() == (FIX / name).read_bytes(), name
    for name in TENSOR_FILES + sorted(EPOCH_FILES):
        got_t, want_t = (decode_tensor_set((d / name).read_bytes()) for d in (tmp_path, FIX))
        assert _close(got_t, want_t, EPOCH_TOL if name in EPOCH_FILES else TOL), name
    got, want = (json.loads((d / "expected.json").read_text()) for d in (tmp_path, FIX))
    assert got["lr"] == want["lr"]
    losses = lambda e: [e["probe_loss"], *e["chunk_losses"]]
    assert max(abs(a - b) for a, b in zip(losses(got), losses(want), strict=True)) < TOL
    assert max(abs(a - b) for a, b in zip(got["epoch_losses"], want["epoch_losses"], strict=True)) < EPOCH_TOL


def test_m3_reproduces_fixtures():
    ir = json.loads((FIX / "graph.json").read_text())
    exp = json.loads((FIX / "expected.json").read_text())

    def load(name):
        return decode_tensor_set((FIX / name).read_bytes())

    w1, l1 = run_chunk(ir, load("weights.wgts"), load("probe.wgts"), {"lr": exp["lr"]})
    w2, l2 = run_chunk(ir, w1, load("chunk.wgts"), {"lr": exp["lr"]})
    assert abs(l1[0] - exp["probe_loss"]) < TOL
    assert max(abs(a - b) for a, b in zip(l2, exp["chunk_losses"], strict=True)) < TOL
    for got, name in ((w1, "after_probe.wgts"), (w2, "after_chunk.wgts")):
        assert _close(got, load(name)), name
    w3, l3 = run_chunk(ir, load("weights.wgts"), load("epoch.wgts"), {"lr": exp["lr"]})
    assert len(l3) == 112
    assert max(abs(a - b) for a, b in zip(l3, exp["epoch_losses"], strict=True)) < EPOCH_TOL
    assert _close(w3, load("after_epoch.wgts"), EPOCH_TOL)


def test_training_reduces_loss():
    x, y = make_spiral()
    x, y = x[:896], y[:896]                     # 900 rows is not a multiple of B=8
    res = export(spiral_mlp(), spiral_loss, x[:8], y[:8])
    w, epoch_means = res.weights, []
    for _ in range(10):
        w, losses = run_chunk(res.ir, w, {"x": x, "y": y}, {"lr": 0.5})
        epoch_means.append(sum(losses) / len(losses))
    assert epoch_means[-1] < 0.5 * epoch_means[0], epoch_means


def test_mnist_fixtures_regenerate(tmp_path):            # full-size ReLU MLP: proves the kernels beyond spiral's shapes
    mnist = FIX.parent / "mnist_mlp"
    make_mnist_fixtures(tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(f.name for f in mnist.iterdir())
    assert (tmp_path / "graph.json").read_bytes() == (mnist / "graph.json").read_bytes()
    for name in ["after_chunk.wgts", "after_probe.wgts", "chunk.wgts", "probe.wgts", "weights.wgts"]:
        got_t, want_t = (decode_tensor_set((d / name).read_bytes()) for d in (tmp_path, mnist))
        assert _close(got_t, want_t), name
    ir = json.loads((mnist / "graph.json").read_text())
    assert {"aten.relu.default", "aten.le.Scalar"} <= set(ir["ops"])


def test_mnist_cnn_fixtures_regenerate(tmp_path):        # CNN: multi-output nodes, convolution and pooling
    from host.models.cnn import mnist_cnn
    fix = FIX.parent / "mnist_cnn"
    make_mnist_fixtures(tmp_path, mnist_cnn)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(f.name for f in fix.iterdir())
    assert (tmp_path / "graph.json").read_bytes() == (fix / "graph.json").read_bytes()
    for name in ["after_chunk.wgts", "after_probe.wgts", "chunk.wgts", "probe.wgts", "weights.wgts"]:
        got_t, want_t = (decode_tensor_set((d / name).read_bytes()) for d in (tmp_path, fix))
        assert list(got_t) == list(want_t) and all(
            torch.allclose(got_t[k], want_t[k], rtol=1e-5, atol=1e-6) for k in got_t), name  # ARM vs x86 BLAS


def test_cnn_zoo_fixtures_regenerate(tmp_path):          # every supported CNN building block in one graph
    from host.models.cnn import cnn_zoo
    fix = FIX.parent / "cnn_zoo"
    make_mnist_fixtures(tmp_path, cnn_zoo)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(f.name for f in fix.iterdir())
    assert (tmp_path / "graph.json").read_bytes() == (fix / "graph.json").read_bytes()
    for name in ["after_chunk.wgts", "after_probe.wgts", "chunk.wgts", "probe.wgts", "weights.wgts"]:
        got_t, want_t = (decode_tensor_set((d / name).read_bytes()) for d in (tmp_path, fix))
        assert list(got_t) == list(want_t) and all(
            torch.allclose(got_t[k], want_t[k], rtol=1e-5, atol=1e-6) for k in got_t), name  # ARM vs x86 BLAS
