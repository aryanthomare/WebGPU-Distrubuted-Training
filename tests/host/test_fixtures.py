import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set
from host.exporter import export
from host.interp import run_chunk
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp
from scripts.make_fixtures import make_spiral_fixtures

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"


def test_fixtures_regenerate_byte_identical(tmp_path):
    make_spiral_fixtures(tmp_path)
    expected = sorted(f.name for f in FIX.iterdir())
    assert sorted(f.name for f in tmp_path.iterdir()) == expected
    for name in expected:
        assert (tmp_path / name).read_bytes() == (FIX / name).read_bytes(), name


def test_m3_reproduces_fixtures_exactly():
    ir = json.loads((FIX / "graph.json").read_text())
    exp = json.loads((FIX / "expected.json").read_text())

    def load(name):
        return decode_tensor_set((FIX / name).read_bytes())

    w1, l1 = run_chunk(ir, load("weights.wgts"), load("probe.wgts"), {"lr": exp["lr"]})
    w2, l2 = run_chunk(ir, w1, load("chunk.wgts"), {"lr": exp["lr"]})
    assert l1 == [exp["probe_loss"]] and l2 == exp["chunk_losses"]
    for got, name in ((w1, "after_probe.wgts"), (w2, "after_chunk.wgts")):
        want = load(name)
        assert list(got) == list(want)
        assert all(torch.equal(got[k], v) for k, v in want.items()), name


def test_training_reduces_loss():
    x, y = make_spiral()
    x, y = x[:896], y[:896]                     # 900 rows is not a multiple of B=8
    res = export(spiral_mlp(), spiral_loss, x[:8], y[:8])
    w, epoch_means = res.weights, []
    for _ in range(10):
        w, losses = run_chunk(res.ir, w, {"x": x, "y": y}, {"lr": 0.5})
        epoch_means.append(sum(losses) / len(losses))
    assert epoch_means[-1] < 0.5 * epoch_means[0], epoch_means
