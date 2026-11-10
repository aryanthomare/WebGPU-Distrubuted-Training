import json

import torch

from host.exporter import export
from host.interp import run_step, validate_ir
from host.models.bench import bench_mlp
from host.models.spiral import spiral_loss
from scripts.make_bench import make_bench


def test_bench_mlp_has_2_39m_weights():
    n = sum(p.numel() for p in bench_mlp().parameters())
    assert n == 2 * (384 * 1536 + 1536 + 1536 * 384 + 384) + 384 * 65 + 65


def test_bench_mlp_exports_and_matches_torch():
    model = bench_mlp(width=24, hidden=96)
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(64, 24, generator=g), torch.randint(0, 65, (64,), generator=g)
    res = export(model, spiral_loss, x, y)
    validate_ir(res.ir)
    _, loss = run_step(res.ir, res.weights, {"x": x, "y": y}, {"lr": 0.1})
    assert abs(float(loss) - float(spiral_loss(model(x), y))) < 1e-6


def test_make_bench_writes_a_graph(tmp_path):
    path = make_bench("bench_mlp", 128, tmp_path)
    assert path.name == "bench_mlp_b128.json"
    assert json.loads(path.read_text())["batch_size"] == 128
