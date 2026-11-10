"""Export a benchmark graph for `npm run bench` (device/): fixtures/bench/<model>_b<batch>.json, git-ignored.
The page makes its own random weights and batches, so only the graph is written.

Run from the repo root: python -m scripts.make_bench bench_mlp 16384
"""
import json
import sys
from pathlib import Path

import torch

from host.exporter import export
from host.models.bench import bench_mlp
from host.models.cnn import lenet5
from host.models.mnist import mnist_mlp
from host.models.spiral import spiral_loss

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "bench"
MODELS = {"bench_mlp": (bench_mlp, 384, 65), "lenet5": (lenet5, 784, 10), "mnist-mlp": (mnist_mlp, 784, 10)}


def make_bench(model: str, batch: int, out_dir: Path = OUT) -> Path:
    fn, in_features, classes = MODELS[model]
    x, y = torch.rand(batch, in_features), torch.randint(0, classes, (batch,))
    ir = export(fn(seed=0), spiral_loss, x, y).ir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model}_b{batch}.json"
    path.write_text(json.dumps(ir, allow_nan=False))
    return path


if __name__ == "__main__":
    print(make_bench(sys.argv[1], int(sys.argv[2])))
