"""Export a benchmark graph for `npm run bench` (device/): fixtures/bench/<model>_b<batch>.json, git-ignored.
The page makes its own random weights and batches, so only the graph is written.

Run from the repo root: python -m scripts.make_bench bench_mlp 16384
A nanoGPT model takes an optional dropout rate: python -m scripts.make_bench nanogpt-baby 12 0.1 (..._b12_d0.1.json)
"""
import json
import sys
from pathlib import Path

import torch

from host.exporter import export
from host.models.bench import bench_mlp
from host.models import MODELS as RUN_MODELS
from host.models.cnn import lenet5, mnist_resnet
from host.models.mnist import mnist_mlp
from host.models.spiral import spiral_loss

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "bench"
MODELS = {"bench_mlp": (bench_mlp, 384, 65), "lenet5": (lenet5, 784, 10), "mnist-mlp": (mnist_mlp, 784, 10),
          "mnist-resnet": (mnist_resnet, 784, 10)}


TOKEN_MODELS = {"nanogpt-baby": 64, "nanogpt-char": 256}  # model -> context length (65 characters)


def make_bench(model: str, batch: int, out_dir: Path = OUT, optimizer: str = "adamw", dropout: float = 0.0) -> Path:
    if model in TOKEN_MODELS:  # a transformer as its LAN config trains it: AdamW in the graph
        fn, loss_fn, _ = RUN_MODELS[model]
        x = torch.randint(0, 65, (batch, TOKEN_MODELS[model]))
        model_ = fn(0, dropout) if dropout else fn(0)
        ir = export(model_, loss_fn, x, x, optimizer={"name": optimizer, "beta2": 0.99, "weight_decay": 0.1}).ir
    else:
        fn, in_features, classes = MODELS[model]
        x, y = torch.rand(batch, in_features), torch.randint(0, classes, (batch,))
        ir = export(fn(seed=0), spiral_loss, x, y).ir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model}_b{batch}{f'_d{dropout}' if dropout else ''}.json"
    path.write_text(json.dumps(ir, allow_nan=False))
    return path


if __name__ == "__main__":
    print(make_bench(sys.argv[1], int(sys.argv[2]), dropout=float(sys.argv[3]) if len(sys.argv) > 3 else 0.0))
