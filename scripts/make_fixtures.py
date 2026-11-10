"""Write fixtures/ir/spiral_mlp/ and fixtures/ir/mnist_mlp/: graphs, inputs and M3's expected results that M4/M5
are tested against.

Run from the repo root: python -m scripts.make_fixtures
"""
import json
from pathlib import Path

import torch

from host.encoding import encode_tensor_set
from host.exporter import export
from host.interp import run_chunk
from host.models.bench import bench_mlp
from host.models.cnn import cnn_zoo, mnist_cnn
from host.models.mnist import mnist_mlp
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

LR = 0.1
OUT = Path(__file__).resolve().parents[1] / "fixtures" / "ir" / "spiral_mlp"
MNIST_OUT = OUT.parent / "mnist_mlp"
MNIST_CNN_OUT = OUT.parent / "mnist_cnn"
ZOO_OUT = OUT.parent / "cnn_zoo"
BENCH_OUT = OUT.parent / "bench_mlp"


def make_spiral_fixtures(out_dir: Path) -> None:
    torch.set_num_threads(1)  # fewer sources of run-to-run float differences in the computed results
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y = make_spiral()
    res = export(spiral_mlp(seed=0), spiral_loss, x[:8], y[:8])
    probe = {"x": x[:8], "y": y[:8]}
    chunk = {"x": x[8:48], "y": y[8:48]}
    after_probe, probe_losses = run_chunk(res.ir, res.weights, probe, {"lr": LR})
    after_chunk, chunk_losses = run_chunk(res.ir, after_probe, chunk, {"lr": LR})
    epoch = {"x": x[:896], "y": y[:896]}  # 112 steps of B=8 (900 is not a multiple of 8)
    after_epoch, epoch_losses = run_chunk(res.ir, res.weights, epoch, {"lr": LR})

    files = {
        "graph.json": (json.dumps(res.ir, indent=1, allow_nan=False) + "\n").encode(),
        "weights.wgts": encode_tensor_set(res.weights),
        "probe.wgts": encode_tensor_set(probe),
        "chunk.wgts": encode_tensor_set(chunk),
        "after_probe.wgts": encode_tensor_set(after_probe),
        "after_chunk.wgts": encode_tensor_set(after_chunk),
        "epoch.wgts": encode_tensor_set(epoch),
        "after_epoch.wgts": encode_tensor_set(after_epoch),
        "expected.json": (json.dumps({"lr": LR, "probe_loss": probe_losses[0], "chunk_losses": chunk_losses,
                                      "epoch_losses": epoch_losses}, indent=1, allow_nan=False) + "\n").encode(),
    }
    for name, data in files.items():
        (out_dir / name).write_bytes(data)


def make_mnist_fixtures(out_dir: Path, model_fn=mnist_mlp, in_features: int = 784, classes: int = 10,
                        batch: int = 8) -> None:
    """A model on seeded random rows (no download): a one-batch probe, then a five-batch chunk. The default is the
    mnist-mlp graph at full size (784x128 weights, ReLU)."""
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    b = batch
    x, y = torch.rand(6 * b, in_features, generator=g), torch.randint(0, classes, (6 * b,), generator=g)
    res = export(model_fn(seed=0), spiral_loss, x[:b], y[:b])
    probe, chunk = {"x": x[:b], "y": y[:b]}, {"x": x[b:], "y": y[b:]}
    after_probe, probe_losses = run_chunk(res.ir, res.weights, probe, {"lr": LR})
    after_chunk, chunk_losses = run_chunk(res.ir, after_probe, chunk, {"lr": LR})
    files = {
        "graph.json": (json.dumps(res.ir, indent=1, allow_nan=False) + "\n").encode(),
        "weights.wgts": encode_tensor_set(res.weights),
        "probe.wgts": encode_tensor_set(probe),
        "chunk.wgts": encode_tensor_set(chunk),
        "after_probe.wgts": encode_tensor_set(after_probe),
        "after_chunk.wgts": encode_tensor_set(after_chunk),
        "expected.json": (json.dumps({"lr": LR, "probe_loss": probe_losses[0], "chunk_losses": chunk_losses},
                                     indent=1, allow_nan=False) + "\n").encode(),
    }
    for name, data in files.items():
        (out_dir / name).write_bytes(data)


if __name__ == "__main__":
    make_spiral_fixtures(OUT)
    make_mnist_fixtures(MNIST_OUT)
    make_mnist_fixtures(MNIST_CNN_OUT, mnist_cnn)
    make_mnist_fixtures(ZOO_OUT, cnn_zoo)
    # the benchmark model, small (24 wide, 96 hidden): the same ops as full size
    make_mnist_fixtures(BENCH_OUT, lambda seed: bench_mlp(seed, width=24, hidden=96), in_features=24, classes=65, batch=64)
    print(f"wrote {OUT}, {MNIST_OUT}, {MNIST_CNN_OUT} and {ZOO_OUT}")
