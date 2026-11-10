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
from host.models.cnn import cnn_zoo, mnist_cnn
from host.models.mnist import mnist_mlp
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

LR = 0.1
OUT = Path(__file__).resolve().parents[1] / "fixtures" / "ir" / "spiral_mlp"
MNIST_OUT = OUT.parent / "mnist_mlp"
MNIST_CNN_OUT = OUT.parent / "mnist_cnn"
ZOO_OUT = OUT.parent / "cnn_zoo"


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


def make_mnist_fixtures(out_dir: Path, model_fn=mnist_mlp) -> None:
    """The mnist-mlp graph at full size (784x128 weights, ReLU) on seeded random images, so no download is needed."""
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(48, 784, generator=g), torch.randint(0, 10, (48,), generator=g)
    res = export(model_fn(seed=0), spiral_loss, x[:8], y[:8])
    probe, chunk = {"x": x[:8], "y": y[:8]}, {"x": x[8:], "y": y[8:]}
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
    print(f"wrote {OUT}, {MNIST_OUT}, {MNIST_CNN_OUT} and {ZOO_OUT}")
