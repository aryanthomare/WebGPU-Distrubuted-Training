"""Write fixtures/ir/spiral_mlp/ and fixtures/ir/mnist_mlp/: graphs, inputs and M3's expected results that M4/M5
are tested against.

Run from the repo root: python -m scripts.make_fixtures
With --matmul-inputs bfloat16: fixtures/ir/spiral_mlp_bf16/ and gpt_tiny_adamw_bf16/ only, M3's results for a device that
rounds matmul inputs to bfloat16 (spec/protocol.md, hello.matmul_inputs), from the same graph and inputs.
"""
import json
import sys
from pathlib import Path

import torch

from host.encoding import encode_tensor_set
from host.exporter import export
from host.interp import run_chunk
from host.models.bench import bench_mlp
from host.models.cnn import cnn_zoo, mnist_cnn
from host.models.gpt import gpt, lm_loss, transformer_zoo
from host.models.mnist import mnist_mlp
from host.models.op_cases import GPU_FAMILIES, family_model
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp
from host.models.zoo import image_zoo, ops_zoo, sequence_zoo

LR = 0.1
OUT = Path(__file__).resolve().parents[1] / "fixtures" / "ir" / "spiral_mlp"
MNIST_OUT = OUT.parent / "mnist_mlp"
MNIST_CNN_OUT = OUT.parent / "mnist_cnn"
ZOO_OUT = OUT.parent / "cnn_zoo"
BENCH_OUT = OUT.parent / "bench_mlp"
TINY_GPT = dict(vocab=65, block=16, layers=2, heads=2, width=32)
ADAMW = {"name": "adamw", "beta1": 0.9, "beta2": 0.99, "eps": 1e-8, "weight_decay": 0.1}
MUON = {**ADAMW, "name": "muon", "momentum": 0.95, "ns_steps": 5, "muon_weight_decay": 0.1}
# name -> (model, optimizer, lr): token models, batch 4, 16 tokens per row
TOKEN_FIXTURES = {"gpt_tiny": (lambda: gpt(**TINY_GPT), None, 0.1), "gpt_tiny_adamw": (lambda: gpt(**TINY_GPT), ADAMW, 1e-3),
                  "gpt_tiny_muon": (lambda: gpt(**TINY_GPT), MUON, 1e-3), "transformer_zoo": (transformer_zoo, None, 0.1),
                  "gpt_tiny_dropout": (lambda: gpt(**TINY_GPT, dropout=0.2), ADAMW, 1e-3)}
DROPOUT_SEED = -123456789  # negative: the device must use its int32 bits as an unsigned word (spec/ir.md)


def make_spiral_fixtures(out_dir: Path, matmul_inputs: str = "float32") -> None:
    torch.set_num_threads(1)  # fewer sources of run-to-run float differences in the computed results
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y = make_spiral()
    res = export(spiral_mlp(seed=0), spiral_loss, x[:8], y[:8])
    probe = {"x": x[:8], "y": y[:8]}
    chunk = {"x": x[8:48], "y": y[8:48]}
    m = {"matmul_inputs": matmul_inputs}
    after_probe, probe_losses = run_chunk(res.ir, res.weights, probe, {"lr": LR}, **m)
    after_chunk, chunk_losses = run_chunk(res.ir, after_probe, chunk, {"lr": LR}, **m)
    epoch = {"x": x[:896], "y": y[:896]}  # 112 steps of B=8 (900 is not a multiple of 8)
    after_epoch, epoch_losses = run_chunk(res.ir, res.weights, epoch, {"lr": LR}, **m)

    files = {
        "graph.json": (json.dumps(res.ir, indent=1, allow_nan=False) + "\n").encode(),
        "weights.wgts": encode_tensor_set(res.weights),
        "weights.shuffled.wgts": encode_tensor_set(res.weights, shuffle=True),  # the byte-shuffled form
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


def _tokens(g: torch.Generator, rows: int, block: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randint(0, 65, (rows, block), generator=g), torch.randint(0, 65, (rows, block), generator=g)


def _rows(*shape: int, classes: int = 10):
    """Seeded random inputs of `shape` with a class each."""
    return lambda g, rows: (torch.randn(rows, *shape, generator=g), torch.randint(0, classes, (rows,), generator=g))


# Models from host/models/zoo.py: (model, optimizer, lr, data); tokens go with lm_loss, rows with a class each with spiral_loss
LAYER_FIXTURES = {"ops_zoo": (ops_zoo, None, 0.1, _rows(16)), "image_zoo": (image_zoo, None, 0.01, _rows(64)),
                  "sequence_zoo": (sequence_zoo, None, 0.1, _tokens),
                  # one model per family of host/models/op_cases.py
                  **{f"ops_{f}": (lambda f=f: family_model(f), None, 0.01, _rows(16)) for f in GPU_FAMILIES}}


def make_token_fixtures(out_dir: Path, model_fn, optimizer: dict | None, lr: float, batch: int = 4, data=_tokens, loss=lm_loss,
                        matmul_inputs: str = "float32") -> None:
    """A model on seeded random data (`data(generator, rows)`; tokens for a transformer by default): a one-batch probe, then a five-batch chunk in the same round (optimizer
    state carries from the probe into the chunk). Model buffers the graph reads go in consts.wgts."""
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    b = batch
    x, y = data(g, 6 * b)
    res = export(model_fn(), loss, x[:b], y[:b], optimizer=optimizer)
    probe, chunk, state = {"x": x[:b], "y": y[:b]}, {"x": x[b:], "y": y[b:]}, {}
    seeded = any(i["role"] == "hyper" and i["hyper_name"] == "seed" for i in res.ir["inputs"])
    hyper = {"lr": lr, **({"seed": DROPOUT_SEED} if seeded else {})}
    after_probe, probe_losses = run_chunk(res.ir, {**res.weights, **res.consts}, probe, hyper, state=state,
                                          matmul_inputs=matmul_inputs)
    after_chunk, chunk_losses = run_chunk(res.ir, {**after_probe, **res.consts}, chunk, hyper, state=state,
                                          matmul_inputs=matmul_inputs)
    files = {
        "graph.json": (json.dumps(res.ir, indent=1, allow_nan=False) + "\n").encode(),
        "weights.wgts": encode_tensor_set(res.weights),
        "consts.wgts": encode_tensor_set(res.consts),
        "probe.wgts": encode_tensor_set(probe),
        "chunk.wgts": encode_tensor_set(chunk),
        "after_probe.wgts": encode_tensor_set(after_probe),
        "after_chunk.wgts": encode_tensor_set(after_chunk),
        "expected.json": (json.dumps({**hyper, "probe_loss": probe_losses[0], "chunk_losses": chunk_losses},
                                     indent=1, allow_nan=False) + "\n").encode(),
    }
    for name, data in files.items():
        (out_dir / name).write_bytes(data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--matmul-inputs", "bfloat16"]:
        make_spiral_fixtures(OUT.parent / "spiral_mlp_bf16", "bfloat16")
        model_fn, optimizer, lr = TOKEN_FIXTURES["gpt_tiny_adamw"]
        make_token_fixtures(OUT.parent / "gpt_tiny_adamw_bf16", model_fn, optimizer, lr, matmul_inputs="bfloat16")
        print("wrote spiral_mlp_bf16 and gpt_tiny_adamw_bf16")
        sys.exit()
    make_spiral_fixtures(OUT)
    make_mnist_fixtures(MNIST_OUT)
    make_mnist_fixtures(MNIST_CNN_OUT, mnist_cnn)
    make_mnist_fixtures(ZOO_OUT, cnn_zoo)
    # the benchmark model, small (24 wide, 96 hidden): the same ops as full size
    make_mnist_fixtures(BENCH_OUT, lambda seed: bench_mlp(seed, width=24, hidden=96), in_features=24, classes=65, batch=64)
    for name, (model_fn, optimizer, lr) in TOKEN_FIXTURES.items():
        make_token_fixtures(OUT.parent / name, model_fn, optimizer, lr)
    for name, (model_fn, optimizer, lr, data) in LAYER_FIXTURES.items():
        make_token_fixtures(OUT.parent / name, model_fn, optimizer, lr, data=data, loss=lm_loss if data is _tokens else spiral_loss)
    print(f"wrote {OUT}, {MNIST_OUT}, {MNIST_CNN_OUT} and {ZOO_OUT}")
