"""Write fixtures/kernels/{spiral,mnist}_probe/env.wgts: every input and node output of one probe step, recorded by M3.

Each graph node becomes an M4 kernel test case with real inputs and its real expected output.
Run from the repo root: python -m scripts.make_kernel_cases
"""
import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set, encode_tensor_set
from host.interp import run_step
from scripts.make_fixtures import LAYER_FIXTURES, TOKEN_FIXTURES

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures" / "ir" / "spiral_mlp"
OUT = ROOT / "fixtures" / "kernels" / "spiral_probe"
MNIST_FIX = ROOT / "fixtures" / "ir" / "mnist_mlp"
MNIST_OUT = ROOT / "fixtures" / "kernels" / "mnist_probe"
CNN_FIX = ROOT / "fixtures" / "ir" / "mnist_cnn"
CNN_OUT = ROOT / "fixtures" / "kernels" / "mnist_cnn_probe"
ZOO_FIX = ROOT / "fixtures" / "ir" / "cnn_zoo"
ZOO_OUT = ROOT / "fixtures" / "kernels" / "cnn_zoo_probe"
BENCH_FIX = ROOT / "fixtures" / "ir" / "bench_mlp"
BENCH_OUT = ROOT / "fixtures" / "kernels" / "bench_mlp_probe"


def make_kernel_cases(out_dir: Path, fix: Path = FIX) -> None:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    ir = json.loads((fix / "graph.json").read_text())
    expected = json.loads((fix / "expected.json").read_text())
    lr = expected["lr"]
    weights = decode_tensor_set((fix / "weights.wgts").read_bytes())
    if (fix / "consts.wgts").exists():  # model buffers a version 3 graph reads
        weights |= decode_tensor_set((fix / "consts.wgts").read_bytes())
    probe = decode_tensor_set((fix / "probe.wgts").read_bytes())
    record: dict[str, torch.Tensor] = {}
    run_step(ir, weights, probe, {"lr": lr, **({"seed": expected["seed"]} if "seed" in expected else {})}, record=record)
    (out_dir / "env.wgts").write_bytes(encode_tensor_set(record))


if __name__ == "__main__":
    make_kernel_cases(OUT)
    make_kernel_cases(MNIST_OUT, MNIST_FIX)
    make_kernel_cases(CNN_OUT, CNN_FIX)
    make_kernel_cases(ZOO_OUT, ZOO_FIX)
    make_kernel_cases(BENCH_OUT, BENCH_FIX)
    for name in [*TOKEN_FIXTURES, *LAYER_FIXTURES]:
        make_kernel_cases(ROOT / "fixtures" / "kernels" / f"{name}_probe", ROOT / "fixtures" / "ir" / name)
    print(f"wrote {OUT / 'env.wgts'} and {MNIST_OUT / 'env.wgts'}")
