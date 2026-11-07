"""Write fixtures/kernels/spiral_probe/env.wgts: every input and node output of one spiral probe step, recorded by M3.

Each graph node becomes an M4 kernel test case with real inputs and its real expected output.
Run from the repo root: python -m scripts.make_kernel_cases
"""
import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set, encode_tensor_set
from host.interp import run_step

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures" / "ir" / "spiral_mlp"
OUT = ROOT / "fixtures" / "kernels" / "spiral_probe"


def make_kernel_cases(out_dir: Path) -> None:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    ir = json.loads((FIX / "graph.json").read_text())
    lr = json.loads((FIX / "expected.json").read_text())["lr"]
    weights = decode_tensor_set((FIX / "weights.wgts").read_bytes())
    probe = decode_tensor_set((FIX / "probe.wgts").read_bytes())
    record: dict[str, torch.Tensor] = {}
    run_step(ir, weights, probe, {"lr": lr}, record=record)
    (out_dir / "env.wgts").write_bytes(encode_tensor_set(record))


if __name__ == "__main__":
    make_kernel_cases(OUT)
    print(f"wrote {OUT / 'env.wgts'}")
