import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set
from host.interp import run_step
from scripts.make_kernel_cases import make_kernel_cases

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "fixtures" / "ir" / "spiral_mlp"
ENV = ROOT / "fixtures" / "kernels" / "spiral_probe"


def load(name):
    return decode_tensor_set((FIX / name).read_bytes())


def test_record_has_every_node_and_matches_outputs():
    ir = json.loads((FIX / "graph.json").read_text())
    rec = {}
    new, loss = run_step(ir, load("weights.wgts"), load("probe.wgts"), {"lr": 0.1}, record=rec)
    values = [v for n in ir["nodes"] for v in ([o["name"] for o in n["outs"] if o] if "outs" in n else [n["name"]])]
    assert list(rec) == [i["name"] for i in ir["inputs"]] + values
    assert torch.equal(rec[next(o["ref"] for o in ir["outputs"] if o["role"] == "loss")], loss)


def test_env_fixture_matches_record(tmp_path):
    make_kernel_cases(tmp_path)
    got = decode_tensor_set((tmp_path / "env.wgts").read_bytes())
    want = decode_tensor_set((ENV / "env.wgts").read_bytes())
    assert list(got) == list(want)
    assert all(torch.allclose(got[k].double(), want[k].double(), rtol=0, atol=1e-6) for k in got)


def test_mnist_env_fixture_matches_record(tmp_path):
    make_kernel_cases(tmp_path, ROOT / "fixtures" / "ir" / "mnist_mlp")
    got = decode_tensor_set((tmp_path / "env.wgts").read_bytes())
    want = decode_tensor_set((ROOT / "fixtures" / "kernels" / "mnist_probe" / "env.wgts").read_bytes())
    assert list(got) == list(want)
    assert all(torch.allclose(got[k].double(), want[k].double(), rtol=0, atol=1e-6) for k in got)


def test_mnist_cnn_env_fixture_matches_record(tmp_path):
    make_kernel_cases(tmp_path, ROOT / "fixtures" / "ir" / "mnist_cnn")
    got = decode_tensor_set((tmp_path / "env.wgts").read_bytes())
    want = decode_tensor_set((ROOT / "fixtures" / "kernels" / "mnist_cnn_probe" / "env.wgts").read_bytes())
    assert list(got) == list(want)
    assert all(torch.allclose(got[k].double(), want[k].double(), rtol=1e-5, atol=1e-6) for k in got)  # ARM vs x86


def test_cnn_zoo_env_fixture_matches_record(tmp_path):
    make_kernel_cases(tmp_path, ROOT / "fixtures" / "ir" / "cnn_zoo")
    got = decode_tensor_set((tmp_path / "env.wgts").read_bytes())
    want = decode_tensor_set((ROOT / "fixtures" / "kernels" / "cnn_zoo_probe" / "env.wgts").read_bytes())
    assert list(got) == list(want)
    assert all(torch.allclose(got[k].double(), want[k].double(), rtol=1e-5, atol=1e-6) for k in got)  # ARM vs x86
