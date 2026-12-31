"""M3 for bfloat16 devices (spec/protocol.md, hello.matmul_inputs): the inputs of every mm, addmm (not its bias) and bmm
rounded to bfloat16, products summed in float32."""
import json
from pathlib import Path

import torch

from host.encoding import decode_tensor_set
from host.interp import run_chunk, run_step

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir"
TIE = 1 + 2 ** -10  # below bfloat16's precision (8 bits): rounds to 1.0


def matmul_graph(op: str, shapes: dict[str, list[int]], out: list[int]) -> dict:
    """One matmul over consts a, b (and bias c), loss = its sum. `shapes` in argument order."""
    names = list(shapes)
    nodes = [{"name": "mat", "op": op, "args": [{"ref": f"{n}_1"} for n in names], "kwargs": {},
              "out": {"dtype": "float32", "shape": out}},
             {"name": "sum", "op": "aten.sum.default", "args": [{"ref": "mat"}], "kwargs": {},
              "out": {"dtype": "float32", "shape": []}}]
    return {"format": "wgdt-ir", "version": 3, "torch_version": torch.__version__.split("+")[0], "batch_size": 1,
            "inputs": [*({"name": f"{n}_1", "role": "const", "state_dict": n, "dtype": "float32", "shape": s}
                         for n, s in shapes.items()),
                       {"name": "x_1", "role": "batch", "batch_name": "x", "dtype": "float32", "shape": [1, 1]}],
            "nodes": nodes, "outputs": [{"ref": "sum", "role": "loss"}], "ops": sorted({n["op"] for n in nodes})}


def product(op, shapes, out, weights, matmul_inputs="float32"):
    record = {}
    run_step(matmul_graph(op, shapes, out), weights, {"x": torch.zeros(1, 1)}, {}, record=record,
             **({} if matmul_inputs is None else {"matmul_inputs": matmul_inputs}))
    return record["mat"]


def test_mm_bfloat16_rounds_both_inputs():
    w = {"a": torch.tensor([[TIE]]), "b": torch.tensor([[3.0]])}
    assert product("aten.mm.default", {"a": [1, 1], "b": [1, 1]}, [1, 1], w).item() == 3 * TIE
    assert product("aten.mm.default", {"a": [1, 1], "b": [1, 1]}, [1, 1], w, "bfloat16").item() == 3.0
    w = {"a": torch.tensor([[3.0]]), "b": torch.tensor([[TIE]])}
    assert product("aten.mm.default", {"a": [1, 1], "b": [1, 1]}, [1, 1], w, "bfloat16").item() == 3.0


def test_addmm_bias_is_not_rounded():
    w = {"c": torch.tensor([TIE]), "a": torch.tensor([[TIE]]), "b": torch.tensor([[2.0]])}
    got = product("aten.addmm.default", {"c": [1], "a": [1, 1], "b": [1, 1]}, [1, 1], w, "bfloat16")
    assert got.item() == TIE + 2.0


def test_bmm_rounds():
    w = {"a": torch.full((2, 1, 1), TIE), "b": torch.full((2, 1, 1), 4.0)}
    got = product("aten.bmm.default", {"a": [2, 1, 1], "b": [2, 1, 1]}, [2, 1, 1], w, "bfloat16")
    assert torch.equal(got, torch.full((2, 1, 1), 4.0))


def test_long_k_equals_rounded_inputs_in_float32():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 512, generator=g), torch.randn(512, 7, generator=g)
    got = product("aten.mm.default", {"a": [5, 512], "b": [512, 7]}, [5, 7], {"a": a, "b": b}, "bfloat16")
    assert torch.equal(got, a.bfloat16().float() @ b.bfloat16().float())


def test_default_is_float32_unchanged():
    ir = json.loads((FIX / "spiral_mlp" / "graph.json").read_text())
    sets = {n: decode_tensor_set((FIX / "spiral_mlp" / f"{n}.wgts").read_bytes()) for n in ("weights", "chunk")}
    plain, plain_losses = run_chunk(ir, sets["weights"], sets["chunk"], {"lr": 0.1})
    named, named_losses = run_chunk(ir, sets["weights"], sets["chunk"], {"lr": 0.1}, matmul_inputs="float32")
    bf16, bf16_losses = run_chunk(ir, sets["weights"], sets["chunk"], {"lr": 0.1}, matmul_inputs="bfloat16")
    assert plain_losses == named_losses and all(torch.equal(plain[k], named[k]) for k in plain)
    assert plain_losses != bf16_losses  # the spiral MLP has matmuls, so rounding shows


def test_bfloat16_fixtures_match_m3():
    """fixtures/ir/<name>_bf16/ (scripts.make_fixtures --matmul-inputs bfloat16): the same graph and inputs as the float32
    fixture, M3's results with bfloat16 matmul inputs."""
    for name in ("spiral_mlp", "gpt_tiny_adamw"):
        d = FIX / f"{name}_bf16"
        assert (d / "graph.json").read_text() == (FIX / name / "graph.json").read_text()
        expected = json.loads((d / "expected.json").read_text())
        ir = json.loads((d / "graph.json").read_text())
        load = lambda n: decode_tensor_set((d / f"{n}.wgts").read_bytes())  # noqa: E731
        weights = {**load("weights"), **(load("consts") if (d / "consts.wgts").exists() else {})}
        hyper = {k: v for k, v in expected.items() if k in ("lr", "seed")}
        state = {}
        _, (probe_loss,) = run_chunk(ir, weights, load("probe"), hyper, state=state, matmul_inputs="bfloat16")
        assert probe_loss == expected["probe_loss"]
