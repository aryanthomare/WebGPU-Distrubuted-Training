"""Graph format version 3: `const` inputs (model buffers) and `state` inputs/outputs (optimizer state)."""
import copy
import json
from pathlib import Path

import pytest
import torch

from host.encoding import decode_tensor_set
from host.interp import IRError, InputError, run_chunk, run_step, validate_ir

F2 = {"dtype": "float32", "shape": [2]}


def graph() -> dict:
    """m2 = m + w * c;  w2 = w - lr * m2;  loss = sum(w2).  (x is a batch input only so chunks have rows.)"""
    def node(name, op, *args, shape=(2,)):
        return {"name": name, "op": op, "args": list(args), "kwargs": {}, "out": {"dtype": "float32", "shape": list(shape)}}
    r = lambda n: {"ref": n}  # noqa: E731
    nodes = [node("mul", "aten.mul.Tensor", r("w_1"), r("c_1")),
             node("add", "aten.add.Tensor", r("m_1"), r("mul")),
             node("mul_1", "aten.mul.Tensor", r("add"), r("lr_1")),
             node("sub", "aten.sub.Tensor", r("w_1"), r("mul_1")),
             node("sum", "aten.sum.dim_IntList", r("sub"), [0], shape=())]
    return {"format": "wgdt-ir", "version": 3, "torch_version": torch.__version__.split("+")[0], "batch_size": 1,
            "inputs": [{"name": "w_1", "role": "param", "state_dict": "w", **F2},
                       {"name": "c_1", "role": "const", "state_dict": "c", **F2},
                       {"name": "m_1", "role": "state", "state_name": "opt.m", **F2},
                       {"name": "x_1", "role": "batch", "batch_name": "x", "dtype": "float32", "shape": [1, 2]},
                       {"name": "lr_1", "role": "hyper", "hyper_name": "lr", "dtype": "float32", "shape": []}],
            "nodes": nodes,
            "outputs": [{"ref": "sub", "role": "param", "replaces": "w_1"},
                        {"ref": "add", "role": "state", "replaces": "m_1"},
                        {"ref": "sum", "role": "loss"}],
            "ops": sorted({n["op"] for n in nodes})}


W = {"w": torch.tensor([1.0, 2.0]), "c": torch.tensor([0.5, 2.0])}
X = lambda steps: {"x": torch.zeros(steps, 2)}  # noqa: E731
LR = {"lr": 0.1}


def problems(ir) -> str:
    with pytest.raises(IRError) as e:
        validate_ir(ir)
    return "; ".join(e.value.problems)


def test_v3_roles_validate():
    validate_ir(graph())


def test_const_and_state_refused_in_version_2():
    ir = graph() | {"version": 2}
    msg = problems(ir)
    assert "role 'const'" in msg and "role 'state'" in msg and "version 3" in msg


def test_state_output_must_replace_a_state_input():
    ir = graph()
    ir["outputs"] = [o for o in ir["outputs"] if o["role"] != "state"]
    assert "state m_1: expected exactly one state output" in problems(ir)
    ir = graph()
    ir["outputs"][1]["ref"] = "sum"  # a scalar can't replace a [2] state
    assert "differs from the state it replaces" in problems(ir)
    ir = graph()
    ir["inputs"][1]["state_dict"] = "w"  # a const may not share a weights name with a param
    assert "duplicate state_dict 'w'" in problems(ir)


def test_state_starts_at_zero_and_carries_across_steps():
    state = {}
    w, losses = run_chunk(graph(), W, X(2), LR, state=state)
    assert torch.allclose(w["w"], torch.tensor([0.8525, 0.88]))
    assert losses == pytest.approx([2.55, 1.7325])
    assert torch.allclose(state["opt.m"], torch.tensor([0.975, 7.2]))
    # the same dict continues: one more step from where the two left off
    w3, _ = run_chunk(graph(), {**w, "c": W["c"]}, X(1), LR, state=state)
    whole, _ = run_chunk(graph(), W, X(3), LR)
    assert torch.allclose(w3["w"], whole["w"])
    # no dict: a fresh start every call
    again, _ = run_chunk(graph(), W, X(2), LR)
    assert torch.equal(again["w"], w["w"])


def test_run_step_takes_state_too():
    state = {"opt.m": torch.tensor([1.0, 1.0])}
    new, loss = run_step(graph(), W, {"x": torch.zeros(1, 2)}, LR, state=state)
    assert torch.allclose(state["opt.m"], torch.tensor([1.5, 5.0]))
    assert torch.allclose(new["w"], torch.tensor([0.85, 1.5]))


def test_const_is_required_and_not_returned():
    with pytest.raises(InputError, match="missing \\['c'\\]"):
        run_chunk(graph(), {"w": W["w"]}, X(1), LR)
    w, _ = run_chunk(graph(), W, X(1), LR)
    assert list(w) == ["w"]


def test_state_of_the_wrong_shape_is_refused():
    with pytest.raises(InputError, match="state 'opt.m'"):
        run_chunk(graph(), W, X(1), LR, state={"opt.m": torch.zeros(3)})


def test_version_2_graphs_still_run():
    fix = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"
    ir = json.loads((fix / "graph.json").read_text())
    assert ir["version"] == 2
    probe = decode_tensor_set((fix / "probe.wgts").read_bytes())
    _, losses = run_chunk(copy.deepcopy(ir), decode_tensor_set((fix / "weights.wgts").read_bytes()), probe, {"lr": 0.1})
    assert losses == pytest.approx([json.loads((fix / "expected.json").read_text())["probe_loss"]])
