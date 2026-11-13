import copy
import functools

import pytest

from host.exporter import export
from host.interp import IRError, validate_ir
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp


@functools.cache
def _spiral_ir() -> dict:
    x, y = make_spiral()
    return export(spiral_mlp(), spiral_loss, x[:8], y[:8]).ir


def spiral_ir() -> dict:
    return copy.deepcopy(_spiral_ir())


def test_valid_spiral_passes():
    validate_ir(spiral_ir())


def _set(path, value):
    def f(ir):
        target = ir
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return f


def _dup_name(ir):
    ir["nodes"][0]["name"] = ir["inputs"][0]["name"]


def _ref_later(ir):
    ir["nodes"][0]["args"][0] = {"ref": ir["nodes"][-1]["name"]}


def _drop_op(ir):
    ir["ops"].pop()


def _drop_loss(ir):
    ir["outputs"] = [o for o in ir["outputs"] if o["role"] != "loss"]


def _drop_param_out(ir):
    ir["outputs"].pop(0)


def _bogus_op(ir):
    ir["nodes"][2]["op"] = "aten.bogus.default"
    ir["ops"] = sorted({n["op"] for n in ir["nodes"]})


def _dup_state_dict(ir):
    ir["inputs"][1]["state_dict"] = ir["inputs"][0]["state_dict"]


@pytest.mark.parametrize("mutate, message", [
    (_bogus_op, "unsupported op"),
    (lambda ir: ir["inputs"][0].pop("state_dict"), "state_dict"),
    (_set(["inputs", 0, "role"], "buffer"), "role"),
    (_dup_state_dict, "duplicate state_dict"),
    (_set(["format"], "x"), "format"),
    (_set(["version"], 5), "version"),
    (_dup_name, "duplicate"),
    (_set(["nodes", 0, "args", 0], {"ref": "nope"}), "unknown ref"),
    (_ref_later, "unknown ref"),
    (_set(["nodes", 3, "out", "dtype"], "float64"), "dtype"),
    (_set(["nodes", 3, "out", "shape"], [8, "B"]), "shape"),
    (_drop_op, "ops"),
    (_drop_loss, "loss"),
    (_drop_param_out, "replaces"),
    (_set(["inputs", 4, "shape"], [4, 2]), "batch_size"),
])
def test_rejects(mutate, message):
    ir = spiral_ir()
    mutate(ir)
    with pytest.raises(IRError, match=message):
        validate_ir(ir)


def test_reports_all_problems():
    ir = spiral_ir()
    ir["format"] = "x"
    ir["version"] = 5
    with pytest.raises(IRError) as err:
        validate_ir(ir)
    assert len(err.value.problems) == 2


def _dropout_ir(version=4, op="wgdt.dropout_mask.default") -> dict:
    """A 3-step-capable graph: loss = sum(x * mask * w); the step counter goes up by 1 each step."""
    f32, i32 = "float32", "int32"
    nodes = [
        {"name": "mask", "op": op, "kwargs": {}, "out": {"dtype": f32, "shape": [2, 4]},
         "args": [{"ref": "seed"}, {"ref": "step"}, [2, 4], 0.5, 0, 128, 2.0]},
        {"name": "xm", "op": "aten.mul.Tensor", "args": [{"ref": "x"}, {"ref": "mask"}], "kwargs": {},
         "out": {"dtype": f32, "shape": [2, 4]}},
        {"name": "xw", "op": "aten.mul.Tensor", "args": [{"ref": "xm"}, {"ref": "w"}], "kwargs": {},
         "out": {"dtype": f32, "shape": [2, 4]}},
        {"name": "loss", "op": "aten.sum.default", "args": [{"ref": "xw"}], "kwargs": {}, "out": {"dtype": f32, "shape": []}},
        {"name": "step1", "op": "aten.add.Tensor", "args": [{"ref": "step"}, 1], "kwargs": {}, "out": {"dtype": i32, "shape": []}},
    ]
    return {"format": "wgdt-ir", "version": version, "torch_version": "2.13.0", "batch_size": 2,
            "inputs": [{"name": "w", "role": "param", "state_dict": "w", "dtype": f32, "shape": [4]},
                       {"name": "step", "role": "state", "state_name": "dropout.step", "dtype": i32, "shape": []},
                       {"name": "x", "role": "batch", "batch_name": "x", "dtype": f32, "shape": [2, 4]},
                       {"name": "seed", "role": "hyper", "hyper_name": "seed", "dtype": i32, "shape": []}],
            "nodes": nodes,
            "outputs": [{"ref": "w", "role": "param", "replaces": "w"},
                        {"ref": "step1", "role": "state", "replaces": "step"}, {"ref": "loss", "role": "loss"}],
            "ops": sorted({n["op"] for n in nodes})}


def test_version_4_graph_runs():
    import torch
    from host.dropout import mask
    from host.interp import run_chunk
    ir = _dropout_ir()
    validate_ir(ir)
    w, x = torch.arange(1.0, 5.0), torch.arange(24.0).reshape(6, 4)
    state = {}
    _, losses = run_chunk(ir, {"w": w}, {"x": x}, {"seed": -7}, state=state)
    assert int(state["dropout.step"]) == 3
    want = [float((x[2 * s:2 * s + 2] * mask(-7, s, [2, 4], 0.5, 0) * w).sum()) for s in range(3)]
    assert losses == pytest.approx(want, rel=1e-6)


def test_int32_hyper_needs_version_4():
    with pytest.raises(IRError, match="int32 hyper needs graph version 4"):
        validate_ir(_dropout_ir(version=3))


def test_unknown_namespace_refused():
    with pytest.raises(IRError, match="wgdt.other.default"):
        validate_ir(_dropout_ir(op="wgdt.other.default"))
