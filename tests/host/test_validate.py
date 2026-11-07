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
    (_set(["version"], 2), "version"),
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
    ir["version"] = 2
    with pytest.raises(IRError) as err:
        validate_ir(ir)
    assert len(err.value.problems) == 2
