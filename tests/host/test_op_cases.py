"""Every case of host/models/op_cases.py: it exports, a device has a kernel for every node, and one step on M3 matches
ordinary PyTorch."""
import pytest
import torch
import torch.nn.functional as F
from eager import NODE, device_problems, eager_update

from host.exporter import ExportError, export
from host.interp import run_step, validate_ir
from host.models.op_cases import FAMILIES, UNSUPPORTED, CaseModel

X, Y = torch.randn(4, 16, generator=torch.Generator().manual_seed(1)), torch.tensor([1, 2, 3, 1])


def build(case):
    torch.manual_seed(0)
    return CaseModel([case]).train()


@pytest.mark.skipif(NODE is None, reason="needs Node")
@pytest.mark.parametrize("family, name", [(f, n) for f, cases in FAMILIES.items() for n in cases])
def test_case(family, name):
    torch.set_num_threads(1)
    case, problems = FAMILIES[family][name], []
    try:
        res = export(build(case), F.cross_entropy, X, Y)
        validate_ir(res.ir)
        problems = device_problems(res.ir)
    except ExportError as e:
        problems = [str(e)]
    if name in UNSUPPORTED:
        assert problems, f"{name} is supported now: take it out of UNSUPPORTED"
        return
    assert not problems
    if family == "noise":  # other numbers than PyTorch's by design: test_noise.py checks their statistics
        return
    got, loss = run_step(res.ir, {**res.weights, **res.consts}, {"x": X, "y": Y}, {"lr": 0.1})
    start = {k: p.detach().clone() for k, p in build(case).named_parameters()}
    want, want_loss = eager_update(build(case), F.cross_entropy, X, Y, 0.1)
    assert abs(loss.item() - want_loss) < 1e-5 * (1 + abs(want_loss))
    for k in want:
        size = float((want[k] - start[k]).norm())
        assert float((got[k] - want[k]).norm()) <= 1e-4 * size + 1e-6, k
