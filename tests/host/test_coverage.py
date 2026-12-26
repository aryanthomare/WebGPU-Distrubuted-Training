"""How much of PyTorch trains on a device: each case must export, get a kernel for every node (device/coverage.js, no GPU),
and match one step of ordinary PyTorch on M3."""
import pytest
import torch
import torch.nn as nn

pytest.importorskip("torchvision")

from coverage_cases import CASES  # noqa: E402
from eager import NODE, device_problems, eager_update  # noqa: E402

from host.exporter import ExportError, export  # noqa: E402
from host.interp import run_step, validate_ir  # noqa: E402

# cases that can't train yet: a case that starts working fails its test until it is taken out of here
UNSUPPORTED = {
    # BatchNorm
    "resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0", "mnasnet1_0",
    "regnet_y_400mf", "BatchNorm1d",
    # constants made inside a model, indexing
    "swin_t", "graph network", "reflection pad",
    # image layers
    "alexnet", "vgg11", "vgg11_bn", "squeezenet1_1", "googlenet", "densenet121", "UNet transposed", "UNet nearest", "UNet bilinear",
    "InstanceNorm", "adaptive pool 7 to 3", "Conv1d",
    # sequence models and dropout
    "encoder post-norm", "encoder pre-norm", "RNN", "LSTM", "GRU", "padded embedding", "convnext_tiny",
    # parked (docs/future.md)
    "Conv3d", "topk mixture", "noise layer", "cumsum", "FFT",
}


def without_random_layers(model: nn.Module) -> nn.Module:
    """Dropout and stochastic depth off (their masks differ from eager PyTorch's by design)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout) or type(m).__name__ == "StochasticDepth":
            m.p = 0.0
        if isinstance(m, (nn.MultiheadAttention, nn.RNNBase)):
            m.dropout = 0.0
    return model


def build(case) -> nn.Module:
    torch.manual_seed(0)
    return case.model().train()


def test_the_survey_has_62_cases():
    assert len(CASES) == 62 and UNSUPPORTED <= set(CASES)


@pytest.mark.skipif(NODE is None, reason="needs Node")
@pytest.mark.parametrize("name", CASES)
def test_case(name):
    torch.set_num_threads(1)
    case, problems = CASES[name], []
    try:
        ir = export(build(case), case.loss, case.x, case.y).ir
        validate_ir(ir)
        problems = device_problems(ir)
    except ExportError as e:
        problems = [str(e)]
    if name in UNSUPPORTED:
        assert problems, f"{name} is supported now: take it out of UNSUPPORTED"
        return
    assert not problems
    if case.check is None:
        return
    res = export(without_random_layers(build(case)), case.loss, case.x, case.y)
    got, loss = run_step(res.ir, {**res.weights, **res.consts}, {"x": case.x, "y": case.y}, {"lr": 0.1})
    model = without_random_layers(build(case))
    start = {k: p.detach().clone() for k, p in model.named_parameters()}
    want, want_loss = eager_update(model, case.loss, case.x, case.y, 0.1)
    assert abs(loss.item() - want_loss) < (1e-5 if case.check == "update" else 1e-3)
    if case.check == "update":  # deep networks amplify float noise, so theirs is not compared (the design, "Known limits")
        for k in want:
            size = float((want[k] - start[k]).norm())
            assert float((got[k] - want[k]).norm()) <= 1e-4 * size + 1e-6, k
