"""Ordinary PyTorch as the reference for one exported training step, and whether a device could run it."""
import json
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

from host.exporter import export
from host.interp import run_step, validate_ir

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")


def device_problems(ir: dict) -> list[str]:
    """What keeps the browser runtime from running this graph (device/coverage.js; no GPU)."""
    out = json.loads(subprocess.run([NODE, str(ROOT / "device" / "coverage.js")], input=json.dumps(ir), capture_output=True,
                                    text=True, check=True).stdout)
    return [f"no kernel for {op}" for op in out["missing"]] + out["refused"]


def eager_update(model: nn.Module, loss, x, y, lr: float) -> tuple[dict[str, torch.Tensor], float]:
    """The parameters after one plain SGD step of ordinary PyTorch, and the loss."""
    names, params = zip(*model.named_parameters())
    value = loss(model(x), y)
    model.zero_grad()
    value.backward()  # not autograd.grad, which reentrant checkpointing refuses
    return {n: (p if p.grad is None else p - lr * p.grad).detach() for n, p in zip(names, params)}, value.item()


def assert_step_matches(make, x, y, loss, tol: float = 1e-5) -> dict:
    """Exports make()'s step, runs it on M3 and compares it with eager PyTorch, and checks that a device has a kernel for
    every node; returns the graph."""
    torch.manual_seed(0)
    res = export(make().train(), loss, x, y)
    validate_ir(res.ir)
    if NODE:
        assert not device_problems(res.ir)
    got, got_loss = run_step(res.ir, {**res.weights, **res.consts}, {"x": x, "y": y}, {"lr": 0.1})
    torch.manual_seed(0)
    model = make().train()
    start = {k: p.detach().clone() for k, p in model.named_parameters()}
    want, want_loss = eager_update(model, loss, x, y, 0.1)
    assert abs(got_loss.item() - want_loss) <= 1e-6 * (1 + abs(want_loss))
    for k in want:
        assert float((got[k] - want[k]).norm()) <= tol * float((want[k] - start[k]).norm()) + 1e-6, k
    return res.ir
