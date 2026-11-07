"""Trace one full training step (forward, loss, backward, SGD update) into one flat ATen graph."""
from collections.abc import Callable

import torch
import torch.nn as nn
from torch._decomp import core_aten_decompositions
from torch.func import functional_call, grad_and_value
from torch.fx.experimental.proxy_tensor import make_fx


def trace_step(model: nn.Module, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
               example_x: torch.Tensor, example_y: torch.Tensor, *, tracing_mode: str = "fake") -> torch.fx.GraphModule:
    def step(params, x, y, lr):
        def loss_of(p):
            return loss_fn(functional_call(model, p, (x,)), y)

        grads, loss = grad_and_value(loss_of)(params)
        return {k: params[k] - lr * grads[k] for k in params}, loss

    params = {name: p.detach() for name, p in model.named_parameters()}
    lr = torch.tensor(0.1, dtype=torch.float32)
    return make_fx(step, decomposition_table=core_aten_decompositions(), tracing_mode=tracing_mode)(
        params, example_x, example_y, lr)
