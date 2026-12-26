"""Trace one full training step (forward, loss, backward, optimizer update) into one flat ATen graph."""
import math
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value
from torch.fx.experimental.proxy_tensor import make_fx

from host import dropout as masks  # registers torch.ops.wgdt.dropout_mask
from host.exporter import rewrites
from host.exporter.rewrites import UnsupportedModel

ADAMW_DEFAULTS = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.01}
MUON_DEFAULTS = {"momentum": 0.95, "ns_steps": 5, "muon_weight_decay": 0.1}
NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)  # torch.optim.Muon's defaults
NS_EPS = 1e-7


@dataclass
class Trace:
    gm: torch.fx.GraphModule
    params: list[str]   # state_dict names, in placeholder order
    consts: dict[str, torch.Tensor]  # buffer name -> value, in placeholder order
    state: list[str]    # optimizer state names, in placeholder order (and in output order)
    hypers: list[str]   # hyper names, in placeholder order: lr, plus seed when the model has dropout


def _attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """F.scaled_dot_product_attention as plain ops (the equivalent given in its documentation). The built-in traces to
    a fused CPU-only op whose backward can't run on a device."""
    if dropout_p:
        raise UnsupportedModel("scaled_dot_product_attention with dropout is not supported (random ops)")
    if enable_gqa:
        raise UnsupportedModel("scaled_dot_product_attention with enable_gqa is not supported")
    L, S = query.size(-2), key.size(-2)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
    if is_causal:
        blocked = torch.ones(L, S, dtype=torch.bool, device=query.device).tril().logical_not()
        bias = bias.masked_fill(blocked, float("-inf"))
    if attn_mask is not None:
        bias = bias.masked_fill(attn_mask.logical_not(), float("-inf")) if attn_mask.dtype == torch.bool else bias + attn_mask
    return torch.softmax(query @ key.transpose(-2, -1) * scale + bias, dim=-1) @ value


@contextmanager
def _dropout_masks(seed: torch.Tensor, step: torch.Tensor):
    """While tracing, F.dropout(x) becomes x * dropout_mask(seed, step, ...), one stream per call in forward order
    (spec/ir.md, op wgdt.dropout_mask.default)."""
    original = F.dropout
    streams = [0]

    def dropout(x, p=0.5, training=True, inplace=False):
        if not training or p == 0:
            return x
        try:
            t = masks.threshold(p)
        except ValueError as e:
            raise UnsupportedModel(str(e)) from None
        if x.numel() >= 2**32:
            raise UnsupportedModel(f"dropout on a tensor of {x.numel()} elements (the limit is 2^32)")
        stream, streams[0] = streams[0], streams[0] + 1
        return x * torch.ops.wgdt.dropout_mask.default(seed, step, list(x.shape), float(p), stream, t, masks.scale_of(t))

    F.dropout = dropout
    try:
        yield
    finally:
        F.dropout = original


@contextmanager
def _plain_attention():
    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def muon_params(model: nn.Module, names: dict[int, str]) -> set[str]:
    """Muon's share: the 2-D weights of Linear layers that aren't shared with an Embedding (tied output layers)."""
    shared = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    return {names[id(m.weight)] for m in model.modules()
            if isinstance(m, nn.Linear) and id(m.weight) not in shared and id(m.weight) in names}


def _adamw(p, g, lr, t, m, v, o, decay: bool):
    """torch.optim.AdamW's update (no amsgrad): returns (new param, new m, new v). `t` is the new step count."""
    b1, b2 = o["beta1"], o["beta2"]
    if decay:
        p = p * (1 - lr * o["weight_decay"])
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    step = lr / (1 - b1 ** t)
    denom = v.sqrt() / (1 - b2 ** t).sqrt() + o["eps"]
    return p - step * m / denom, m, v


def _muon(p, g, lr, buf, o):
    """torch.optim.Muon's update in float32 (torch runs the iterations in bfloat16), with its `match_rms_adamw`
    learning-rate adjustment so the AdamW learning rate serves both. Returns (new param, new momentum)."""
    mom = o["momentum"]
    buf = buf + (1 - mom) * (g - buf)
    x = g + mom * (buf - g)  # Nesterov
    tall = p.shape[0] > p.shape[1]
    if tall:
        x = x.T
    x = x / (x * x).sum((0, 1)).sqrt().clamp(min=NS_EPS)  # spectral norm at most 1
    a, b, c = NS_COEFFICIENTS
    for _ in range(o["ns_steps"]):  # Newton-Schulz: pushes every singular value towards 1
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if tall:
        x = x.T
    return p * (1 - lr * o["muon_weight_decay"]) - lr * (0.2 * math.sqrt(max(p.shape))) * x, buf


def trace_step(model: nn.Module, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
               example_x: torch.Tensor, example_y: torch.Tensor, *, tracing_mode: str = "fake",
               optimizer: dict | None = None, functionalize: bool = False) -> Trace:
    """optimizer: None / {"name": "sgd"}, {"name": "adamw", ...ADAMW_DEFAULTS}, or
    {"name": "muon", ...MUON_DEFAULTS, ...ADAMW_DEFAULTS} (Muon for `muon_params`, AdamW for the rest).
    functionalize: remove in-place ops and views (models that use them don't trace to a purely functional graph)."""
    o = dict(optimizer or {"name": "sgd"})
    kind = o.pop("name")
    defaults = {"sgd": {}, "adamw": ADAMW_DEFAULTS, "muon": {**ADAMW_DEFAULTS, **MUON_DEFAULTS}}
    if kind not in defaults:
        raise ValueError(f"unknown optimizer {kind!r} (sgd, adamw or muon)")
    if unknown := sorted(set(o) - set(defaults[kind])):
        raise ValueError(f"optimizer {kind}: unknown option(s) {unknown}")
    o = {**defaults[kind], **o}

    params = {name: p.detach() for name, p in model.named_parameters()}
    consts = {name: b.detach() for name, b in model.named_buffers()}
    by_muon = muon_params(model, {id(p): name for name, p in model.named_parameters()}) if kind == "muon" else set()
    dropout = any(isinstance(m, nn.Dropout) and m.p > 0 for m in model.modules())
    state = {}
    if kind != "sgd":
        state["adamw.t"] = torch.zeros((), dtype=torch.float32)
        for name, p in params.items():
            if name in by_muon:
                state[f"muon.m.{name}"] = torch.zeros_like(p)
            else:
                state[f"adamw.m.{name}"], state[f"adamw.v.{name}"] = torch.zeros_like(p), torch.zeros_like(p)

    if dropout:  # graph version 4: the seed is a hyper, the step counter a state (spec/ir.md)
        state["dropout.step"] = torch.zeros((), dtype=torch.int32)

    def core(params, consts, state, x, y, lr, seed):
        def loss_of(p, consts, x, y, seed, count):
            with _dropout_masks(seed, count) if dropout else nullcontext():
                return loss_fn(functional_call(model, {**p, **consts}, (x,)), y)

        if functionalize:  # before autograd too: only after it, a slice assignment's backward gets the wrong strides
            loss_of = torch.func.functionalize(loss_of, remove="mutations_and_views")
        grads, loss = grad_and_value(loss_of)(params, consts, x, y, seed, state.get("dropout.step"))
        counter = {"dropout.step": state["dropout.step"] + 1} if dropout else {}
        if kind == "sgd":
            return {k: params[k] - lr * grads[k] for k in params}, counter, loss
        new, after = {}, {"adamw.t": state["adamw.t"] + 1, **counter}
        for k, p in params.items():
            if k in by_muon:
                new[k], after[f"muon.m.{k}"] = _muon(p, grads[k], lr, state[f"muon.m.{k}"], o)
            else:
                new[k], after[f"adamw.m.{k}"], after[f"adamw.v.{k}"] = _adamw(
                    p, grads[k], lr, after["adamw.t"], state[f"adamw.m.{k}"], state[f"adamw.v.{k}"], o, decay=p.dim() >= 2)
        return new, {k: after[k] for k in state}, loss  # state outputs in the inputs' order

    def step(params, consts, state, x, y, lr):  # make_fx traces exactly these positional inputs
        return core(params, consts, state, x, y, lr, None)

    def step_dropout(params, consts, state, x, y, lr, seed):
        return core(params, consts, state, x, y, lr, seed)

    lr = torch.tensor(0.1, dtype=torch.float32)
    hypers = (lr, torch.tensor(0, dtype=torch.int32)) if dropout else (lr,)
    step = step_dropout if dropout else step
    fn = torch.func.functionalize(step, remove="mutations_and_views") if functionalize else step
    with _plain_attention():
        gm = make_fx(fn, decomposition_table=rewrites.table(), tracing_mode=tracing_mode)(
            params, consts, state, example_x, example_y, *hypers)
    if functionalize:
        gm.graph.eliminate_dead_code()
    return Trace(gm, list(params), consts, list(state), ["lr", "seed"] if dropout else ["lr"])
