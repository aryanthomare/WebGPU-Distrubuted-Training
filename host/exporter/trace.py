"""Trace one full training step (forward, loss, backward, optimizer update) into one flat ATen graph."""
import itertools
import math
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_map_only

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
    consts: dict[str, torch.Tensor]  # buffer name (const.<n>: made by the model) -> value, in placeholder order
    state: list[str]    # optimizer state names, in placeholder order (and in output order)
    hypers: list[str]   # hyper names, in placeholder order: lr, plus seed when the model draws dropout masks
    stats: list[str]    # the params that are BatchNorm's running mean and variance (the last ones)


def _attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """F.scaled_dot_product_attention as plain ops (the equivalent given in its documentation). The built-in traces to
    a fused CPU-only op whose backward can't run on a device."""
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
    return F.dropout(torch.softmax(query @ key.transpose(-2, -1) * scale + bias, dim=-1), dropout_p) @ value


class _SeedNeeded(Exception):
    """The model asks for a dropout mask, and the graph being traced has no seed."""


@contextmanager
def _dropout_masks(seed: torch.Tensor | None, step: torch.Tensor | None, traced: list):
    """While tracing, F.dropout(x) becomes x * dropout_mask(seed, step, ...), one stream per call in forward order
    (spec/ir.md, op wgdt.dropout_mask.default); so do other Bernoulli draws, in rewrites.py. Those run below functorch's
    transforms, so they read the seed and step as the tracer sees them (`traced`)."""
    original = F.dropout
    streams = itertools.count()

    def draw(seed, step, shape, p, t):
        if seed is None:
            raise _SeedNeeded
        return torch.ops.wgdt.dropout_mask.default(seed, step, list(shape), float(p), next(streams), t, masks.scale_of(t))

    def dropout(x, p=0.5, training=True, inplace=False):
        if not training or p == 0:
            return x
        try:
            t = masks.threshold(p)
        except ValueError as e:
            raise UnsupportedModel(str(e)) from None
        if x.numel() >= 2**32:
            raise UnsupportedModel(f"dropout on a tensor of {x.numel()} elements (the limit is 2^32)")
        return x * draw(seed, step, x.shape, p, t)

    F.dropout, rewrites.draw_mask = dropout, lambda *a: draw(*traced, *a)
    try:
        yield
    finally:
        F.dropout, rewrites.draw_mask = original, None


def _running_stats(model: nn.Module) -> list[str]:
    """The running mean and variance of every BatchNorm layer that updates them in a training step."""
    names = []
    for prefix, m in model.named_modules():
        if not (isinstance(m, nn.modules.batchnorm._NormBase) and m.training and m.track_running_stats) or m.running_mean is None:
            continue
        if not isinstance(m, nn.modules.batchnorm._BatchNorm):
            raise UnsupportedModel(f"{prefix}: {type(m).__name__} with track_running_stats=True is not supported")
        if m.momentum is None:
            raise UnsupportedModel(f"{prefix}: BatchNorm with momentum=None (a cumulative average) is not supported")
        names += [f"{prefix}.{k}" if prefix else k for k in ("running_mean", "running_var")]
    return names


@contextmanager
def _prepared(model: nn.Module):
    """While tracing: BatchNorm's num_batches_tracked, which it would count up in place, is hidden (only momentum=None
    reads it), and a forward pass that replaces a buffer is refused (the new value would be lost). Afterwards the model has
    its own tensors back: functional_call leaves its stand-ins in a layer that is registered under two names."""
    layers = [(m, dict(m._parameters), dict(m._buffers)) for m in model.modules()]
    before = {}

    def note(*_):
        before.update({(prefix, k): b for prefix, m in model.named_modules() for k, b in m._buffers.items() if b is not None})

    def check(*_):
        for (prefix, k), b in before.items():
            if model.get_submodule(prefix)._buffers.get(k) is not b:
                raise UnsupportedModel(f"{prefix}{'.' if prefix else ''}{k}: a buffer replaced in the forward pass is not supported")

    hooks = [model.register_forward_pre_hook(note), model.register_forward_hook(check)]
    for m, _, _ in layers:
        if isinstance(m, nn.modules.batchnorm._NormBase):
            m._buffers["num_batches_tracked"] = None
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        for m, params, buffers in layers:
            m._parameters.update(params)
            m._buffers.update(buffers)


@contextmanager
def _batch_norms(stats: dict[str, torch.Tensor]):
    """While tracing, a training F.batch_norm normalises with the batch's statistics and its new running ones are
    collected in the yielded dict instead of being written in place. A layer called twice updates them twice."""
    original, latest = F.batch_norm, dict(stats)
    names = {id(t): name for name, t in stats.items()}

    def batch_norm(x, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
        n = x.numel() // x.shape[1]
        if training and n < 2:
            raise UnsupportedModel("batch norm in training needs more than one value per channel (a batch of at least 2)")
        if not training or running_mean is None:
            return original(x, running_mean, running_var, weight, bias, training, momentum, eps)
        if id(running_mean) not in names:
            raise UnsupportedModel("F.batch_norm in training mode with statistics that are not a BatchNorm layer's own")
        y, mean, scale = torch.native_batch_norm(x, weight, bias, None, None, True, momentum, eps)
        variance = (1 / (scale * scale) - eps) * (n / (n - 1))  # the running variance is the unbiased one
        key = names[id(running_mean)]
        for k, batch in ((key, mean), (key.removesuffix("mean") + "var", variance)):
            latest[k] = (1 - momentum) * latest[k] + momentum * batch
        return y

    F.batch_norm = batch_norm
    try:
        yield latest
    finally:
        F.batch_norm = original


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

    for name, p in model.named_parameters():
        if not p.requires_grad:  # it would be trained: every parameter is a `param` of the graph
            raise UnsupportedModel(f"{name}: a frozen parameter (requires_grad=False) is not supported")
    stats = _running_stats(model)
    args = (model, loss_fn, example_x, example_y, tracing_mode, kind, o, functionalize, stats)
    with _prepared(model), torch.backends.mkldnn.flags(enabled=False):  # MKL-DNN's LSTM is one CPU-only op
        try:
            return _trace(*args, dropout=False)
        except _SeedNeeded:
            return _trace(*args, dropout=True)


def _constants_to_inputs(gm: torch.fx.GraphModule, consts: dict[str, torch.Tensor], at: int, own: dict[int, str]) -> None:
    """Tensors the model made itself (get_attr nodes) become inputs after the first `at`, and entries `const.<n>` of
    `consts`. Equal ones become one input. `own`: id -> name of the tensors that training changes, which can't be constants."""
    after = [n for n in gm.graph.nodes if n.op == "placeholder"][at]
    known, names = {}, (name for name in (f"const.{n}" for n in itertools.count()) if name not in consts)
    for node in [n for n in gm.graph.nodes if n.op == "get_attr"]:
        value = getattr(gm, node.target)
        if not isinstance(value, torch.Tensor) or isinstance(value, FakeTensor):
            raise UnsupportedModel(f"{node.target}: a value made in the model whose numbers the exporter can't read")
        if id(value) in own:
            raise UnsupportedModel(f"{own[id(value)]}: read by reference (through a list, or by the loss), so it would never "
                                   "change there; read it as an attribute of its layer in the model's forward pass")
        value = value.detach().contiguous()
        key = (value.dtype, value.shape, value.reshape(-1).numpy().tobytes())
        if key not in known:
            name = next(names)
            with gm.graph.inserting_before(after):
                known[key] = gm.graph.placeholder(name.replace(".", "_"))
            known[key].meta["val"] = consts[name] = value.clone()
        node.replace_all_uses_with(known[key])
        gm.graph.erase_node(node)


def _trace(model, loss_fn, example_x, example_y, tracing_mode, kind, o, functionalize, stats, dropout) -> Trace:
    own = {id(t): name for name, t in [*model.named_parameters(), *model.named_buffers()] if isinstance(t, nn.Parameter) or name in stats}
    trained = {name: p.detach() for name, p in model.named_parameters()}
    buffers = {name: b.detach() for name, b in model.named_buffers()}
    params = {**trained, **{name: buffers.pop(name) for name in stats}}
    consts = buffers
    by_muon = muon_params(model, {id(p): name for name, p in model.named_parameters()}) if kind == "muon" else set()
    state = {}
    if kind != "sgd":
        state["adamw.t"] = torch.zeros((), dtype=torch.float32)
        for name, p in trained.items():
            if name in by_muon:
                state[f"muon.m.{name}"] = torch.zeros_like(p)
            else:
                state[f"adamw.m.{name}"], state[f"adamw.v.{name}"] = torch.zeros_like(p), torch.zeros_like(p)

    if dropout:  # graph version 4: the seed is a hyper, the step counter a state (spec/ir.md)
        state["dropout.step"] = torch.zeros((), dtype=torch.int32)

    def core(params, consts, state, x, y, lr, seed):
        running = {k: params[k] for k in stats}
        params = {k: params[k] for k in trained}

        def loss_of(p, consts, running, x, y, seed, count):
            with _dropout_masks(seed, count, traced), _batch_norms(running) as latest:
                loss = loss_fn(functional_call(model, {**p, **consts, **running}, (x,)), y)
            # an unused layer's statistics: a copy, as an output is never the input itself
            return loss, {k: t.clone() if t is running[k] else t for k, t in latest.items()}

        if functionalize:  # before autograd too: only after it, a slice assignment's backward gets the wrong strides
            loss_of = torch.func.functionalize(loss_of, remove="mutations_and_views")
        grads, (loss, running) = grad_and_value(loss_of, has_aux=True)(params, consts, running, x, y, seed, state.get("dropout.step"))
        counter = {"dropout.step": state["dropout.step"] + 1} if dropout else {}
        if kind == "sgd":
            return {**{k: params[k] - lr * grads[k] for k in params}, **running}, counter, loss
        new, after = {}, {"adamw.t": state["adamw.t"] + 1, **counter}
        for k, p in params.items():
            if k in by_muon:
                new[k], after[f"muon.m.{k}"] = _muon(p, grads[k], lr, state[f"muon.m.{k}"], o)
            else:
                new[k], after[f"adamw.m.{k}"], after[f"adamw.v.{k}"] = _adamw(
                    p, grads[k], lr, after["adamw.t"], state[f"adamw.m.{k}"], state[f"adamw.v.{k}"], o, decay=p.dim() >= 2)
        return {**new, **running}, {k: after[k] for k in state}, loss  # state outputs in the inputs' order

    fn = torch.func.functionalize(core, remove="mutations_and_views") if functionalize else core
    traced = [None, None]  # the seed and step counter

    def step(params, consts, state, x, y, lr):  # make_fx traces exactly these positional inputs
        return fn(params, consts, state, x, y, lr, None)

    def step_dropout(params, consts, state, x, y, lr, seed):
        traced[:] = seed, state["dropout.step"]
        return fn(params, consts, state, x, y, lr, seed)

    lr = torch.tensor(0.1, dtype=torch.float32)
    hypers = (lr, torch.tensor(0, dtype=torch.int32)) if dropout else (lr,)
    inputs, fake = (params, consts, state, example_x, example_y, *hypers), nullcontext()
    if tracing_mode == "fake":  # make_fx's own fake mode refuses the real tensors a model makes itself
        fake = FakeTensorMode(allow_non_fake_inputs=True)
        inputs = tree_map_only(torch.Tensor, fake.from_tensor, inputs)
    with _plain_attention(), fake:
        gm = make_fx(step_dropout if dropout else step, decomposition_table=rewrites.table(), tracing_mode="real")(*inputs)
    if functionalize:
        gm.graph.eliminate_dead_code()
    _constants_to_inputs(gm, consts, len(params) + len(consts), own)
    return Trace(gm, list(params), consts, list(state), ["lr", "seed"] if dropout else ["lr"], stats)
