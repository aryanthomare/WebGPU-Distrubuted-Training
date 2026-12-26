"""Turn a traced training-step GraphModule into an IR dict, per spec/ir.md."""
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from host.exporter.trace import Trace, UnsupportedModel, trace_step

ALLOWED_DTYPES = {torch.float32: "float32", torch.int32: "int32", torch.int64: "int64",
                  torch.bool: "bool", torch.uint8: "uint8"}
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
# device-only kwargs: dropped only when they hold their default
_DEVICE_KWARGS = {
    "device": lambda v: v is None or torch.device(v).type == "cpu",
    "layout": lambda v: v is None or v == torch.strided,
    "pin_memory": lambda v: v is None or v is False,
    "memory_format": lambda v: v is None or v in (torch.preserve_format, torch.contiguous_format),
}
BATCH_NAMES = ("x", "y")
HYPER_NAMES = ("lr",)


class ExportError(Exception):
    pass


@dataclass
class ExportResult:
    ir: dict
    weights: dict[str, torch.Tensor]
    consts: dict[str, torch.Tensor]  # model buffers the graph reads: sent with the weights, never trained
    stats: list[str]  # the weights that are BatchNorm's running mean and variance: updated by the step, not trained


def _int32(v: int, where: str) -> int:
    if not _INT32_MIN <= v <= _INT32_MAX:
        raise ExportError(f"{where}: integer {v} does not fit in int32")
    return v


def _dtype_name(dt: torch.dtype, where: str) -> str:
    if dt not in ALLOWED_DTYPES:
        raise ExportError(f"{where}: dtype {dt} is not allowed")
    return ALLOWED_DTYPES[dt]


def _value(v, where: str):
    if isinstance(v, torch.fx.Node):
        return {"ref": v.name}
    if isinstance(v, (bool, str)) or v is None:  # a string is an op's option, e.g. gelu's approximate="tanh"
        return v
    if isinstance(v, int):
        return _int32(v, where)
    if isinstance(v, float):
        if math.isfinite(v):
            return v
        return {"float": "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")}
    if isinstance(v, (list, tuple)):
        return [_value(x, where) for x in v]
    if isinstance(v, torch.dtype):
        return {"dtype": _dtype_name(v, where)}
    raise ExportError(f"{where}: unsupported argument {v!r}")


def _meta(node: torch.fx.Node) -> dict:
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        raise ExportError(f"node {node.name}: multi-output or non-tensor result is not supported")
    shape = [_int32(int(d), f"node {node.name} shape") for d in val.shape]
    return {"dtype": _dtype_name(val.dtype, f"node {node.name}"), "shape": shape}


def _is_multi(node: torch.fx.Node) -> bool:
    return isinstance(node.meta.get("val"), (tuple, list))


def _outs(node: torch.fx.Node) -> list[dict | None]:
    """A multi-output node's outputs, named after their getitem nodes; null where nothing uses one (spec/ir.md)."""
    outs: list[dict | None] = [None] * len(node.meta["val"])
    for g in node.users:
        if g.target is not operator.getitem:
            raise ExportError(f"node {g.name}: uses multi-output node {node.name} without getitem")
        i = g.args[1]
        if g.users and isinstance(g.meta.get("val"), torch.Tensor):
            outs[i] = {"name": g.name, **_meta(g)}
    return outs


def _op_name(t: torch._ops.OpOverload) -> str:
    """'aten.<op>.<overload>'. Functionalization writes views as `<op>_copy`: same values, so use the plain name."""
    ns, name, overload = str(t).split(".")
    plain = getattr(torch.ops.aten, name[:-5], None) if name.endswith("_copy") else None
    if plain is not None and overload in plain.overloads():
        name = name[:-5]
    return f"{ns}.{name}.{overload}"


def _node(node: torch.fx.Node) -> dict:
    t = node.target
    if not isinstance(t, torch._ops.OpOverload):
        raise ExportError(f"node {node.name}: unsupported call target {t}")
    if torch.Tag.nondeterministic_seeded in t.tags:
        raise ExportError(f"node {node.name}: random op {t} is not supported (e.g. dropout)")
    if t._schema.is_mutable:
        raise ExportError(f"node {node.name}: in-place op {t} is not supported (e.g. batchnorm running stats)")
    kwargs = {}
    for k, v in node.kwargs.items():
        if k in _DEVICE_KWARGS:
            if not _DEVICE_KWARGS[k](v):
                raise ExportError(f"node {node.name}: {k}={v!r} is not the default")
            continue
        kwargs[k] = _value(v, f"node {node.name} kwarg {k}")
    args = list(node.args)
    op = _op_name(t)
    if t is torch.ops.aten.empty_permuted.default:  # uninitialized memory (only its shape is used): write zeros,
        op, args = "aten.full.default", [args[0], 0]  # so the graph has one defined result everywhere
    if op == "aten.as_strided.default":  # e.g. circular padding: which elements it reads depends on the memory layout
        raise ExportError(f"node {node.name}: as_strided (circular padding uses it) is not supported")
    # an open-ended slice (x[:, 4:]) traces with end = 2**63 - 1, as does its backward: clamp end to the dim's size
    at = {"aten.slice.Tensor": 1, "aten.slice_scatter.default": 2}.get(op)  # position of `dim`
    if at is not None and len(args) > at + 2 and isinstance(args[at + 2], int):
        dim = args[at] if isinstance(args[at], int) else 0
        args[at + 2] = min(args[at + 2], args[0].meta["val"].shape[dim])
    result = {"outs": _outs(node)} if _is_multi(node) else {"out": _meta(node)}
    return {"name": node.name, "op": op, "args": _value(args, f"node {node.name}"),
            "kwargs": kwargs, **result}


def graph_to_ir(gm: torch.fx.GraphModule, param_names: list[str], batch_size: int,
                const_names: list[str] = (), state_names: list[str] = (), hyper_names: list[str] = HYPER_NAMES) -> dict:
    """The traced step's inputs are, in order: params, consts, optimizer state, the batch, the hypers."""
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    roles = ([("param", "state_dict", n) for n in param_names] + [("const", "state_dict", n) for n in const_names]
             + [("state", "state_name", n) for n in state_names] + [("batch", "batch_name", n) for n in BATCH_NAMES]
             + [("hyper", "hyper_name", n) for n in hyper_names])
    if len(placeholders) != len(roles):
        raise ExportError(f"expected {len(roles)} graph inputs, traced {len(placeholders)}")
    inputs = [{"name": ph.name, **_meta(ph), "role": role, field: link}
              for ph, (role, field, link) in zip(placeholders, roles)]

    nodes = []
    for n in gm.graph.nodes:
        if n.op == "call_function" and n.target is operator.getitem:
            if not (isinstance(n.args[0], torch.fx.Node) and _is_multi(n.args[0])):
                raise ExportError(f"node {n.name}: getitem on something other than a multi-output op")
            continue  # folded into its source node's outs
        if n.op == "call_function":
            nodes.append(_node(n))
        elif n.op in ("get_attr", "call_module", "call_method"):
            raise ExportError(f"node {n.name}: unsupported {n.op} (a module in the graph)")

    (out_vals,) = next(n for n in gm.graph.nodes if n.op == "output").args
    n_params, n_state = len(param_names), len(state_names)
    if len(out_vals) != n_params + n_state + 1:
        raise ExportError(f"expected {n_params} new params, {n_state} new state + loss, traced {len(out_vals)} outputs")
    state_inputs = placeholders[n_params + len(const_names):]
    outputs = [{"ref": v.name, "role": "param", "replaces": placeholders[i].name}
               for i, v in enumerate(out_vals[:n_params])]
    outputs += [{"ref": v.name, "role": "state", "replaces": state_inputs[i].name}
                for i, v in enumerate(out_vals[n_params:-1])]
    outputs.append({"ref": out_vals[-1].name, "role": "loss"})

    # version 3 adds the const and state roles; version 4 int32 hyper and state inputs (dropout's seed and step)
    version = 4 if any(i["dtype"] == "int32" and i["role"] in ("hyper", "state") for i in inputs) else (
        3 if const_names or state_names else 2)
    return {"format": "wgdt-ir", "version": version, "torch_version": torch.__version__.split("+")[0],
            "batch_size": batch_size, "inputs": inputs, "nodes": nodes, "outputs": outputs,
            "ops": sorted({n["op"] for n in nodes})}


def _in_place(gm: torch.fx.GraphModule) -> bool:
    return any(n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload) and n.target._schema.is_mutable
               for n in gm.graph.nodes)


def export(model: nn.Module, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
           example_x: torch.Tensor, example_y: torch.Tensor, optimizer: dict | None = None) -> ExportResult:
    """optimizer: see trace_step (None is plain SGD). Model buffers become `const` inputs; an optimizer's state becomes
    `state` inputs and outputs (spec/ir.md, version 3)."""
    try:
        trace = trace_step(model, loss_fn, example_x, example_y, optimizer=optimizer)
        if _in_place(trace.gm):  # e.g. nn.MultiheadAttention, SiLU's backward: trace again without mutations
            trace = trace_step(model, loss_fn, example_x, example_y, optimizer=optimizer, functionalize=True)
    except UnsupportedModel as e:
        raise ExportError(str(e)) from e
    except (RuntimeError, AssertionError) as e:  # e.g. torch.func refusing an in-place buffer update (batchnorm running stats)
        raise ExportError(f"tracing failed: {e}") from e
    ir = graph_to_ir(trace.gm, trace.params, int(example_x.shape[0]), list(trace.consts), trace.state, trace.hypers)
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    return ExportResult(ir=ir, weights={k: tensors[k].detach().clone() for k in trace.params},
                        consts={k: v.clone() for k, v in trace.consts.items()}, stats=trace.stats)
