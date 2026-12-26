"""Rewrites used while tracing: an operation the device has no kernel for becomes operations it has, so M3 and the device
run the same simple graph (docs/superpowers/specs/2026-12-25-pytorch-coverage-design.md). They run below autograd, so an
operation's backward needs its own rewrite only when PyTorch traces it as a separate operation."""
import math

import torch
from torch._decomp import core_aten_decompositions
from torch.utils._python_dispatch import _disable_current_modes

A = torch.ops.aten


class UnsupportedModel(Exception):
    """Something in the model can't be traced into a graph (reported by the exporter as an ExportError)."""


def _mean(x, *, dtype=None):
    return NotImplemented if dtype is not None or x.dim() == 0 else x.mean(list(range(x.dim())))


def _var(x, dim=None, *, correction=None, keepdim=False):
    dims = list(dim) if dim else list(range(x.dim()))
    n = math.prod(x.shape[d] for d in dims)
    d = x - x.mean(dims, True)
    return (d * d).sum(dims, keepdim) / (n - (1 if correction is None else correction))


def _vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None):
    if ord != 2:
        raise UnsupportedModel(f"vector norm of order {ord} is not supported (only order 2)")
    return (x * x).sum([] if dim is None else dim, keepdim, dtype=dtype).sqrt()


def _clamp_tensor(x, min=None, max=None):
    if min is not None:
        x = torch.maximum(x, min)
    return x if max is None else torch.minimum(x, max)


def _repeat(x, repeats):
    shape = [1] * (len(repeats) - x.dim()) + list(x.shape)
    pairs = [p for r, n in zip(repeats, shape) for p in (r, n)]
    return x.reshape([p for n in shape for p in (1, n)]).expand(pairs).reshape([r * n for r, n in zip(repeats, shape)])


def _copy(x, src, non_blocking=False):
    return src.to(x.dtype).expand(x.shape)


def _pad(x, pad, value=0):
    for k in range(len(pad) // 2):  # pairs from the last dim backwards; a negative pad cuts
        dim, before, after = x.dim() - 1 - k, pad[2 * k], pad[2 * k + 1]
        x = x.narrow(dim, max(0, -before), x.shape[dim] - max(0, -before) - max(0, -after))
        edge = lambda n: [x.new_full([*x.shape[:dim], n, *x.shape[dim + 1:]], value)] if n > 0 else []  # noqa: E731, B023
        parts = [*edge(before), x, *edge(after)]
        x = torch.cat(parts, dim) if len(parts) > 1 else x
    return x


def constant(make):
    """A tensor computed now, outside the trace: it enters the graph as a `const` input."""
    with _disable_current_modes():
        return make()


def _flat_index(x, indices):
    """Indexing `x` with integer tensors at some dims, as one flat index over those dims:
    (the indexed dims, the others, the flat index, where its dims go in the result)."""
    at = [d for d, i in enumerate(indices) if i is not None]
    if any(indices[d].dtype in (torch.bool, torch.uint8) for d in at):
        raise UnsupportedModel("a boolean mask index is not supported (its result has no fixed size); use torch.where")
    flat = None
    for d, i in zip(at, torch.broadcast_tensors(*(indices[d] for d in at))):
        i = torch.where(i < 0, i + x.shape[d], i)
        flat = i if flat is None else flat * x.shape[d] + i
    rest = [d for d in range(x.dim()) if d not in at]
    return at, rest, flat, at[0] if at == list(range(at[0], at[-1] + 1)) else 0  # split indices: their dims go first


def _index(x, indices):
    at, rest, flat, pos = _flat_index(x, indices)
    rows = x.permute(at + rest).reshape(math.prod(x.shape[d] for d in at), -1)
    k, kept = flat.dim(), [x.shape[d] for d in rest]
    y = A.embedding.default(rows, flat).reshape([*flat.shape, *kept])
    return y.permute([*range(k, k + pos), *range(k), *range(k + pos, k + len(kept))]) if pos else y


def _index_put(x, indices, values, accumulate=False):
    if not accumulate:
        raise UnsupportedModel("assigning through an index (x[i] = v) is not supported, only index_put with accumulate=True")
    if len(indices) == 1 and indices[0].dtype not in (torch.bool, torch.uint8) and values.shape == indices[0].shape + x.shape[1:]:
        return NotImplemented  # the one form M3 and the device run
    at, rest, flat, pos = _flat_index(x, indices)
    k, kept, order = flat.dim(), [x.shape[d] for d in rest], at + rest
    values = values.expand([*kept[:pos], *flat.shape, *kept[pos:]])
    values = values.permute([*range(pos, pos + k), *range(pos), *range(pos + k, values.dim())])
    rows = x.permute(order).reshape(math.prod(x.shape[d] for d in at), -1)
    rows = A.index_put.default(rows, [flat.reshape(-1)], values.reshape(flat.numel(), -1), True)
    return rows.reshape([x.shape[d] for d in order]).permute([order.index(d) for d in range(x.dim())])


def _per_channel(t):
    """(N, C, ...) -> (C,): the mean over positions, then over samples (shorter sums round less)."""
    return (t.flatten(2).mean(2) if t.dim() > 2 else t).mean(0)


def _batch_norm(x, weight, bias, running_mean, running_var, training, momentum, eps):
    """(output, batch mean, 1 / batch deviation); the running statistics are updated in trace.py."""
    channel = [1, x.shape[1]] + [1] * (x.dim() - 2)
    if training:
        mean = _per_channel(x)
        d = x - mean.view(channel)
        scale = (_per_channel(d * d) + eps).sqrt().reciprocal()
    else:
        mean, scale = running_mean, (running_var + eps).sqrt().reciprocal()
        d = x - mean.view(channel)
    y = d * scale.view(channel)
    if weight is not None:
        y = y * weight.view(channel)
    if bias is not None:
        y = y + bias.view(channel)
    return (y, mean, scale) if training else (y, x.new_zeros(0), x.new_zeros(0))


# Functionalized in-place writes call this functional copy, which PyTorch has no derivative for
_AUTOGRAD = torch.library.Library("aten", "IMPL")
_AUTOGRAD.impl("copy", _copy, "Autograd")

REWRITES = {
    A.mean.default: _mean,
    A.var.correction: _var,
    A.linalg_vector_norm.default: _vector_norm,
    A.clamp.Tensor: _clamp_tensor,
    A.rsqrt.default: lambda x: x.sqrt().reciprocal(),
    A.isnan.default: lambda x: x.ne(x),
    A.lift_fresh.default: lambda x: x,
    A.empty.memory_format: lambda size, dtype=None, **_: torch.zeros(size, dtype=dtype),
    A.copy.default: _copy,
    A.repeat.default: _repeat,
    A.constant_pad_nd.default: _pad,
    A.native_batch_norm.default: _batch_norm,
    A.index.Tensor: _index,
    A.index_put.default: _index_put,
    A.index_select.default: lambda x, dim, index: _index(x, [None] * (dim % x.dim()) + [index]),
}


def table() -> dict:
    """PyTorch's core decompositions plus these rewrites. Functionalized traces write views as `<op>_copy`, so a view's
    rewrite is registered under both names. A rewrite returns NotImplemented to leave its operation alone."""
    out = {**core_aten_decompositions(), **REWRITES}
    for op, fn in REWRITES.items():
        name, overload = str(op).split(".")[1:]
        copy = getattr(getattr(A, f"{name}_copy", None), overload, None)
        if copy is not None:
            out[copy] = fn
    return out
