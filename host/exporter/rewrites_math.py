"""Rewrites (see rewrites.py) for maths, reductions, ordering and noise."""
import math

import torch

from host.exporter.rewrites import UnsupportedModel

A = torch.ops.aten


def _atan2_of(sine, cosine):
    return A.atan2.default(sine, cosine)


def _off_axis(x):  # sqrt(1 - x^2), without cancelling near 1
    return ((1 - x) * (1 + x)).sqrt()


def _asinh(x):  # written with log1p: log(x + sqrt(x^2 + 1)) cancels near 0 and below it
    a = x.abs()
    return x.sign() * torch.log1p(a + a * a / (1 + (a * a + 1).sqrt()))


MATHS = {
    A.sub.Scalar: lambda x, other, alpha=1: A.add.Scalar(x, -other * alpha),
    A.exp2.default: lambda x: (x * math.log(2)).exp(),
    A.log2.default: lambda x: x.log() * (1 / math.log(2)),
    A.log10.default: lambda x: x.log() * (1 / math.log(10)),
    A.erfc.default: lambda x: 1 - x.erf(),
    A.tan.default: lambda x: x.sin() / x.cos(),
    A.asin.default: lambda x: _atan2_of(x, _off_axis(x)),
    A.acos.default: lambda x: _atan2_of(_off_axis(x), x),
    A.sinh.default: lambda x: (torch.expm1(x) - torch.expm1(-x)) * 0.5,
    A.cosh.default: lambda x: (x.exp() + (-x).exp()) * 0.5,
    A.asinh.default: _asinh,
    A.acosh.default: lambda x: torch.log1p((x - 1) + ((x - 1) * (x + 1)).sqrt()),
    A.atanh.default: lambda x: (torch.log1p(x) - torch.log1p(-x)) * 0.5,
    A.hypot.default: lambda x, y: (x * x + y * y).sqrt(),
    A.softshrink_backward.default: lambda grad, x, lambd: grad.masked_fill(x.abs() <= lambd, 0.0),
    A.hardshrink_backward.default: lambda grad, x, lambd: grad.masked_fill(x.abs() <= lambd, 0.0),
}


def _sort(x, dim=-1, descending=False):
    """The one form with a kernel: equal values keep their order, NaN counts as the largest."""
    return A.sort.stable(x, stable=True, dim=dim, descending=descending)


def _sort_stable(x, *, stable=None, dim=-1, descending=False):
    return NotImplemented if stable else _sort(x, dim, descending)


def _topk(x, k, dim=-1, largest=True, sorted=True):  # always sorted; of equal values the first positions
    return tuple(t.narrow(dim, 0, k) for t in _sort(x, dim, largest))


def _kth(x, k, dim=-1, keepdim=False):
    pick = (lambda t: t.narrow(dim, k - 1, 1)) if keepdim else (lambda t: t.select(dim, k - 1))
    return tuple(pick(t) for t in _sort(x, dim)) if x.dim() else (x.clone(), torch.zeros((), dtype=torch.int64))


def _arg(op):
    def rewrite(x, dim=None, keepdim=False):
        if dim is not None and x.dim():
            return NotImplemented
        at = op(x.reshape(-1), 0)
        return at.reshape([1] * x.dim()) if keepdim else at
    return rewrite


def _any(x, dim=None, keepdim=False):
    return A.amax.default(x.ne(0), [] if dim is None else [dim] if isinstance(dim, int) else dim, keepdim)


def _var_mean(x, dim=None, *, correction=None, keepdim=False):
    dims = list(dim) if dim else list(range(x.dim()))
    return A.var.correction(x, dims, correction=correction, keepdim=keepdim), x.mean(dims, keepdim)


def _searchsorted(edges, values, *, out_int32=False, right=False, side=None, sorter=None):
    if sorter is not None:
        raise UnsupportedModel("searchsorted with a sorter is not supported")
    v = values.unsqueeze(-1)
    e = edges if edges.dim() == 1 else edges.unsqueeze(-2)
    at = (e <= v if right or side == "right" else e < v).sum(-1)  # how many edges come before the value
    return at.to(torch.int32) if out_int32 else at


ORDER = {
    A.sort.default: _sort,
    A.sort.stable: _sort_stable,
    A.topk.default: _topk,
    A.kthvalue.default: _kth,
    A.median.dim: lambda x, dim, keepdim=False: _kth(x, (x.shape[dim] + 1) // 2 if x.dim() else 1, dim, keepdim),
    A.median.default: lambda x: _kth(x.reshape(-1), (x.numel() + 1) // 2)[0],
    A.argmax.default: _arg(A.argmax.default),
    A.argmin.default: _arg(A.argmin.default),
    A.max.default: lambda x: x.amax(),
    A.min.default: lambda x: x.amin(),
    A.any.default: _any,
    A.any.dim: _any,
    A.any.dims: _any,
    A.var_mean.correction: _var_mean,
    A.searchsorted.Tensor: _searchsorted,
    A.bucketize.Tensor: lambda x, edges, **options: _searchsorted(edges, x, **options),
}

REWRITES = {**MATHS, **ORDER}
