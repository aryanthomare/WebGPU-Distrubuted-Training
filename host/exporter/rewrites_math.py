"""Rewrites (see rewrites.py) for maths, reductions, ordering and noise."""
import math

import torch

from host.exporter import rewrites
from host.exporter.rewrites import UnsupportedModel, constant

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


def _whole(shape):
    """A random whole number in 0..65535 per element, as a float: 16 fair bits from one dropout mask (spec/ir.md)."""
    if 16 * math.prod(shape) >= 2**32:
        raise UnsupportedModel(f"random numbers of shape {list(shape)} (the limit is 2^28 of them)")
    bits = rewrites.draw_mask((16, *shape), 0.5, 128)  # 0 or 2
    return (bits * torch.pow(2.0, torch.arange(-1, 15)).view(16, *[1] * len(shape))).sum(0)


def _uniform(shape, low=0.0, high=1.0):
    return (_whole(shape) + 0.5) * ((high - low) / 65536) + low


def _normal(shape):
    table = constant(lambda: (math.sqrt(2) * torch.erfinv((2 * torch.arange(65536, dtype=torch.float64) + 1) / 65536 - 1)).float())
    return A.embedding.default(table.view(-1, 1), _whole(shape).to(torch.int64)).view(shape)


def _randint(low, high, shape, dtype=None):
    if not 0 < high - low <= 65536:
        raise UnsupportedModel(f"randint with {high - low} different numbers is not supported (at most 65,536)")
    return (_uniform(shape) * (high - low)).floor().to(dtype or torch.int64) + low


def _exponential(shape, rate=1.0):
    return -_uniform(shape).log() / rate


def _multinomial(p, n, replacement=False, *, generator=None):
    """The largest of log p + Gumbel noise is a draw with weights p; the n largest are n draws without replacement."""
    if replacement:
        p = p.unsqueeze(-2).expand(*p.shape[:-1], n, p.shape[-1])
    keys = p.log() - _exponential(p.shape).log()
    return A.argmax.default(keys, -1) if replacement else A.topk.default(keys, n)[1]


def _rrelu(x, noise, lower=1 / 8, upper=1 / 3, training=False, generator=None):
    slope = _uniform(x.shape, lower, upper) if training else torch.full_like(x, (lower + upper) / 2)
    return torch.where(x < 0, x * slope, x), slope


def _rrelu_backward(grad, x, noise, lower, upper, training, self_is_result):
    return torch.where(x < 0, grad * (noise if training else (lower + upper) / 2), grad)


def _factory(draw):
    return lambda size, *, dtype=None, **_: draw(size).to(dtype or torch.get_default_dtype())


def _like(draw):
    return lambda x, *, dtype=None, **_: draw(x.shape).to(dtype or x.dtype)


NOISE = {
    A.rand.default: _factory(_uniform),
    A.rand_like.default: _like(_uniform),
    A.randn.default: _factory(_normal),
    A.randn_like.default: _like(_normal),
    A.normal_functional.default: lambda x, mean=0.0, std=1.0, *, generator=None: _normal(x.shape) * std + mean,
    A.normal.Tensor_float: lambda mean, std=1.0, *, generator=None: _normal(mean.shape) * std + mean,
    A.normal.float_Tensor: lambda mean, std, *, generator=None: _normal(std.shape) * std + mean,
    A.normal.Tensor_Tensor: lambda mean, std, *, generator=None: _normal(torch.broadcast_shapes(mean.shape, std.shape)) * std + mean,
    A.normal.float_float: lambda mean, std, size, *, dtype=None, **_: _normal(size) * std + mean,
    A.uniform.default: lambda x, low=0.0, high=1.0, *, generator=None: _uniform(x.shape, low, high),
    A.exponential.default: lambda x, rate=1.0, *, generator=None: _exponential(x.shape, rate),
    A.randint.default: lambda high, size, *, dtype=None, **_: _randint(0, high, size, dtype),
    A.randint.low: lambda low, high, size, *, dtype=None, **_: _randint(low, high, size, dtype),
    A.randint_like.default: lambda x, high, *, dtype=None, **_: _randint(0, high, x.shape, dtype or x.dtype),
    A.randint_like.low_dtype: lambda x, low, high, *, dtype=None, **_: _randint(low, high, x.shape, dtype or x.dtype),
    A.bernoulli.default: lambda p, *, generator=None: (_uniform(p.shape) < p).to(p.dtype),
    A.bernoulli.Tensor: lambda x, p, *, generator=None: (_uniform(x.shape) < p).to(x.dtype),
    A.randperm.default: lambda n, *, dtype=None, **_: _sort(_uniform([n]), 0)[1].to(dtype or torch.int64),
    A.multinomial.default: _multinomial,
    A.rrelu_with_noise_functional.default: _rrelu,
    A.rrelu_with_noise_backward.default: _rrelu_backward,
}

REWRITES = {**MATHS, **ORDER, **NOISE}
