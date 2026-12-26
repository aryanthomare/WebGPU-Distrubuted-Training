"""Rewrites (see rewrites.py) for indexing, volumes, pooling and resampling."""
import torch

from host.exporter.rewrites import _index, constant

A = torch.ops.aten


def _diagonal_index(x, offset, dim1, dim2):
    """x with dim1 and dim2 last, that order of dims, and the diagonal's positions along them."""
    d1, d2 = dim1 % x.dim(), dim2 % x.dim()
    order = [d for d in range(x.dim()) if d not in (d1, d2)] + [d1, d2]
    rows, cols = max(-offset, 0), max(offset, 0)
    n = max(min(x.shape[d1] - rows, x.shape[d2] - cols), 0)
    return x.permute(order), order, [None] * (x.dim() - 2) + [torch.arange(rows, rows + n), torch.arange(cols, cols + n)]


def _diagonal(x, offset=0, dim1=0, dim2=1):
    y, _, at = _diagonal_index(x, offset, dim1, dim2)
    return _index(y, at)


def _diagonal_scatter(x, src, offset=0, dim1=0, dim2=1):
    y, order, at = _diagonal_index(x, offset, dim1, dim2)
    return A.index_put.default(y, at, src, False).permute([order.index(d) for d in range(x.dim())])


def _frames(n, size, step):
    return constant(lambda: torch.arange(0, n - size + 1, step).unsqueeze(1) + torch.arange(size))


def _unfold(x, dim, size, step):
    dim %= max(x.dim(), 1)
    return _index(x, [None] * dim + [_frames(x.shape[dim], size, step)]).movedim(dim + 1, -1)


def _unfold_backward(grad, sizes, dim, size, step):
    dim %= len(sizes)
    return A.index_put.default(grad.new_zeros(sizes), [None] * dim + [_frames(sizes[dim], size, step)], grad.movedim(-1, dim + 1), True)


def _put(x, index, source, accumulate=False):
    return A.index_put.default(x.reshape(-1), [index.reshape(-1)], source.reshape(-1), accumulate).reshape(x.shape)


def _eye(n, m=None, *, dtype=None, **_):
    return torch.arange(n).unsqueeze(1).eq(torch.arange(n if m is None else m)).to(dtype or torch.get_default_dtype())


INDEXING = {
    A.diagonal.default: _diagonal,
    A.diagonal_scatter.default: _diagonal_scatter,
    A.unfold.default: _unfold,
    A.unfold_backward.default: _unfold_backward,
    A.put.default: _put,
    A.eye.default: _eye,
    A.eye.m: _eye,
}

REWRITES = {**INDEXING}
