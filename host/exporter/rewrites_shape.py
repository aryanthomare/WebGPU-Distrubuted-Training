"""Rewrites (see rewrites.py) for indexing, volumes, pooling and resampling."""
import math

import torch

from host.exporter.rewrites import UnsupportedModel, _each, _index, _resize, constant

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


def _avg_matrices(size, kernel, stride=(), padding=(0,), ceil_mode=False, count_include_pad=True, divisor=None):
    """Average pooling mixes each dim separately: its matrix along one dim is what PyTorch makes of unit inputs."""
    if divisor is not None:
        raise UnsupportedModel("3D average pooling with divisor_override is not supported")
    k = _each(kernel, 3)
    s, p = _each(stride or k, 3), _each(padding, 3)
    return [(lambda d=d, n=n: torch.avg_pool1d(torch.eye(n)[None], k[d], s[d], p[d], ceil_mode, count_include_pad)[0].t().contiguous())
            for d, n in enumerate(size)]


def _avg_pool3d(x, *options):
    return _resize(x, *(constant(m) for m in _avg_matrices(x.shape[-3:], *options)))


def _avg_pool3d_backward(grad, x, *options):
    return _resize(grad, *(constant(lambda m=m: m().t().contiguous()) for m in _avg_matrices(x.shape[-3:], *options)))


def _replicated_backward(grad, x, padding):
    def matrix(n, before, after):
        return torch.ops.aten.replication_pad1d.default(torch.eye(n)[None], [before, after])[0].contiguous()
    dims = len(padding) // 2
    return _resize(grad, *(constant(lambda n=x.shape[d], at=2 * (-1 - d): matrix(n, padding[at], padding[at + 1])) for d in range(-dims, 0)))


def _windows(sizes, spans):
    """Pooling windows as flat positions: per dim, spans[d] = (positions (out, k), which are inside). Returns
    (table (windows, elements), positions outside replaced by the window's first inside one; readers (size, r): the
    windows each element is in, and which entries of it count)."""
    table, inside = torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1, dtype=torch.bool)
    for n, (at, ok) in zip(sizes, spans):
        shape = (len(table) * len(at), -1)
        table = (table[:, None, :, None] * n + at[None, :, None, :]).reshape(shape)
        inside = (inside[:, None, :, None] & ok[None, :, None, :]).reshape(shape)
    window, k = inside.nonzero(as_tuple=True)
    order = table[window, k].argsort(stable=True)
    element, window = table[window, k][order], window[order]
    counts = element.bincount(minlength=math.prod(sizes))
    slot = torch.arange(len(element)) - (counts.cumsum(0) - counts)[element]
    readers, valid = torch.zeros(len(counts), int(counts.max()), dtype=torch.int64), torch.zeros(len(counts), int(counts.max()))
    readers[element, slot], valid[element, slot] = window, 1.0
    first = table.gather(1, inside.int().argmax(1, keepdim=True))
    return torch.where(inside, table, first), readers, valid


def _adaptive_spans(sizes, out):
    spans = []
    for n, o in zip(sizes, out):
        start = torch.arange(o) * n // o
        end = -(-(torch.arange(1, o + 1) * n) // o)
        at = start[:, None] + torch.arange(int((end - start).max()))
        spans.append((at, at < end[:, None]))
    return spans


def _max_pool_spans(sizes, kernel, stride=(), padding=(0,), dilation=(1,), ceil_mode=False):
    k = _each(kernel, 3)
    s, p, d = _each(stride or k, 3), _each(padding, 3), _each(dilation, 3)
    spans = []
    for i, n in enumerate(sizes):
        room = n + 2 * p[i] - d[i] * (k[i] - 1) - 1
        out = (-(-room // s[i]) if ceil_mode else room // s[i]) + 1
        if ceil_mode and (out - 1) * s[i] >= n + p[i]:  # a window that starts in the right padding is dropped
            out -= 1
        at = torch.arange(out)[:, None] * s[i] - p[i] + torch.arange(k[i]) * d[i]
        spans.append((at, (at >= 0) & (at < n)))
    return spans


def _max_pool(dims, spans_of):
    """(forward, backward) of a maximum pooling that also returns the flat position of each maximum."""
    def forward(x, *options):
        size = x.shape[-dims:]
        spans = constant(lambda: spans_of(size, *options))
        out, lead = [len(at) for at, _ in spans], x.shape[:-dims]
        table = constant(lambda: _windows(size, spans)[0])
        flat = x.reshape(*lead, -1)
        best = _index(flat, [None] * len(lead) + [table]).argmax(-1)
        first = constant(lambda: torch.arange(len(table)) * table.shape[1])
        at = _index(table.reshape(-1), [best + first])
        return flat.gather(-1, at).view(*lead, *out), at.view(*lead, *out)

    def backward(grad, x, *options):
        *options, at = options
        size, lead = x.shape[-dims:], x.shape[:-dims]
        options = options or [grad.shape[-dims:]]  # adaptive pooling is given its output size only by grad
        readers, valid = constant(lambda: _windows(size, spans_of(size, *options))[1:])
        pick = [None] * len(lead) + [readers]
        elements = constant(lambda: torch.arange(len(readers)).unsqueeze(1))
        mine = _index(at.reshape(*lead, -1), pick).eq(elements).to(grad.dtype) * valid
        return (_index(grad.reshape(*lead, -1), pick) * mine).sum(-1).view(x.shape)
    return forward, backward


VOLUMES = {A.avg_pool3d.default: _avg_pool3d, A.avg_pool3d_backward.default: _avg_pool3d_backward}
for _d in (1, 2, 3):
    VOLUMES[getattr(A, f"replication_pad{_d}d_backward").default] = _replicated_backward
for _name, _d, _spans in (("max_pool3d_with_indices", 3, _max_pool_spans), ("adaptive_max_pool2d", 2, _adaptive_spans),
                          ("adaptive_max_pool3d", 3, _adaptive_spans)):
    VOLUMES[getattr(A, _name).default], VOLUMES[getattr(A, f"{_name}_backward").default] = _max_pool(_d, _spans)

REWRITES = {**INDEXING, **VOLUMES}
