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
    dims = [] if dim is None else [dim] if isinstance(dim, int) else dim
    if ord == 2:
        return (x * x).sum(dims, keepdim, dtype=dtype).sqrt()
    if ord in (math.inf, -math.inf):
        return x.abs().amax(dims, keepdim) if ord > 0 else x.abs().amin(dims, keepdim)
    if ord == 0:
        return x.ne(0).sum(dims, keepdim).to(x.dtype)
    return x.abs().sum(dims, keepdim) if ord == 1 else x.abs().pow(ord).sum(dims, keepdim).pow(1 / ord)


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


draw_mask = None  # while tracing: (shape, drop rate, its threshold) -> a dropout mask (trace.py)


def _bernoulli(x, p=0.5, *, generator=None):
    t = round((1 - p) * 256)  # as dropout: the rate that runs is a multiple of 1/256
    if t in (0, 256):
        return torch.full_like(x, 1 if t == 0 else 0)
    return (draw_mask(x.shape, 1 - p, t) > 0).to(x.dtype)


def _unbind(x, dim=0):
    return tuple(x.select(dim, k) for k in range(x.shape[dim]))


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
    if len(indices) == 1 and indices[0].dtype in (torch.bool, torch.uint8):
        mask, rest = indices[0], x.dim() - indices[0].dim()
        if values.numel() != 1 and values.dim() > rest:
            raise UnsupportedModel("x[mask] = values with one value per element of the mask is not supported "
                                   "(their number isn't fixed); use torch.where")
        mask = mask.reshape([*mask.shape, *[1] * rest])
        values = values.reshape(()) if values.numel() == 1 else values
        return torch.where(mask.bool(), x + values if accumulate else values.to(x.dtype), x)
    if len(indices) == 1 and indices[0].dtype not in (torch.bool, torch.uint8) and values.shape == indices[0].shape + x.shape[1:]:
        return NotImplemented  # the one form M3 and the device run
    at, rest, flat, pos = _flat_index(x, indices)
    k, kept, order = flat.dim(), [x.shape[d] for d in rest], at + rest
    values = values.expand([*kept[:pos], *flat.shape, *kept[pos:]])
    values = values.permute([*range(pos, pos + k), *range(pos), *range(pos + k, values.dim())])
    rows = x.permute(order).reshape(math.prod(x.shape[d] for d in at), -1)
    rows = A.index_put.default(rows, [flat.reshape(-1)], values.reshape(flat.numel(), -1), accumulate)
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


def _group_norm(x, weight, bias, n, channels, _size, groups, eps):
    y, mean, scale = torch.native_layer_norm(x.reshape(n, groups, -1), [x.numel() // (n * groups)], None, None, eps)
    y, channel = y.reshape(x.shape), [1, channels] + [1] * (x.dim() - 2)
    if weight is not None:
        y = y * weight.view(channel)
    if bias is not None:
        y = y + bias.view(channel)
    return y, mean.reshape(n, groups), scale.reshape(n, groups)


def _cat(tensors, dim=0):
    parts = [t for t in tensors if t.shape != (0,)]  # torch lets an empty 1D tensor join anything
    if len(parts) <= 7:  # a kernel reads at most 7 tensors
        return NotImplemented
    return torch.cat([torch.cat(parts[k:k + 7], dim) for k in range(0, len(parts), 7)], dim)


def _resize(x, *matrices):
    """The last dims of x mixed by constant matrices, one per dim in order: (out, in) turns a dim of `in` into `out`."""
    for dim, m in zip(range(-1, -len(matrices) - 1, -1), reversed(matrices)):
        y = x if dim == -1 else x.transpose(-1, dim)
        y = (y.reshape(-1, y.shape[-1]) @ m.t()).view(*y.shape[:-1], m.shape[0])
        x = y if dim == -1 else y.transpose(-1, dim)
    return x


def _pool_matrix(size, out):
    m = torch.zeros(out, size)
    for k in range(out):  # the window of output k, as torch defines it: floor(k * size / out) to ceil((k + 1) * size / out)
        start, end = k * size // out, -(-(k + 1) * size // out)
        m[k, start:end] = 1 / (end - start)
    return m


def _adaptive_pool(x, out):
    return x.clone() if tuple(out) == tuple(x.shape[-len(out):]) else _resize(
        x, *(constant(lambda n=n, o=o: _pool_matrix(n, o)) for n, o in zip(x.shape[-len(out):], out)))


def _adaptive_pool_backward(grad, x, dims=2):
    return grad.clone() if grad.shape == x.shape else _resize(
        grad, *(constant(lambda n=n, o=o: _pool_matrix(n, o).t().contiguous()) for n, o in zip(x.shape[-dims:], grad.shape[-dims:])))


def _upsample(op):
    """(forward, backward) of an upsampling operation. It mixes each dim separately and linearly, so its matrix along one
    dim is what PyTorch's own `op` makes of unit inputs."""
    dims = int(op.__name__.split(".")[0][-2])  # upsample_nearest2d
    ones = [1] * (dims - 1)

    def matrix(size, out, options, scale):
        units = torch.eye(size).view(1, size, size, *ones)  # channel j holds a 1 in row j
        return op(units, [out, *ones], *options, scale, *[None] * (dims - 1)).view(size, out).t().contiguous()

    def matrices(size, out, options):
        n = len(op._schema.arguments) - 2 - dims
        options, scales = options[:n], [*options[n:], *[None] * dims]
        return [(lambda n=n, o=o, s=s: matrix(n, o, options, s)) for n, o, s in zip(size, out, scales)]

    def forward(x, out, *options):
        return _resize(x, *(constant(m) for m in matrices(x.shape[-dims:], out, options)))

    def backward(grad, out, size, *options):
        return _resize(grad, *(constant(lambda m=m: m().t().contiguous()) for m in matrices(size[-dims:], out, options)))
    return forward, backward


def _each(v, dims):  # an option given once for every dim
    return list(v) * dims if len(v) == 1 else list(v)


def _depth_windows(x, size, stride, padding, dilation):
    """3D convolution as 2D: each window of depths becomes channels. (N, C, D, H, W) -> (N * windows, C * size, H, W),
    the windows' depths in x padded by `padding`, and that padded depth."""
    x = _pad(x, [0, 0, 0, 0, padding, padding]) if padding else x
    n, c, d, h, w = x.shape
    at = constant(lambda: torch.arange(0, d - dilation * (size - 1), stride).unsqueeze(1) + dilation * torch.arange(size))
    y = _index(x, [None, None, at]).permute(0, 2, 1, 3, 4, 5)
    return y.reshape(n * at.shape[0], c * size, h, w), at, d


def _convolution(x, w, bias, stride, padding, dilation, transposed, output_padding, groups):
    if x.dim() == 3:  # 1D: 2D of height 1
        return A.convolution.default(x.unsqueeze(2), w.unsqueeze(2), bias, [1, *stride], [0, *padding], [1, *dilation], transposed,
                                     [0, *output_padding], groups).squeeze(2)
    dims = x.dim() - 2
    s, p, d = (_each(v, dims) for v in (stride, padding, dilation))
    if dims == 3 and not transposed:
        y, at, _ = _depth_windows(x, w.shape[2], s[0], p[0], d[0])
        y = A.convolution.default(y, w.reshape(w.shape[0], -1, *w.shape[3:]), bias, s[1:], p[1:], d[1:], False, [0, 0], groups)
        return y.view(x.shape[0], at.shape[0], *y.shape[1:]).transpose(1, 2)
    if not transposed or dims not in (2, 3):
        return NotImplemented
    # a transposed convolution is the input gradient of the ordinary one with the same weight
    extra, channels = _each(output_padding, dims), w.shape[1] * groups
    out = [(x.shape[2 + k] - 1) * s[k] - 2 * p[k] + d[k] * (w.shape[2 + k] - 1) + extra[k] + 1 for k in range(dims)]
    y = A.convolution_backward.default(x, x.new_zeros([x.shape[0], channels, *out]), w, None, s, p, d, False, [0] * dims, groups,
                                       [True, False, False])[0]
    return y if bias is None else y + bias.view(1, -1, *[1] * dims)


def _convolution_backward(grad, x, w, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, mask):
    if x.dim() == 3:
        gx, gw, gb = A.convolution_backward.default(
            grad.unsqueeze(2), x.unsqueeze(2), w.unsqueeze(2), bias_sizes, [1, *stride], [0, *padding], [1, *dilation], transposed,
            [0, *output_padding], groups, mask)
        return gx.squeeze(2) if mask[0] else None, gw.squeeze(2) if mask[1] else None, gb
    dims = x.dim() - 2
    s, p, d = (_each(v, dims) for v in (stride, padding, dilation))
    if dims == 3 and not transposed:
        y, at, depth = _depth_windows(x, w.shape[2], s[0], p[0], d[0])
        n, c, _, *size = x.shape
        gx, gw, gb = A.convolution_backward.default(
            grad.transpose(1, 2).reshape(-1, grad.shape[1], *grad.shape[3:]), y, w.reshape(w.shape[0], -1, *w.shape[3:]), bias_sizes,
            s[1:], p[1:], d[1:], False, [0, 0], groups, mask)
        if mask[0]:  # every window's share goes back to the depths it read
            gx = gx.view(n, at.shape[0], c, w.shape[2], *size).permute(0, 2, 1, 3, 4, 5)
            gx = A.index_put.default(grad.new_zeros([n, c, depth, *size]), [None, None, at], gx, True).narrow(2, p[0], x.shape[2])
        return gx, gw.reshape(w.shape) if mask[1] else None, gb
    if not transposed or dims not in (2, 3):
        return NotImplemented
    gx = A.convolution.default(grad, w, None, s, p, d, False, [0] * dims, groups) if mask[0] else None
    gw = A.convolution_backward.default(x, grad, w, None, s, p, d, False, [0] * dims, groups, [False, True, False])[1] if mask[1] else None
    return gx, gw, grad.sum([0, *range(2, 2 + dims)]) if mask[2] else None


# Functionalized in-place writes and detaches call these functional copies, which PyTorch has no derivative for
_AUTOGRAD = torch.library.Library("aten", "IMPL")
_AUTOGRAD.impl("copy", _copy, "Autograd")
_AUTOGRAD.impl("detach_copy", lambda x: x.detach(), "Autograd")

REWRITES = {
    A.mean.default: _mean,
    A.var.correction: _var,
    A.linalg_vector_norm.default: _vector_norm,
    A.clamp.Tensor: _clamp_tensor,
    A.rsqrt.default: lambda x: x.sqrt().reciprocal(),
    A.isnan.default: lambda x: x.ne(x),
    A.lift_fresh.default: lambda x: x,
    A.detach.default: lambda x: x,
    A.empty.memory_format: lambda size, dtype=None, **_: torch.zeros(size, dtype=dtype),
    A.copy.default: _copy,
    A.repeat.default: _repeat,
    A.constant_pad_nd.default: _pad,
    A.native_batch_norm.default: _batch_norm,
    A.native_group_norm.default: _group_norm,
    A.cat.default: _cat,
    A._adaptive_avg_pool2d.default: _adaptive_pool,
    A._adaptive_avg_pool2d_backward.default: _adaptive_pool_backward,
    A._adaptive_avg_pool3d.default: _adaptive_pool,
    A._adaptive_avg_pool3d_backward.default: lambda grad, x: _adaptive_pool_backward(grad, x, 3),
    A.convolution.default: _convolution,
    A.convolution_backward.default: _convolution_backward,
    A.bernoulli.p: _bernoulli,
    A.unbind.int: _unbind,
    # padding_idx and the other options only matter in the backward, a separate operation
    A.embedding.default: lambda w, i, *options, **kw: A.embedding.default(w, i) if options or kw else NotImplemented,
    A.index.Tensor: _index,
    A.index_put.default: _index_put,
    A.index_select.default: lambda x, dim, index: _index(x, [None] * (dim % x.dim()) + [index]),
}
for _name in ("upsample_nearest2d", "_upsample_nearest_exact2d", "upsample_bilinear2d", "upsample_bicubic2d", "upsample_nearest1d",
              "_upsample_nearest_exact1d", "upsample_linear1d", "upsample_nearest3d", "_upsample_nearest_exact3d", "upsample_trilinear3d"):
    _forward, _backward = _upsample(getattr(A, _name).default)
    REWRITES |= {getattr(A, _name).default: _forward, getattr(A, f"{_name}_backward").default: _backward}


def table() -> dict:
    """PyTorch's core decompositions plus these rewrites. Functionalized traces write views as `<op>_copy`, so a view's
    rewrite is registered under both names. A rewrite returns NotImplemented to leave its operation alone."""
    from host.exporter import rewrites_math, rewrites_shape  # they use this module's helpers

    rewrites = {**REWRITES, **rewrites_math.REWRITES, **rewrites_shape.REWRITES}
    out = {**core_aten_decompositions(), **rewrites}
    for op, fn in rewrites.items():
        name, overload = str(op).split(".")[1:]
        copy = getattr(getattr(A, f"{name}_copy", None), overload, None)
        if copy is not None:
            out[copy] = fn
    return out
