"""PyTorch functions replaced while tracing by the same thing in plain operations, because their own version reads values
in Python, writes in place, or is one fused operation without a kernel."""
import itertools
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils import checkpoint

from host.exporter import complexes
from host.exporter.rewrites import UnsupportedModel


def _pad(x, pad, mode="constant", value=None):
    if mode != "circular":
        return F.pad(x, pad, mode, value)
    for k in range(len(pad) // 2):
        dim, n = x.dim() - 1 - k, x.shape[-1 - k]
        if max(pad[2 * k], pad[2 * k + 1]) > n:
            raise UnsupportedModel("circular padding wider than the input is not supported")
        x = x.index_select(dim, torch.arange(-pad[2 * k], n + pad[2 * k + 1]) % n)
    return x


def _unnormalized(g, size, align_corners):
    return (g + 1) / 2 * (size - 1) if align_corners else ((g + 1) * size - 1) / 2


def _reflected(c, size, align_corners):
    low, span = (0.0, size - 1) if align_corners else (-0.5, size)
    if span == 0:
        return torch.zeros_like(c)
    c = torch.fmod((c - low).abs(), 2 * span)
    return torch.where(c > span, 2 * span - c, c) + low


def _grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    if mode not in ("bilinear", "nearest"):
        raise UnsupportedModel(f"grid_sample with mode={mode!r} is not supported")
    sizes, align = x.shape[2:], bool(align_corners)
    lows, ups = [], []  # per dim: the position below and how far past it the point is
    for d, size in enumerate(sizes):
        c = _unnormalized(grid[..., len(sizes) - 1 - d], size, align)  # the grid's last dim is (x, y, z)
        if padding_mode == "reflection":
            c = _reflected(c, size, align)
        if padding_mode != "zeros":
            c = c.clamp(0, size - 1)
        low = c.detach().round() if mode == "nearest" else c.detach().floor()
        lows.append(low)
        ups.append(c - low)
    flat, out = x.flatten(2), 0
    for corner in itertools.product((0, 1), repeat=len(sizes)) if mode == "bilinear" else [(0,) * len(sizes)]:
        at, weight = 0, 1.0
        for size, low, up, step in zip(sizes, lows, ups, corner):
            c = low + step
            inside = (c >= 0) & (c <= size - 1)
            share = (up if step else 1 - up) if mode == "bilinear" else 1.0
            weight = weight * (inside.to(x.dtype) * share)
            at = at * size + c.clamp(0, size - 1).to(torch.int64)
        picked = flat.gather(2, at.reshape(len(x), 1, -1).expand(-1, x.shape[1], -1))
        out = out + picked * weight.reshape(len(x), 1, -1)
    return out.view(*x.shape[:2], *grid.shape[1:-1])


def _cdist(x1, x2, p=2.0, compute_mode="use_mm_for_euclid_dist_if_necessary"):
    d = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    if p != 2:
        return torch.linalg.vector_norm(d, p, dim=-1)
    square = (d * d).sum(-1)
    return complexes.root(square)


def _bilinear(x1, x2, weight, bias=None):
    out, a, b = weight.shape
    y = (x1.reshape(-1, a) @ weight.transpose(0, 1).reshape(a, -1)).view(-1, out, b)
    y = (y * x2.reshape(-1, 1, b)).sum(-1).view(*x1.shape[:-1], out)
    return y if bias is None else y + bias


def _embedding_bag(input, weight, offsets=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, mode="mean", sparse=False,
                   per_sample_weights=None, include_last_offset=False, padding_idx=None):
    if offsets is not None or input.dim() != 2 or max_norm is not None or scale_grad_by_freq:
        raise UnsupportedModel("embedding_bag is supported for bags of equal size (a 2D input) without max_norm or scale_grad_by_freq")
    e = F.embedding(input, weight)
    counted = None if padding_idx is None else (input != padding_idx % len(weight)).unsqueeze(-1)
    if mode == "max":
        if counted is None:
            return e.max(1).values
        best = e.masked_fill(~counted, -math.inf).max(1).values
        return torch.where(counted.any(1), best, 0.0)
    if per_sample_weights is not None:
        e = e * per_sample_weights.unsqueeze(-1)
    if counted is None:
        return e.sum(1) if mode == "sum" else e.mean(1)
    total = (e * counted).sum(1)
    return total if mode == "sum" else total / counted.sum(1).clamp(min=1)


def _one_hot(x, num_classes=-1):
    if num_classes < 0:
        raise UnsupportedModel("one_hot needs num_classes: without it the result has no fixed size")
    return x.unsqueeze(-1).eq(torch.arange(num_classes)).to(torch.int64)


def _reduced(loss, reduction):
    return loss if reduction == "none" else loss.sum() if reduction == "sum" else loss.mean()


def _bce_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    if pos_weight is None:
        return F.binary_cross_entropy_with_logits(input, target, weight, size_average, reduce, reduction)
    loss = (1 - target) * input + (1 + (pos_weight - 1) * target) * F.softplus(-input)
    return _reduced(loss if weight is None else loss * weight, reduction)


def _gaussian_nll(input, target, var, full=False, eps=1e-6, reduction="mean"):
    var = torch.full_like(input, var) if isinstance(var, float) else var
    if var.dim() == input.dim() - 1:
        var = var.unsqueeze(-1)
    var = var + (var.clamp(min=eps) - var).detach()
    loss = 0.5 * (var.log() + (input - target) ** 2 / var) + (0.5 * math.log(2 * math.pi) if full else 0)
    return _reduced(loss, reduction)


def _multi_margin(input, target, p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction="mean"):
    own = _one_hot(target, input.shape[-1]).bool()
    loss = (margin - input.gather(-1, target.unsqueeze(-1)) + input).clamp(min=0) ** p
    if weight is not None:
        loss = loss * F.embedding(target, weight.unsqueeze(-1))
    return _reduced(loss.masked_fill(own, 0.0).mean(-1), reduction)


def _multilabel_margin(input, target, size_average=None, reduce=None, reduction="mean"):
    listed = (target < 0).cumsum(-1) == 0  # the labels end at the first -1
    label = target.clamp(min=0)
    is_label = (_one_hot(label, input.shape[-1]).bool() & listed.unsqueeze(-1)).any(-2)
    loss = (1 - input.gather(-1, label).unsqueeze(-1) + input.unsqueeze(-2)).clamp(min=0)
    loss = loss.masked_fill(~listed.unsqueeze(-1), 0.0).masked_fill(is_label.unsqueeze(-2), 0.0)
    return _reduced(loss.sum((-1, -2)) / input.shape[-1], reduction)


def _ctc(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=False):
    """The forward algorithm over labels with blanks between them, one step of the graph per time step."""
    if log_probs.dim() != 3 or targets.dim() != 2:
        raise UnsupportedModel("ctc_loss is supported for (T, N, C) log-probabilities and (N, S) padded targets")
    steps, n, _ = log_probs.shape
    lengths = [t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in (input_lengths, target_lengths)]
    nothing = -1e30  # log(0), kept finite so its gradient is 0
    path = torch.stack([torch.full_like(targets, blank), targets], -1).flatten(1)
    path = torch.cat([path, torch.full((n, 1), blank)], 1)  # blank, label, blank, ..., label, blank
    skips = torch.cat([torch.zeros(n, 2, dtype=torch.bool), (path[:, 2:] != path[:, :-2]) & (path[:, 2:] != blank)], 1)
    edge = torch.full((n, 2), nothing)
    at = torch.cat([log_probs[0].gather(1, path[:, :2]), torch.full((n, path.shape[1] - 2), nothing)], 1)
    for t in range(1, steps):
        one = torch.cat([edge[:, :1], at[:, :-1]], 1)
        two = torch.cat([edge, at[:, :-2]], 1).masked_fill(~skips, nothing)
        new = torch.logsumexp(torch.stack([at, one, two]), 0) + log_probs[t].gather(1, path)
        at = torch.where((t < lengths[0]).unsqueeze(-1), new, at)
    last = 2 * lengths[1].to(torch.int64).unsqueeze(-1)
    ends = torch.cat([at.gather(1, last), at.gather(1, (last - 1).clamp(min=0)).masked_fill(last == 0, nothing)], 1)
    loss = -torch.logsumexp(ends, 1)
    loss = torch.where(loss > 1e29, 0.0 if zero_infinity else math.inf, loss)
    return (loss / lengths[1].clamp(min=1)).mean() if reduction == "mean" else _reduced(loss, reduction)


FUNCTIONS = {
    F.pad: _pad, F.grid_sample: _grid_sample, torch.cdist: _cdist, F.bilinear: _bilinear, torch.bilinear: _bilinear,
    F.embedding_bag: _embedding_bag, F.one_hot: _one_hot, F.binary_cross_entropy_with_logits: _bce_with_logits,
    F.gaussian_nll_loss: _gaussian_nll, F.multi_margin_loss: _multi_margin, F.multilabel_margin_loss: _multilabel_margin, F.ctc_loss: _ctc,
    **complexes.FUNCTIONS,
}


class _Mode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return FUNCTIONS.get(func, func)(*args, **(kwargs or {}))


@contextmanager
def replaced_functions():
    """FUNCTIONS in force, and activation checkpointing (it only trades time for memory) runs its function plainly."""
    generator, reentrant = checkpoint._checkpoint_without_reentrant_generator, checkpoint.CheckpointFunction

    class Plain:
        apply = staticmethod(lambda function, preserve, *args: function(*args))

    def plain(*args, **kwargs):
        yield

    checkpoint._checkpoint_without_reentrant_generator, checkpoint.CheckpointFunction = plain, Plain
    try:
        with _Mode():
            yield
    finally:
        checkpoint._checkpoint_without_reentrant_generator, checkpoint.CheckpointFunction = generator, reentrant
