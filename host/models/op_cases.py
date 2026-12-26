"""Single layers, functions and losses of PyTorch, by family: what the exporter and the devices are tested on one operation
at a time (tests/host/test_op_cases.py), and combined into one model per family for the GPU fixtures.

A case is a function of h, a (4, 16) tensor that gradients flow back through, or a Layer built on it."""
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrizations

N, WIDTH = 4, 16


@dataclass
class Layer:
    make: Callable[[], nn.Module]
    shape: tuple[int, ...] = (WIDTH,)  # what h is reshaped to, after the batch dim


_G = torch.Generator().manual_seed(0)
TARGET, LABELS = torch.randn(N, 10, generator=_G), torch.tensor([1, 2, 3, 1])


def image(h):
    return h.view(-1, 1, 4, 4)


def volume(h):
    return h.view(-1, 1, 2, 2, 4)


def square(h):
    return h.view(-1, 4, 4)


def positive(h):
    return h.abs() + 1.1


def inside(h):  # within (-0.9, 0.9)
    return torch.tanh(h) * 0.9


def well_conditioned(h):
    return square(h) * 0.3 + 3 * torch.eye(4)


def grid(h):
    return torch.tanh(h[:, :8]).view(-1, 2, 2, 2)


def assigned(set_):
    def case(h):
        y = h.clone()
        set_(y)
        return y
    return case


def _set_mask(y):
    y[y < 0] = 0.5


def _set_columns(y):
    y[:, torch.tensor([1, 5])] = 0.0


def _set_values(y):
    y[torch.tensor([0, 2]), torch.tensor([3, -1])] = y[:2, 0] * 2


class _Same(nn.Module):  # a layer of two inputs, given the same one twice
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x, x)


class _Bag(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.bag = nn.EmbeddingBag(8, 10, mode=mode)

    def forward(self, x):
        return self.bag((x > 0).long() + 2)


class _Spectral(nn.Module):
    """A Fourier neural operator's layer: the lowest frequencies times learned complex weights."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 3, 4, 2) * 0.1)

    def forward(self, x):
        bins = torch.fft.rfft(x)
        out = torch.zeros(len(x), 3, bins.size(-1), dtype=torch.cfloat)
        out[:, :, :4] = torch.einsum("bix,iox->box", bins[:, :, :4], torch.view_as_complex(self.weight))
        return torch.fft.irfft(out, n=x.size(-1))


def _rotary(h):  # rotary positions as Llama's reference code writes them
    turns = torch.polar(torch.ones(4, 2), torch.outer(torch.arange(4.0), torch.tensor([1.0, 0.1])))
    return torch.view_as_real(torch.view_as_complex(h.view(-1, 4, 2, 2)) * turns).flatten(2)


class _Steps(nn.Module):
    """A recurrent cell over 4 steps."""

    def __init__(self, cell):
        super().__init__()
        self.cell = cell

    def forward(self, x):
        h = None
        for t in x.unbind(1):
            h = self.cell(t, h)
        return h[0] if isinstance(h, tuple) else h


I12, I11 = torch.tensor([[1, 2]] * N), torch.tensor([[1, 1]] * N)
EDGES = torch.linspace(-1, 1, 5)

MATHS = {
    **{name: getattr(torch, name) for name in ("erf", "erfc", "exp2", "expm1", "sin", "cos", "tan", "atan", "sinh", "cosh", "asinh",
                                               "sinc", "square", "abs", "frac", "nan_to_num", "i0")},
    "erfinv": lambda h: torch.erfinv(inside(h)), "asin": lambda h: torch.asin(inside(h)), "acos": lambda h: torch.acos(inside(h)),
    "atanh": lambda h: torch.atanh(inside(h)), "acosh": lambda h: torch.acosh(positive(h)), "atan2": lambda h: torch.atan2(h, h.roll(1, -1)),
    "log1p": lambda h: torch.log1p(h.abs()), "log2": lambda h: torch.log2(positive(h)), "log10": lambda h: torch.log10(positive(h)),
    "logit": lambda h: torch.logit(torch.sigmoid(h)), "xlogy": lambda h: torch.xlogy(h, positive(h)),
    "hypot": lambda h: torch.hypot(h, h + 1), "lgamma": lambda h: torch.lgamma(positive(h)), "digamma": lambda h: torch.digamma(positive(h)),
    "logaddexp": lambda h: torch.logaddexp(h, h.roll(1, -1)), "cbrt": lambda h: h.abs().pow(1 / 3),
    "pow tensor": lambda h: h.abs().add(0.1).pow(h), "pow scalar base": lambda h: torch.pow(2.0, h),
    "sign": lambda h: h * torch.sign(h), "floor": lambda h: h + torch.floor(h), "ceil": lambda h: h + torch.ceil(h),
    "round": lambda h: h + torch.round(h), "trunc": lambda h: h + torch.trunc(h), "remainder": lambda h: torch.remainder(h, 0.7),
    "remainder tensor": lambda h: torch.remainder(h, positive(x := h.detach())) + x, "fmod": lambda h: torch.fmod(h, 0.7),
    "lerp": lambda h: torch.lerp(h, h + 1, 0.3), "addcmul": lambda h: torch.addcmul(h, h, h, value=0.5),
    "addcdiv": lambda h: torch.addcdiv(h, h, positive(h)), "logical": lambda h: h * ((h > 1) | (h < 0)).logical_xor(h > 0.5),
    "rsub": lambda h: 1 - h, "in-place": lambda h: h.clone().add_(1).mul_(2).clamp_(0, 1), "detach": lambda h: h * h.detach(),
    **{f"nn.{name}": Layer(getattr(nn, name)) for name in (
        "ELU", "CELU", "SELU", "GELU", "Softplus", "Hardswish", "Hardsigmoid", "Hardtanh", "Mish", "LogSigmoid", "Softsign", "Softshrink",
        "Hardshrink", "Tanhshrink", "PReLU", "ReLU6", "LeakyReLU", "SiLU", "Tanh", "Sigmoid", "GLU")},
    "nn.Threshold": Layer(lambda: nn.Threshold(0.1, 0.0)), "nn.Softmin": Layer(lambda: nn.Softmin(-1)),
}

REDUCTIONS = {
    "prod": lambda h: h.prod(-1, keepdim=True), "prod of everything": lambda h: h * (1 + h * 0.01).prod(),
    "cumprod": lambda h: h.cumprod(-1), "cumsum": lambda h: h.cumsum(-1), "cumsum of rows": lambda h: h.cumsum(0),
    "cummax": lambda h: h.cummax(-1).values, "cummin": lambda h: h.cummin(-1).values, "logcumsumexp": lambda h: h.logcumsumexp(-1),
    "logsumexp": lambda h: h.logsumexp(-1, keepdim=True), "std": lambda h: h.std(-1, keepdim=True),
    "var_mean": lambda h: sum(torch.var_mean(h, -1, keepdim=True)), "median": lambda h: h.median(-1, keepdim=True).values,
    "quantile": lambda h: h.quantile(0.3, -1, keepdim=True), "kthvalue": lambda h: h.kthvalue(3, -1, keepdim=True).values,
    "max": lambda h: h.max(-1, keepdim=True).values, "min": lambda h: h.min(-1).values[:, None], "amax": lambda h: h.amax(-1, keepdim=True),
    "amin": lambda h: h.amin(-1, keepdim=True), "max of everything": lambda h: h * h.max(), "min of everything": lambda h: h * h.min(),
    "aminmax": lambda h: h.aminmax(dim=-1, keepdim=True)[0], "argmin": lambda h: h + h.argmin(-1, keepdim=True),
    "argmax": lambda h: h + h.argmax(0), "argmax of everything": lambda h: h + h.argmax(), "any": lambda h: h * (h > 2).any(-1, keepdim=True),
    "all": lambda h: h * (h > -1).all(-1, keepdim=True), "any of everything": lambda h: h * (h > 1).any(),
    "count_nonzero": lambda h: h * (h > 0).sum(-1, keepdim=True), "diff": lambda h: h.diff(dim=-1),
    "norm 1": lambda h: h.norm(1, -1, keepdim=True), "norm inf": lambda h: h.norm(float("inf"), -1, keepdim=True),
    "norm 3": lambda h: h.norm(3, -1, keepdim=True), "normalize 1": lambda h: F.normalize(h, p=1), "normalize": F.normalize,
    "topk": lambda h: h.topk(4, -1).values, "topk smallest": lambda h: h.topk(3, 0, largest=False).values, "sort": lambda h: h.sort(-1).values,
    "sort descending": lambda h: h.sort(0, descending=True).values, "argsort": lambda h: h.gather(-1, h.argsort(-1)), "msort": torch.msort,
    "topk mask": lambda h: h.softmax(-1).masked_fill(h < h.topk(4, -1).values[:, -1:], 0.0),
    "searchsorted": lambda h: h + torch.searchsorted(EDGES, h.detach()), "bucketize": lambda h: h + torch.bucketize(h.detach(), EDGES, right=True),
    "isin": lambda h: h * torch.isin(h.argmax(-1, keepdim=True), torch.tensor([1, 2, 3])),
}

INDEXING = {
    "gather": lambda h: h.gather(-1, I12), "take_along_dim": lambda h: torch.take_along_dim(h, I12, -1),
    "take": lambda h: h * torch.take(h, torch.tensor([3, -1])).sum(), "scatter": lambda h: (h * 2).scatter(-1, I12, h[:, :2]),
    "scatter value": lambda h: h.scatter(-1, I12, 0.5), "scatter_add": lambda h: h.scatter_add(-1, I11, h[:, 4:6]),
    "scatter mean": lambda h: h.scatter_reduce(-1, I11, h[:, 4:6], "mean"), "scatter amax": lambda h: h.scatter_reduce(-1, I11, h[:, 4:6], "amax"),
    "index_add": lambda h: h.index_add(1, torch.tensor([1, 1, 2]), h[:, 4:7]), "index_copy": lambda h: h.index_copy(1, torch.tensor([1, 2]), h[:, 5:7]),
    "index_fill": lambda h: h.index_fill(1, torch.tensor([1, 2]), 0.0), "index_select": lambda h: h.index_select(1, torch.tensor([1, 2])),
    "index with -1": lambda h: h[:, torch.tensor([-1, -2])], "assign by mask": assigned(_set_mask), "assign columns": assigned(_set_columns),
    "assign values": assigned(_set_values), "masked_fill": lambda h: h.masked_fill(h > 0, 0.0), "where": lambda h: torch.where(h > 0, h, h * 2),
    "slice_scatter": lambda h: torch.slice_scatter(h, h[:, :2], 1, 3, 5), "select_scatter": lambda h: torch.select_scatter(h, h[:, 0], 1, 3),
    "step slice": lambda h: h[:, ::3], "one_hot": lambda h: h * F.one_hot(h.argmax(-1), WIDTH),
    "flip": lambda h: h.flip(-1), "flip two": lambda h: image(h).flip(1, 3), "fliplr": torch.fliplr, "roll": lambda h: h.roll(3, -1),
    "rot90": lambda h: torch.rot90(image(h), 1, (2, 3)), "tril": lambda h: image(h).tril(), "triu": lambda h: image(h).triu(1),
    "diagonal": lambda h: image(h).diagonal(dim1=2, dim2=3), "diagonal offset": lambda h: square(h).diagonal(1, 1, 2), "diag_embed": torch.diag_embed,
    "trace": lambda h: h * torch.trace(h[:4, :4]), "unfold": lambda h: h.unfold(1, 4, 2), "outer": lambda h: h * torch.outer(h[:, 0], h[0]),
    "kron": lambda h: torch.kron(h, torch.ones(1, 2)), "einsum": lambda h: torch.einsum("bij,bjk->bik", square(h), square(h)),
    "tensordot": lambda h: torch.tensordot(h, torch.ones(WIDTH, 3), 1), "cross": lambda h: torch.cross(h[:, :3], h[:, 3:6], -1),
    "meshgrid": lambda h: h + torch.meshgrid(torch.arange(4.0), torch.arange(16.0), indexing="ij")[1],
    "repeat_interleave": lambda h: h.repeat_interleave(2, -1), "tile": lambda h: h.tile(1, 2), "chunk": lambda h: torch.cat(h.chunk(4, -1)[::-1], -1),
    "tensor_split": lambda h: h.tensor_split(3, -1)[1], "movedim": lambda h: h.view(-1, 2, 8).movedim(1, 2), "expand_as": lambda h: h[:, :1].expand_as(h),
    "stack": lambda h: torch.dstack([torch.hstack([h, h]), torch.hstack([h, h * 2])]), "eye": lambda h: h @ torch.eye(WIDTH),
    "linspace": lambda h: h + torch.linspace(0, 1, WIDTH), "matrix_power": lambda h: torch.matrix_power(square(h), 3),
}

IMAGES = {
    "Conv3d": Layer(lambda: nn.Conv3d(2, 3, 2), (2, 2, 2, 2)), "Conv3d options": Layer(
        lambda: nn.Conv3d(2, 4, (3, 2, 3), stride=(1, 2, 1), padding=(2, 1, 1), dilation=(2, 1, 1), groups=2, bias=False), (2, 2, 2, 2)),
    "ConvTranspose3d": Layer(lambda: nn.ConvTranspose3d(2, 3, 2, 2), (2, 2, 2, 2)), "ConvTranspose3d options": Layer(
        lambda: nn.ConvTranspose3d(2, 4, 3, stride=(2, 1, 2), padding=1, output_padding=(1, 0, 1), groups=2), (2, 2, 2, 2)),
    "ConvTranspose1d": Layer(lambda: nn.ConvTranspose1d(2, 2, 3, 2), (2, 8)), "InstanceNorm3d": Layer(lambda: nn.InstanceNorm3d(2), (2, 2, 2, 2)),
    "BatchNorm3d": Layer(lambda: nn.BatchNorm3d(2), (2, 2, 2, 2)), "nn.ChannelShuffle": Layer(lambda: nn.ChannelShuffle(2), (4, 2, 2)),
    "conv same": Layer(lambda: nn.Conv2d(1, 2, 3, padding="same"), (1, 4, 4)),
    **{f"conv {mode}": Layer(lambda mode=mode: nn.Conv2d(1, 2, 3, padding=1, padding_mode=mode), (1, 4, 4)) for mode in ("reflect", "replicate", "circular")},
    "max_pool3d": lambda h: F.max_pool3d(volume(h), 2), "max_pool3d options": lambda h: F.max_pool3d(volume(h), 2, 1, 1, ceil_mode=True),
    "avg_pool3d": lambda h: F.avg_pool3d(volume(h), 2), "avg_pool3d options": lambda h: F.avg_pool3d(volume(h), 2, 1, 1, count_include_pad=False),
    "avg_pool1d": lambda h: F.avg_pool1d(h[:, None], 2), "lp_pool2d": lambda h: F.lp_pool2d(image(h), 2, 2),
    "adaptive_max_pool1d": lambda h: F.adaptive_max_pool1d(h[:, None], 5), "adaptive_max_pool2d": lambda h: F.adaptive_max_pool2d(image(h), 3),
    "adaptive_max_pool3d": lambda h: F.adaptive_max_pool3d(volume(h), (1, 2, 3)), "adaptive_avg_pool1d": lambda h: F.adaptive_avg_pool1d(h[:, None], 5),
    "adaptive_avg_pool3d": lambda h: F.adaptive_avg_pool3d(volume(h), (1, 2, 3)),
    "max_unpool2d": lambda h: F.max_unpool2d(*F.max_pool2d(image(h), 2, return_indices=True), 2),
    "grid_sample": lambda h: F.grid_sample(image(h), grid(h), align_corners=False),
    "grid_sample nearest": lambda h: F.grid_sample(image(h), grid(h) * 1.4, mode="nearest", align_corners=False),
    "grid_sample border": lambda h: F.grid_sample(image(h), grid(h) * 1.4, padding_mode="border", align_corners=True),
    "affine_grid": lambda h: F.grid_sample(image(h), F.affine_grid(h[:, :6].view(-1, 2, 3), (N, 1, 4, 4), align_corners=False), align_corners=False),
    "interpolate linear": lambda h: F.interpolate(h[:, None], scale_factor=2, mode="linear"), "interpolate 1d": lambda h: F.interpolate(h[:, None], scale_factor=2),
    "interpolate trilinear": lambda h: F.interpolate(volume(h), scale_factor=2, mode="trilinear"), "interpolate 3d": lambda h: F.interpolate(volume(h), scale_factor=2),
    "interpolate area": lambda h: F.interpolate(image(h), size=2, mode="area"),
    **{f"pad {mode}": (lambda h, mode=mode: F.pad(image(h), (1, 1, 2, 1), mode)) for mode in ("reflect", "replicate", "circular")},
    **{f"pad 1d {mode}": (lambda h, mode=mode: F.pad(h[:, None], (2, 3), mode)) for mode in ("reflect", "replicate", "circular")},
    **{f"pad 3d {mode}": (lambda h, mode=mode: F.pad(volume(h), (1, 2, 1, 1, 0, 1), mode)) for mode in ("reflect", "replicate", "circular")},
    "pixel_shuffle": lambda h: F.pixel_shuffle(h.view(-1, 4, 2, 2), 2), "pixel_unshuffle": lambda h: F.pixel_unshuffle(image(h), 2),
    "F.unfold": lambda h: F.unfold(image(h), 2), "F.fold": lambda h: F.fold(square(h), (4, 4), 2, stride=2),
    "local_response_norm": lambda h: F.local_response_norm(h.view(-1, 4, 2, 2), 2),
}

NOISE = {
    "rand": lambda h: h + torch.rand_like(h), "rand of a shape": lambda h: h + torch.rand(N, 1), "randn": lambda h: h + torch.randn(N, WIDTH),
    "reparameterised": lambda h: h[:, :8] + torch.randn_like(h[:, :8]) * torch.exp(0.5 * h[:, 8:]), "randint": lambda h: h + torch.randint(0, 5, (N, 1)),
    "bernoulli": lambda h: h * torch.bernoulli(torch.sigmoid(h.detach())), "gumbel_softmax": F.gumbel_softmax,
    "gumbel_softmax hard": lambda h: F.gumbel_softmax(h, hard=True), "normal": lambda h: h + torch.normal(torch.zeros(N, WIDTH), 1.0),
    "normal_": lambda h: h + torch.empty(N, 1).normal_(1.0, 0.5), "uniform_": lambda h: h + torch.empty(N, 1).uniform_(-1, 1),
    "randperm": lambda h: h[:, torch.randperm(WIDTH)], "multinomial": lambda h: h + torch.multinomial(h.softmax(-1), 1),
    "dropout2d": lambda h: F.dropout2d(h.view(-1, 4, 2, 2), 0.5), "fractional_max_pool2d": lambda h: F.fractional_max_pool2d(image(h), 2, output_size=2),
    "nn.RReLU": Layer(nn.RReLU), "nn.AlphaDropout": Layer(nn.AlphaDropout), "nn.Dropout3d": Layer(nn.Dropout3d, (2, 2, 2, 2)),
}

LAYERS = {
    "nn.Bilinear": Layer(lambda: _Same(nn.Bilinear(WIDTH, WIDTH, 5))), "nn.EmbeddingBag mean": Layer(lambda: _Bag("mean")),
    "nn.EmbeddingBag sum": Layer(lambda: _Bag("sum")), "nn.EmbeddingBag max": Layer(lambda: _Bag("max")), "nn.RMSNorm": Layer(lambda: nn.RMSNorm(WIDTH)),
    **{f"nn.{c}": Layer(lambda c=c: _Steps(getattr(nn, c)(4, 8)), (4, 4)) for c in ("LSTMCell", "GRUCell", "RNNCell")},
    "nn.TransformerEncoder": Layer(lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(4, 2, 8, 0.0, batch_first=True), 1), (4, 4)),
    "nn.TransformerDecoder": Layer(lambda: _Same(nn.TransformerDecoder(nn.TransformerDecoderLayer(4, 2, 8, 0.0, batch_first=True), 1)), (4, 4)),
    "weight_norm": Layer(lambda: parametrizations.weight_norm(nn.Linear(WIDTH, 10))), "spectral_norm": Layer(lambda: parametrizations.spectral_norm(nn.Linear(WIDTH, 10))),
    "orthogonal": Layer(lambda: parametrizations.orthogonal(nn.Linear(WIDTH, 10))),
    "cosine_similarity": lambda h: F.cosine_similarity(h[:, :8], h[:, 8:])[:, None], "pairwise_distance": lambda h: F.pairwise_distance(h[:, :8], h[:, 8:])[:, None],
    "cdist": lambda h: torch.cdist(square(h), square(h) + 1), "cdist with itself": lambda h: torch.cdist(h, h), "cdist 1": lambda h: torch.cdist(square(h), square(h) + 1, p=1.0),
    "F.bilinear": lambda h: F.bilinear(h[:, :4], h[:, 4:8], torch.ones(3, 4, 4)),
    "checkpoint": lambda h: torch.utils.checkpoint.checkpoint(torch.tanh, h, use_reentrant=False),
    "checkpoint reentrant": lambda h: torch.utils.checkpoint.checkpoint(torch.tanh, h, use_reentrant=True),
}


def _logits(h):
    return h[:, :10]


LOSSES = {
    "mse": lambda h: F.mse_loss(_logits(h), TARGET), "l1": lambda h: F.l1_loss(_logits(h), TARGET), "smooth l1": lambda h: F.smooth_l1_loss(_logits(h), TARGET),
    "huber": lambda h: F.huber_loss(_logits(h), TARGET), "bce": lambda h: F.binary_cross_entropy(_logits(h).sigmoid(), TARGET.sigmoid()),
    "bce with logits": lambda h: F.binary_cross_entropy_with_logits(_logits(h), TARGET.sigmoid(), pos_weight=torch.ones(10) * 2),
    "kl": lambda h: F.kl_div(_logits(h).log_softmax(-1), TARGET.softmax(-1), reduction="batchmean"),
    "kl of logs": lambda h: F.kl_div(_logits(h).log_softmax(-1), TARGET.log_softmax(-1), log_target=True, reduction="sum"),
    "poisson": lambda h: F.poisson_nll_loss(_logits(h), TARGET.abs()), "poisson full": lambda h: F.poisson_nll_loss(_logits(h), TARGET.abs() * 3, full=True),
    "gaussian nll": lambda h: F.gaussian_nll_loss(_logits(h), TARGET, F.softplus(_logits(h)) + 0.1), "hinge embedding": lambda h: F.hinge_embedding_loss(_logits(h), TARGET.sign()),
    "margin ranking": lambda h: F.margin_ranking_loss(_logits(h), TARGET, TARGET.sign()), "multi margin": lambda h: F.multi_margin_loss(_logits(h), LABELS),
    "multilabel margin": lambda h: F.multilabel_margin_loss(_logits(h), F.pad(LABELS[:, None], (0, 9), value=-1)),
    "multilabel soft margin": lambda h: F.multilabel_soft_margin_loss(_logits(h), (TARGET > 0).float()), "soft margin": lambda h: F.soft_margin_loss(_logits(h), TARGET.sign()),
    "cosine embedding": lambda h: F.cosine_embedding_loss(_logits(h), TARGET, torch.tensor([1.0, -1.0, 1.0, -1.0])),
    "triplet": lambda h: F.triplet_margin_loss(_logits(h), TARGET, TARGET.flip(0)), "cross entropy weighted": lambda h: F.cross_entropy(_logits(h), LABELS, weight=torch.arange(1.0, 11.0)),
    "cross entropy smoothed": lambda h: F.cross_entropy(_logits(h), LABELS, label_smoothing=0.1), "cross entropy ignoring": lambda h: F.cross_entropy(_logits(h), LABELS, ignore_index=1),
    "cross entropy of probabilities": lambda h: F.cross_entropy(_logits(h), TARGET.softmax(-1)),
    "nll 2d": lambda h: F.nll_loss(h.view(2, 8, 4).log_softmax(1), torch.tensor([[1, 2, 3, 1]] * 2)),
    "ctc": lambda h: F.ctc_loss(h.view(8, 2, 4).log_softmax(-1), torch.tensor([[1, 1, 2], [3, 2, 0]]), torch.tensor([8, 6]), torch.tensor([3, 2])),
}

FOURIER = {
    "neural operator": Layer(_Spectral, (2, 8)), "rotary positions": _rotary,
    "rfft": lambda h: torch.fft.rfft(h).abs(), "rfft real": lambda h: torch.fft.rfft(h).real, "fft": lambda h: torch.fft.fft(h).imag, "fft2": lambda h: torch.fft.fft2(image(h)).real,
    "irfft": lambda h: torch.fft.irfft(torch.fft.rfft(h) * 2, n=WIDTH), "rfft2 and back": lambda h: torch.fft.irfft2(torch.fft.rfft2(image(h), norm="ortho") * image(h)[..., :3], norm="ortho"),
    "ifft": lambda h: torch.fft.ifft(torch.fft.fft(h, dim=0) * torch.fft.fft(h, dim=0), dim=0).real, "fftshift": lambda h: torch.fft.fftshift(torch.fft.fft(h)).abs(),
    "view_as_real": lambda h: torch.view_as_real(torch.fft.rfft(h)), "fnet": lambda h: torch.fft.fft(torch.fft.fft(square(h), dim=-1), dim=-2).real,
    "stft": lambda h: torch.stft(h, 8, 4, return_complex=True, window=torch.hann_window(8)).abs(),
}

LINALG = {
    "inv": lambda h: torch.linalg.inv(well_conditioned(h)), "det": lambda h: torch.linalg.det(well_conditioned(h))[:, None],
    "slogdet": lambda h: torch.linalg.slogdet(well_conditioned(h))[1][:, None], "solve": lambda h: torch.linalg.solve(well_conditioned(h), square(h)),
    "cholesky": lambda h: torch.linalg.cholesky(square(h) @ square(h).mT + torch.eye(4)), "qr": lambda h: torch.linalg.qr(well_conditioned(h))[0],
    "svdvals": lambda h: torch.linalg.svdvals(square(h)), "matrix_exp": lambda h: torch.matrix_exp(square(h) * 0.1),
}

FAMILIES = {"maths": MATHS, "reductions": REDUCTIONS, "indexing": INDEXING, "images": IMAGES, "noise": NOISE, "layers": LAYERS,
            "losses": LOSSES, "fourier": FOURIER, "linalg": LINALG}


class CaseModel(nn.Module):
    """(4, 16) -> (4, 10): a linear layer, the cases on its output, and a linear layer on one number per row from each."""

    def __init__(self, cases):
        super().__init__()
        self.first, self.head = nn.Linear(WIDTH, WIDTH), nn.Linear(len(cases), 10)
        self.layers = nn.ModuleList(c.make() for c in cases if isinstance(c, Layer))
        self.cases = cases

    def forward(self, x):
        h, layers, columns = self.first(x), iter(self.layers), []
        for case in self.cases:
            y = next(layers)(h.view(-1, *case.shape)) if isinstance(case, Layer) else case(h)
            y = y.flatten(1) if y.dim() > 1 and y.shape[0] == len(x) else y.reshape(1, -1)
            weights = torch.cos(torch.arange(y.shape[1]) * 1.0)  # different for every element, so a swapped one shows
            columns.append((y * weights).sum(1, keepdim=True).expand(len(x), 1))
        return self.head(torch.cat(columns, 1))

# cases that must fail to export; they are left out of the GPU fixtures
UNSUPPORTED = {
    "fractional_max_pool2d", "spectral_norm", "orthogonal", "inv", "det", "slogdet", "solve", "cholesky", "qr", "svdvals",
    "matrix_exp",
}


def family_model(family: str, seed: int = 0) -> CaseModel:
    """Every supported case of a family in one model: one graph for the GPU checks (fixtures/ir/ops_<family>)."""
    torch.manual_seed(seed)
    return CaseModel([case for name, case in FAMILIES[family].items() if name not in UNSUPPORTED])


GPU_FAMILIES = [family for family, cases in FAMILIES.items() if not set(cases) <= UNSUPPORTED]
