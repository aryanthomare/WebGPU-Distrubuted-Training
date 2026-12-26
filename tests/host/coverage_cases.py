"""The coverage survey's 62 cases (docs/superpowers/specs/2026-12-25-pytorch-coverage-design.md): ordinary PyTorch models,
layers, activations and losses, each with an example batch."""
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv


@dataclass
class Case:
    model: Callable[[], nn.Module]
    x: torch.Tensor
    y: torch.Tensor
    loss: Callable = F.cross_entropy
    check: str | None = "update"  # what is compared with eager PyTorch: "update" (and the loss), "loss", or None (too big)


def lm(logits, y):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


def eager_update(model: nn.Module, loss, x, y, lr: float) -> tuple[dict[str, torch.Tensor], float]:
    """The parameters after one plain SGD step of ordinary PyTorch, and the loss."""
    names, params = zip(*model.named_parameters())
    value = loss(model(x), y)
    grads = torch.autograd.grad(value, params, allow_unused=True)
    return {n: (p if g is None else p - lr * g).detach() for n, p, g in zip(names, params, grads)}, value.item()


class Fn(nn.Module):
    """A model from a function of (self, x) and named submodules."""

    def __init__(self, fn, **modules):
        super().__init__()
        self.fn = fn
        for k, m in modules.items():
            setattr(self, k, m)

    def forward(self, x):
        return self.fn(self, x)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class Llama(nn.Module):
    """One Llama-style block: RMSNorm, rotary positions, grouped key/value heads, SwiGLU."""

    def __init__(self, d=32, heads=4, kv=2, block=16):
        super().__init__()
        self.heads, self.kv, self.hd = heads, kv, d // heads
        self.e = nn.Embedding(50, d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, n, False) for n in (d, kv * self.hd, kv * self.hd, d))
        self.n1, self.n2, self.n3 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.gate, self.up, self.down = nn.Linear(d, 64, False), nn.Linear(d, 64, False), nn.Linear(64, d, False)
        self.head = nn.Linear(d, 50, False)
        angle = torch.outer(torch.arange(block).float(), 1 / 10000 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        angle = torch.cat([angle, angle], -1)
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def rotate(self, x):
        a, b = x.chunk(2, -1)
        return x * self.cos + torch.cat([-b, a], -1) * self.sin

    def forward(self, idx):
        x = self.e(idx)
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = (m(y).view(B, T, -1, self.hd).transpose(1, 2) for m in (self.q, self.k, self.v))
        q, k = self.rotate(q), self.rotate(k)
        k, v = (t.repeat_interleave(self.heads // self.kv, 1) for t in (k, v))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        y = self.n2(x)
        return self.head(self.n3(x + self.down(F.silu(self.gate(y)) * self.up(y))))


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate, self.experts = nn.Linear(16, 4), nn.ModuleList(nn.Linear(16, 10) for _ in range(4))

    def forward(self, x):
        v, i = self.gate(x).topk(2, -1)
        w = torch.zeros(x.shape[0], 4).scatter(1, i, v.softmax(-1))
        return sum(w[:, k:k + 1] * e(x) for k, e in enumerate(self.experts))


def _unet(up):
    def forward(s, x):
        a = F.relu(s.g1(s.a(x)))
        b = F.relu(s.g2(s.b(F.max_pool2d(a, 2))))
        return s.out(torch.cat([s.up(b), a], 1)).mean((2, 3))
    after = 16 if isinstance(up(), nn.ConvTranspose2d) else 24
    return lambda: Fn(forward, a=nn.Conv2d(3, 8, 3, padding=1), g1=nn.GroupNorm(2, 8), b=nn.Conv2d(8, 16, 3, padding=1),
                      g2=nn.GroupNorm(4, 16), up=up(), out=nn.Conv2d(after, 10, 1))


def _graph_net(s, x):
    src, dst = torch.tensor([0, 1, 2, 3, 0]), torch.tensor([1, 2, 3, 0, 2])
    h = s.a(x)
    return s.b(F.relu(torch.zeros_like(h).index_add(0, dst, h[src])))


def _rnn(cls):
    return lambda: Fn(lambda s, x: s.h(s.r(s.e(x))[0]), e=nn.Embedding(50, 16), r=cls(16, 24, num_layers=2, batch_first=True),
                      h=nn.Linear(24, 50))


def _encoder(norm_first):
    def model():
        layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, norm_first=norm_first)
        return Fn(lambda s, x: s.h(s.t(s.e(x))), e=nn.Embedding(50, 32),
                  t=nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), h=nn.Linear(32, 50))
    return model


def _seq(*make):
    return lambda: nn.Sequential(*(m() for m in make))


def _std(s, x):
    return s.b((x - x.mean(-1, True)) / x.std(-1, keepdim=True) + s.a(x).amax(-1, True))


G = torch.Generator().manual_seed(0)
LABELS = lambda n: torch.randint(0, 10, (n,), generator=G)  # noqa: E731
IMAGES = {s: (torch.randn(2, 3, s, s, generator=G), LABELS(2)) for s in (8, 16, 64, 96, 224)}
TOKENS = torch.randint(0, 50, (2, 16), generator=G), torch.randint(0, 50, (2, 16), generator=G)
ROWS = torch.randn(4, 16, generator=G), LABELS(4)
TARGETS = torch.randn(4, 16, generator=G), torch.rand(4, 16, generator=G)

CASES: dict[str, Case] = {}
for name, size, check in [("alexnet", 224, None), ("vgg11", 64, None), ("vgg11_bn", 64, None), ("resnet18", 64, "loss"),
                          ("resnet50", 64, "loss"), ("squeezenet1_1", 64, "loss"), ("mobilenet_v2", 64, "loss"),
                          ("mobilenet_v3_small", 64, "loss"), ("efficientnet_b0", 64, "loss"), ("densenet121", 64, "loss"),
                          ("shufflenet_v2_x1_0", 64, "loss"), ("mnasnet1_0", 64, "loss"), ("regnet_y_400mf", 64, "loss"),
                          ("convnext_tiny", 64, "loss"), ("vit_b_16", 224, None), ("swin_t", 64, "loss"),
                          ("googlenet", 96, "loss")]:
    kw = {"aux_logits": False, "init_weights": False} if name == "googlenet" else {}
    CASES[name] = Case(lambda f=getattr(tv, name), kw=kw: f(weights=None, num_classes=10, **kw), *IMAGES[size], check=check)

CASES |= {
    "llama-style": Case(Llama, *TOKENS, lm),
    "encoder post-norm": Case(_encoder(False), *TOKENS, lm),
    "encoder pre-norm": Case(_encoder(True), *TOKENS, lm),
    "RNN": Case(_rnn(nn.RNN), *TOKENS, lm),
    "LSTM": Case(_rnn(nn.LSTM), *TOKENS, lm),
    "GRU": Case(_rnn(nn.GRU), *TOKENS, lm),
    "padded embedding": Case(lambda: Fn(lambda s, x: s.h(s.e(x).mean(1)), e=nn.Embedding(50, 16, padding_idx=0),
                                        h=nn.Linear(16, 10)), TOKENS[0], LABELS(2)),
    "Conv1d": Case(_seq(lambda: nn.Conv1d(3, 8, 5, stride=2), nn.ReLU, lambda: nn.MaxPool1d(2), nn.Flatten,
                        lambda: nn.Linear(56, 10)), torch.randn(2, 3, 32, generator=G), LABELS(2)),
    "Conv3d": Case(_seq(lambda: nn.Conv3d(1, 4, 3), nn.ReLU, lambda: nn.MaxPool3d(2), nn.Flatten, lambda: nn.Linear(108, 10)),
                   torch.randn(2, 1, 8, 8, 8, generator=G), LABELS(2)),
    "UNet transposed": Case(_unet(lambda: nn.ConvTranspose2d(16, 8, 2, 2)), *IMAGES[16]),
    "UNet nearest": Case(_unet(lambda: nn.Upsample(scale_factor=2)), *IMAGES[16]),
    "UNet bilinear": Case(_unet(lambda: nn.Upsample(scale_factor=2, mode="bilinear")), *IMAGES[16]),
    "InstanceNorm": Case(_seq(lambda: nn.Conv2d(3, 8, 3), lambda: nn.InstanceNorm2d(8, affine=True), lambda: nn.AdaptiveAvgPool2d(2),
                              nn.Flatten, lambda: nn.Linear(32, 10)), *IMAGES[16]),
    "adaptive pool 7 to 3": Case(_seq(lambda: nn.Conv2d(3, 8, 2), lambda: nn.AdaptiveAvgPool2d(3), nn.Flatten,
                                      lambda: nn.Linear(72, 10)), *IMAGES[8]),
    "BatchNorm1d": Case(_seq(lambda: nn.Linear(16, 32), lambda: nn.BatchNorm1d(32), nn.ReLU, lambda: nn.Linear(32, 10)), *ROWS),
    "reflection pad": Case(_seq(lambda: nn.ReflectionPad2d(1), lambda: nn.Conv2d(3, 4, 3), nn.Flatten, lambda: nn.Linear(256, 10)),
                           *IMAGES[8]),
    "pixel shuffle": Case(_seq(lambda: nn.Conv2d(3, 16, 3), lambda: nn.PixelShuffle(2), nn.Flatten, lambda: nn.Linear(576, 10)),
                          *IMAGES[8]),
    "GLU": Case(_seq(lambda: nn.Linear(16, 32), nn.GLU, lambda: nn.Linear(16, 10)), *ROWS),
    "topk mixture": Case(MoE, *ROWS),
    "graph network": Case(lambda: Fn(_graph_net, a=nn.Linear(16, 16), b=nn.Linear(16, 10)), *ROWS),
    "noise layer": Case(lambda: Fn(lambda s, x: s.b(s.a(x) + torch.randn_like(x)), a=nn.Linear(16, 16), b=nn.Linear(16, 10)), *ROWS,
                        check=None),
    "cumsum": Case(lambda: Fn(lambda s, x: s.b(torch.cumsum(s.a(x), -1)), a=nn.Linear(16, 16), b=nn.Linear(16, 10)), *ROWS),
    "einsum": Case(lambda: Fn(lambda s, x: torch.einsum("bi,ij,bj->bj", x, s.a.weight, x), a=nn.Linear(16, 16)), *ROWS),
    "amax and std": Case(lambda: Fn(_std, a=nn.Linear(16, 16), b=nn.Linear(16, 10)), *ROWS),
    "FFT": Case(lambda: Fn(lambda s, x: s.b(torch.fft.fft(s.a(x)).real), a=nn.Linear(16, 16), b=nn.Linear(16, 10)), *ROWS),
    "label smoothing": Case(lambda: nn.Linear(16, 10), *ROWS, lambda a, b: F.cross_entropy(a, b, label_smoothing=0.1)),
    "ignore_index": Case(lambda: nn.Linear(16, 10), *ROWS, lambda a, b: F.cross_entropy(a, b, ignore_index=0)),
}
ACTIVATIONS = [nn.SiLU, nn.Mish, nn.PReLU, nn.SELU, nn.Softsign, nn.Hardsigmoid, nn.LogSigmoid, nn.CELU,
               lambda: nn.Softmax(-1), lambda: nn.Threshold(0.1, 0.0)]
CASES |= {type(a()).__name__: Case(_seq(lambda: nn.Linear(16, 16), a, lambda: nn.Linear(16, 10)), *ROWS) for a in ACTIVATIONS}
LOSSES = {"mse": F.mse_loss, "l1": F.l1_loss, "smooth_l1": F.smooth_l1_loss, "huber": F.huber_loss,
          "bce_logits": F.binary_cross_entropy_with_logits, "bce": lambda a, b: F.binary_cross_entropy(a.sigmoid(), b),
          "kl_div": lambda a, b: F.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="batchmean"),
          "cosine": lambda a, b: 1 - F.cosine_similarity(a, b).mean()}
CASES |= {n: Case(_seq(lambda: nn.Linear(16, 16), nn.ReLU, lambda: nn.Linear(16, 16)), *TARGETS, f) for n, f in LOSSES.items()}
