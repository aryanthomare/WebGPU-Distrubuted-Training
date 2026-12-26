"""Models that exist for the tests: each uses a family of operations the exporter and the device support, so one graph
per family checks the exporter, the reference interpreter and the GPU kernels against each other."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Ops(nn.Module):
    """Basic maths: (N, 16) -> (N, 10)."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.head = nn.Linear(16, 32), nn.Linear(32, 32), nn.Linear(32, 10)

    def forward(self, x):
        h = self.a(x)
        h = h / torch.linalg.vector_norm(h, dim=-1, keepdim=True)              # root-mean-square style norms
        h = h / torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5).reciprocal()
        g = F.celu(h) + F.softsign(h) + F.logsigmoid(h)
        g = torch.maximum(g, h - 1) + torch.minimum(h.abs(), g.pow(3) + 2)
        g = g + torch.log(h.abs() + 1) + torch.expm1(0.1 * h) + (h * h + 1).pow(-1) + (h * h + 0.5) ** 0.75
        g = g + 0.1 * torch.fmod(h, 0.75) + F.pad(g, (1, -1))
        g = torch.where(g.isnan() | torch.eq(g, h), h, g)
        g = (g - g.mean()) / (g.std(-1, keepdim=True) + 0.1)
        g = self.b(g)
        return self.head(g / (1 + g.abs().amax(-1, keepdim=True)))


class _Image(nn.Module):
    """Image layers: (N, 64), seen as 1 x 8 x 8 pixels -> (N, 10)."""

    def __init__(self):
        super().__init__()
        self.stem, self.bn = nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8)
        self.pad, self.gn = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(8, 8, 3, groups=2)), nn.GroupNorm(2, 8)
        self.pools = nn.ModuleList([nn.MaxPool2d(3, 2, ceil_mode=True), nn.AvgPool2d(3, 2, ceil_mode=True),             # 4 x 4
                                    nn.MaxPool2d(3, 2, 1, ceil_mode=True), nn.AvgPool2d(3, 2, 1, ceil_mode=True)])       # 5 x 5
        self.up = nn.ConvTranspose2d(8, 6, 3, stride=2, padding=1, output_padding=1, groups=2)                           # 8 x 8
        self.norm = nn.InstanceNorm2d(6, affine=True)
        self.lines, self.adaptive = nn.Conv1d(6, 4, 3, stride=2, padding=1), nn.AdaptiveAvgPool2d(3)
        self.head = nn.Linear(9 * 4, 10)

    def forward(self, x):
        x = torch.relu(self.bn(self.stem(x.view(-1, 1, 8, 8))))
        x = torch.relu(self.gn(self.pad(x))) + x
        small, wide = self.pools[0](x) + self.pools[1](x), self.pools[2](x) + self.pools[3](x)
        x = self.norm(self.up(small)) + F.interpolate(wide[:, :6], size=(8, 8), mode="bilinear")
        x = x + F.interpolate(small[:, 2:], scale_factor=2)
        lines = self.lines(x.flatten(2))                                                                                 # 4 x 32
        x = self.adaptive(torch.cat([lines.view(-1, 1, 8, 16)[..., :8] * (k + 1) for k in range(3)] + [x[:, k:k + 1] for k in range(6)], 1))
        return self.head(x[:, :, :2, :2].flatten(1))


class _Llama(nn.Module):
    """A Llama-style block: root-mean-square norms, rotary positions, causal attention with dropout, a gated MLP."""

    def __init__(self, width=16, heads=2):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.gate, self.up, self.down = (nn.Linear(width, width, bias=False) for _ in range(3))

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = (p.view(n, t, self.heads, -1).transpose(1, 2) for p in self.qkv(self.n1(x)).chunk(3, -1))
        angles = torch.outer(torch.arange(t), torch.tensor([1.0, 0.1])).repeat(1, 2)
        turn = lambda a: a * angles.cos() + torch.cat([-a[..., 2:4], a[..., :2]], -1) * angles.sin()  # noqa: E731
        x = x + self.out(F.scaled_dot_product_attention(turn(q[..., :4]), turn(k[..., :4]), v, is_causal=True, dropout_p=0.1)
                         .transpose(1, 2).reshape(n, t, w))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class _Sequence(nn.Module):
    """Sequence layers: tokens (N, 16) -> (N, 16, 65)."""

    def __init__(self, width=16):
        super().__init__()
        self.embed = nn.Embedding(65, width, padding_idx=0)
        self.recurrent = nn.ModuleList([nn.RNN(width, width, batch_first=True), nn.GRU(width, width, batch_first=True),
                                        nn.LSTM(width, width // 2, bidirectional=True, batch_first=True)])
        self.llama = _Llama(width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, 2 * width, dropout=0.1, batch_first=True)
        self.head = nn.Linear(width, 65)

    def forward(self, idx):
        x = self.embed(idx)
        steps = x[:, ::4]  # 4 time steps: each one is some 50 graph nodes
        x = x + sum(layer(steps)[0] for layer in self.recurrent).repeat_interleave(4, 1)
        return self.head(self.encoder(self.llama(x)))


def _seeded(make):
    def build(seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        return make()
    return build


ops_zoo = _seeded(_Ops)
image_zoo = _seeded(_Image)
sequence_zoo = _seeded(_Sequence)
