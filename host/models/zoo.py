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


def _seeded(make):
    def build(seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        return make()
    return build


ops_zoo = _seeded(_Ops)
image_zoo = _seeded(_Image)
