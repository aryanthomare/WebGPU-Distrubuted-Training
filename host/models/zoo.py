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


def _seeded(make):
    def build(seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        return make()
    return build


ops_zoo = _seeded(_Ops)
