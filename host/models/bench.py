"""The performance benchmark model: the MLP half of nanoGPT's shakespeare_char layers, on rows of (sequences x
characters, width). It measures speed, not learning (docs/superpowers/specs/2026-11-10-performance-design.md)."""
import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x):
        return x + self.down(nn.functional.gelu(self.up(x)))  # residual add, as in a transformer layer


def bench_mlp(seed: int = 0, width: int = 384, hidden: int = 1536, classes: int = 65, blocks: int = 2) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(*[_Block(width, hidden) for _ in range(blocks)], nn.Linear(width, classes))
