"""The proof-of-concept model and data: a 3-arm spiral and a small MLP."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_spiral(n_per_class: int = 300, classes: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    r = torch.linspace(0.0, 1.0, n_per_class).repeat(classes)
    k = torch.arange(classes).repeat_interleave(n_per_class)
    theta = 4.0 * k + 4.0 * r + 0.2 * torch.randn(classes * n_per_class, generator=g)
    x = torch.stack([r * torch.sin(theta), r * torch.cos(theta)], dim=1).to(torch.float32)
    perm = torch.randperm(classes * n_per_class, generator=g)
    return x[perm].contiguous(), k[perm].to(torch.int64)


def spiral_mlp(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 3))


def spiral_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, y)
