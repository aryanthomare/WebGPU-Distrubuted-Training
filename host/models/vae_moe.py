"""Two small MNIST models: a variational autoencoder (random numbers in the training step) and a mixture of experts
(top-k routing)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from host.models.mnist import load_mnist

LATENT = 16


class VAE(nn.Module):
    """(N, 784) -> (N, 784 + 2 * LATENT): the picture's logits, then the latents' mean and log-variance."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 16, 3, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                    nn.Flatten(), nn.Linear(32 * 49, 2 * LATENT))
        self.decode = nn.Sequential(nn.Linear(LATENT, 32 * 49), nn.SiLU(), nn.Unflatten(1, (32, 7, 7)), nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Flatten())

    def forward(self, x):
        mean, log_var = self.encode(x).chunk(2, -1)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * log_var) if self.training else mean
        return torch.cat([self.decode(z), mean, log_var], -1)


def vae_loss(out: torch.Tensor, picture: torch.Tensor) -> torch.Tensor:
    """The negative evidence lower bound, per pixel."""
    logits, mean, log_var = out.split([784, LATENT, LATENT], -1)
    kl = 0.5 * (mean.pow(2) + log_var.exp() - 1 - log_var).sum(-1)
    return F.binary_cross_entropy_with_logits(logits, picture) + kl.mean() / 784


class Mixture(nn.Module):
    """Every row goes through its `top` best of `experts` small networks, weighted by a learned gate."""

    def __init__(self, experts: int = 8, top: int = 2, width: int = 64):
        super().__init__()
        self.first, self.gate, self.top = nn.Sequential(nn.Linear(784, width), nn.ReLU()), nn.Linear(width, experts), top
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width)) for _ in range(experts))
        self.head = nn.Linear(width, 10)

    def gates(self, h):
        best, which = self.gate(h).topk(self.top, -1)
        return torch.zeros(len(h), len(self.experts)).scatter(-1, which, best.softmax(-1))

    def forward(self, x):
        h = self.first(x)
        outs = torch.stack([e(h) for e in self.experts], 1)
        return self.head(h + (self.gates(h).unsqueeze(-1) * outs).sum(1))


def load_pictures() -> tuple[torch.Tensor, torch.Tensor]:
    x, _ = load_mnist()
    return x, x


def mnist_vae(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return VAE()


def mnist_moe(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return Mixture()
