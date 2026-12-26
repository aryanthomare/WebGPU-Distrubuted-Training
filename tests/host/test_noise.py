"""Random numbers a model draws in its forward pass (spec/ir.md: built from the dropout mask op): their statistics, and
that they follow the job's seed, the step and the place in the model."""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from host.exporter import ExportError, export
from host.interp import run_step

N = 20000


class Draw(nn.Module):
    """Its loss reads the drawn numbers back out: d loss / d w = the numbers."""

    def __init__(self, draw, size=N):
        super().__init__()
        self.w, self.draw = nn.Parameter(torch.zeros(1, size)), draw

    def forward(self, x):
        return self.w * self.draw(x)


def drawn(draw, seed=1, size=N, state=None):
    x = torch.zeros(1, size)
    res = export(Draw(draw, size), lambda out, y: out.sum(), x, torch.zeros(1))
    assert res.ir["version"] == 4
    new, _ = run_step(res.ir, {**res.weights, **res.consts}, {"x": x, "y": torch.zeros(1)}, {"lr": 1.0, "seed": seed}, state=state)
    return -new["w"][0]


def moments(v):
    v = v.double()
    return v.mean().item(), v.std().item(), ((v - v.mean()) ** 4).mean().item() / v.var().item() ** 2


DRAWS = {  # draw -> (mean, deviation, kurtosis)
    "randn": (lambda x: torch.randn(1, N), 0, 1, 3), "randn_like": (torch.randn_like, 0, 1, 3),
    "normal_": (lambda x: torch.empty(1, N).normal_(2.0, 0.5), 2, 0.5, 3), "torch.normal": (lambda x: torch.normal(x + 1, 2.0), 1, 2, 3),
    "rand": (lambda x: torch.rand(1, N), 0.5, math.sqrt(1 / 12), 1.8), "uniform_": (lambda x: torch.empty(1, N).uniform_(-1, 3), 1, 4 * math.sqrt(1 / 12), 1.8),
    "randint": (lambda x: torch.randint(-2, 3, (1, N)).float(), 0, math.sqrt(2), 1.7), "exponential_": (lambda x: torch.empty(1, N).exponential_(2.0), 0.5, 0.5, 9),
    "bernoulli of probabilities": (lambda x: torch.bernoulli(x + 0.3), 0.3, math.sqrt(0.21), 1 / 0.21 - 3),
}


@pytest.mark.parametrize("name", DRAWS)
def test_numbers_have_the_right_distribution(name):
    draw, mean, std, kurtosis = DRAWS[name]
    m, s, k = moments(drawn(draw))
    assert abs(m - mean) < 5 * std / math.sqrt(N)
    assert abs(s / std - 1) < 5 * math.sqrt((kurtosis - 1) / (4 * N))
    assert abs(k / kurtosis - 1) < (0.35 if kurtosis > 4 else 0.08)


def test_normal_numbers_have_no_repeats_across_draws_and_no_correlation():
    both = drawn(lambda x: torch.cat([torch.randn(1, N // 2), torch.randn(1, N // 2)], 1))
    a, b = both[: N // 2], both[N // 2 :]
    assert not torch.equal(a, b)
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 5 / math.sqrt(N / 2)
    assert abs(float(torch.corrcoef(torch.stack([a[1:], a[:-1]]))[0, 1])) < 5 / math.sqrt(N / 2)


def test_the_seed_and_the_step_change_the_numbers_and_nothing_else_does():
    state = {}
    first, second = drawn(torch.randn_like, state=state), drawn(torch.randn_like, state=state)
    assert torch.equal(first, drawn(torch.randn_like)) and not torch.equal(first, second)
    assert not torch.equal(first, drawn(torch.randn_like, seed=2))


def test_a_layer_called_twice_draws_twice():
    class Noise(nn.Module):
        def forward(self, x):
            return x + torch.randn_like(x)

    noise = Noise()
    v = drawn(lambda x: noise(x) - noise(x))
    assert abs(v.std().item() - math.sqrt(2)) < 0.05


def test_randperm_is_a_permutation_and_multinomial_follows_its_weights():
    perm = drawn(lambda x: torch.randperm(50).float()[None], size=50)
    assert sorted(perm.tolist()) == list(range(50)) and perm.tolist() != list(range(50))
    p = torch.tensor([0.1, 0.0, 0.6, 0.3])
    picks = drawn(lambda x: torch.multinomial(p.expand(N, 4), 1).float().view(1, N))
    assert torch.allclose(torch.bincount(picks.long(), minlength=4) / N, p, atol=0.02)
    both = drawn(lambda x: torch.multinomial(p.expand(N // 2, 4), 2).float().view(1, N)).view(-1, 2)
    assert (both[:, 0] != both[:, 1]).all()
    many = drawn(lambda x: torch.multinomial(p, N, replacement=True).float()[None])
    assert torch.allclose(torch.bincount(many.long(), minlength=4) / N, p, atol=0.02)


def test_gumbel_softmax_picks_with_the_softmax_probabilities():
    logits = torch.tensor([0.0, 1.0, 2.0])
    hard = drawn(lambda x: F.gumbel_softmax(logits + x.view(N, 1), hard=True).argmax(-1).float()[None])
    assert torch.allclose(torch.bincount(hard.long(), minlength=3) / N, logits.softmax(0), atol=0.02)


def test_too_wide_a_randint_is_refused():
    with pytest.raises(ExportError, match="randint"):
        drawn(lambda x: torch.randint(0, 100_000, (1, N)).float())
