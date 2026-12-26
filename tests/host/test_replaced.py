"""host/exporter/replaced.py and complexes.py: the plain versions against PyTorch's own functions, option by option,
values and gradients."""
import pytest
import torch
import torch.nn.functional as F

from host.exporter.complexes import FUNCTIONS as COMPLEX
from host.exporter.complexes import Pair
from host.exporter.replaced import FUNCTIONS
from host.exporter.rewrites import UnsupportedModel

G = torch.Generator().manual_seed(0)
IMAGE, GRID = torch.randn(2, 3, 5, 4, generator=G), torch.rand(2, 6, 7, 2, generator=G) * 3 - 1.5
VOLUME, GRID3 = torch.randn(2, 2, 3, 4, 5, generator=G), torch.rand(2, 2, 3, 4, 3, generator=G) * 3 - 1.5
A, B, WEIGHT = torch.randn(5, 4, generator=G), torch.randn(6, 4, generator=G), torch.randn(9, 4, generator=G)
BAGS, LOGITS, TARGET = torch.randint(0, 9, (5, 3), generator=G), torch.randn(5, 4, generator=G), torch.rand(5, 4, generator=G)
LABELS = torch.tensor([0, 3, 1, 1, 2])
LOG_P = torch.randn(12, 3, 5, generator=G).log_softmax(-1)
CTC = (torch.tensor([[1, 1, 2, 4], [3, 2, 0, 0], [4, 0, 0, 0]]), torch.tensor([12, 9, 7]), torch.tensor([4, 2, 0]))
SHORT = (torch.tensor([[1, 1, 2, 4]] * 3), torch.tensor([12, 3, 12]), torch.tensor([4, 4, 4]))  # the second can't fit: infinite

CASES = [
    *[(F.grid_sample, (IMAGE, GRID), dict(mode=m, padding_mode=p, align_corners=a)) for m in ("bilinear", "nearest")
      for p in ("zeros", "border", "reflection") for a in (False, True)],
    (F.grid_sample, (VOLUME, GRID3), dict(align_corners=False)), (F.grid_sample, (VOLUME, GRID3), dict(mode="nearest", align_corners=True)),
    *[(torch.cdist, (A, B), dict(p=p)) for p in (1.0, 2.0, 3.0, float("inf"))], (torch.cdist, (A, A.clone()), {}),
    (F.bilinear, (A, B[:5], torch.randn(3, 4, 4, generator=G), torch.randn(3, generator=G)), {}),
    *[(F.embedding_bag, (BAGS, WEIGHT), dict(mode=m, padding_idx=p)) for m in ("sum", "mean", "max") for p in (None, int(BAGS[0, 0]))],
    (F.embedding_bag, (BAGS, WEIGHT), dict(mode="sum", per_sample_weights=torch.rand(5, 3, generator=G))),
    *[(F.binary_cross_entropy_with_logits, (LOGITS, TARGET), dict(pos_weight=torch.arange(1.0, 5), reduction=r, weight=w))
      for r in ("mean", "sum", "none") for w in (None, TARGET + 1)],
    *[(F.gaussian_nll_loss, (LOGITS, TARGET, TARGET[:, :1] - 0.2 if k else TARGET), dict(full=bool(k), reduction=r)) for k, r in ((0, "mean"), (1, "sum"), (1, "none"))],
    *[(F.multi_margin_loss, (LOGITS, LABELS), dict(p=p, margin=m, weight=w, reduction="sum")) for p, m, w in ((1, 1.0, None), (2, 0.5, torch.arange(1.0, 5)))],
    (F.multilabel_margin_loss, (LOGITS, torch.tensor([[0, 2, -1, 1], [3, -1, 0, 0], [-1, 0, 0, 0], [0, 1, 2, 3], [1, 0, 3, -1]])), dict(reduction="none")),
    *[(F.ctc_loss, (LOG_P, *CTC), dict(reduction=r)) for r in ("mean", "sum", "none")], (F.ctc_loss, (LOG_P, *SHORT), dict(zero_infinity=True)),
    (F.ctc_loss, (LOG_P, *CTC), dict(blank=3)),
    *[(F.pad, (IMAGE, pad), dict(mode="circular")) for pad in ((1, 2, 0, 5), (4, 0, 1, 1))],
]


@pytest.mark.parametrize("k", range(len(CASES)), ids=[f"{f.__name__}-{k}" for k, (f, _, _) in enumerate(CASES)])
def test_the_plain_version_equals_pytorchs(k):
    func, args, options = CASES[k]

    def run(f):
        leaves = [a.clone().requires_grad_() if isinstance(a, torch.Tensor) and a.is_floating_point() and a is not TARGET else a for a in args]
        if func is F.ctc_loss:  # torch's gradient is the right one only behind a log_softmax, which it takes for granted
            leaves[0] = leaves[0].detach().requires_grad_()
            out = f(leaves[0].log_softmax(-1), *leaves[1:], **options)
        else:
            out = f(*leaves, **options)
        (out * torch.cos(torch.arange(out.numel()) * 1.0).view(out.shape)).sum().backward()
        return [out.detach(), *[torch.zeros(()) if a.grad is None else a.grad for a in leaves if isinstance(a, torch.Tensor) and a.requires_grad]]
    for got, want in zip(run(FUNCTIONS[func]), run(func)):
        assert torch.allclose(got, want, atol=3e-5, rtol=3e-5)


X, Z = torch.randn(3, 6, 8, generator=G), torch.randn(3, 6, 5, 2, generator=G)
C = torch.view_as_complex(Z)
WAVE = torch.randn(2, 40, generator=G)
FOURIER = [
    *[(f, X, dict(n=n, norm=norm)) for f in (torch.fft.fft, torch.fft.rfft, torch.fft.ifft) for n in (None, 5, 11) for norm in (None, "ortho", "forward")],
    *[(f, C, dict(n=n, norm=norm)) for f in (torch.fft.fft, torch.fft.ifft, torch.fft.irfft) for n in (None, 7, 12) for norm in (None, "ortho")],
    (torch.fft.fft, C, dict(dim=0)), (torch.fft.fftn, X, {}), (torch.fft.ifftn, C, dict(s=(4, 6))), (torch.fft.fft2, X, dict(s=(3, 10))),
    (torch.fft.rfftn, X, dict(dim=(0, 2))), (torch.fft.irfftn, C, dict(s=(6, 9), norm="forward")), (torch.fft.irfft2, C, {}), (torch.fft.rfft2, X, dict(norm="ortho")),
    *[(torch.stft, WAVE, dict(n_fft=8, return_complex=True, **o)) for o in ({"window": torch.hann_window(8)}, {"hop_length": 3, "window": torch.ones(6), "win_length": 6},
      {"center": False, "normalized": True, "window": torch.ones(8)}, {"onesided": False, "pad_mode": "constant", "window": torch.ones(8)})],
]


@pytest.mark.parametrize("k", range(len(FOURIER)), ids=[f"{f.__name__}-{k}" for k, (f, _, _) in enumerate(FOURIER)])
def test_fourier_transforms_equal_pytorchs(k):
    func, x, options = FOURIER[k]
    got = COMPLEX[func](Pair(Z[..., 0], Z[..., 1]) if x.is_complex() else x, **options)
    want = func(x, **options)
    got = torch.complex(*got.parts) if isinstance(got, Pair) else got
    assert got.shape == want.shape and torch.allclose(got, want, atol=1e-5 * want.abs().max().item())


OTHER = torch.view_as_complex(torch.randn(3, 6, 5, 2, generator=G))
ARITHMETIC = {
    "add": lambda a, b: a + b, "radd": lambda a, b: 2.0 + a, "sub": lambda a, b: a - b, "rsub": lambda a, b: 1 - a, "mul": lambda a, b: a * b,
    "real tensor times": lambda a, b: torch.arange(5.0) * a, "imaginary number": lambda a, b: a * 1j, "div": lambda a, b: a / b, "div by real": lambda a, b: a / 3.0,
    "conj": lambda a, b: a.conj() * b, "matmul": lambda a, b: a @ b.transpose(-1, -2), "einsum": lambda a, b: torch.einsum("nij,nkj->nik", a, b),
    "exp": lambda a, b: torch.exp(a), "abs": lambda a, b: a.abs(), "angle": lambda a, b: torch.angle(a), "cat": lambda a, b: torch.cat([a, b], 1),
    "stack and sum": lambda a, b: torch.stack([a, b]).sum(0), "slices": lambda a, b: a[:, 1:3, None], "neg": lambda a, b: -a.reshape(3, -1), "chunk": lambda a, b: a.chunk(2, 1)[1],
}


@pytest.mark.parametrize("name", ARITHMETIC)
def test_complex_arithmetic_equals_pytorchs(name):
    split = lambda z: Pair(z.real.clone(), z.imag.clone())  # noqa: E731
    got, want = ARITHMETIC[name](split(C), split(OTHER)), ARITHMETIC[name](C, OTHER)
    got = torch.complex(*got.parts) if isinstance(got, Pair) else got
    assert got.shape == want.shape and torch.allclose(got, want, atol=1e-5)


def test_what_a_pair_cannot_do_is_named():
    z = Pair(Z[..., 0], Z[..., 1])
    for wrong in (lambda: torch.sigmoid(z), lambda: z.cumsum(0), lambda: z.to(torch.float32), lambda: COMPLEX[torch.fft.fft](torch.zeros(1, 5000))):
        with pytest.raises(UnsupportedModel, match="not supported"):
            wrong()
