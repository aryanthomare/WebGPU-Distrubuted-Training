"""Complex numbers while tracing: a pair of real tensors, and torch.fft on them as multiplications by constant cosine and
sine matrices (their cost grows with the square of the length)."""
import math

import torch

from host.exporter.rewrites import UnsupportedModel, constant

# applied to the real and the imaginary part alike
PARTWISE = {"reshape", "view", "permute", "transpose", "movedim", "moveaxis", "swapaxes", "flatten", "unflatten", "unsqueeze", "squeeze",
            "expand", "repeat", "tile", "flip", "roll", "narrow", "select", "index_select", "chunk", "split", "unbind", "cat", "concat",
            "stack", "sum", "mean", "clone", "contiguous", "detach", "neg", "tril", "triu", "fftshift", "ifftshift", "T", "mT"}
BILINEAR = {"mul", "multiply", "matmul", "mm", "bmm", "einsum", "tensordot", "outer"}


def _parts(v, k):
    """v with every Pair in it replaced by its part k (a plain number or tensor is its own real part)."""
    if isinstance(v, (list, tuple)):
        return type(v)(_parts(x, k) for x in v)
    return v.parts[k] if isinstance(v, Pair) else v


def pair(v):
    if isinstance(v, Pair):
        return v
    if isinstance(v, complex):
        return Pair(torch.tensor(v.real), torch.tensor(v.imag))
    if isinstance(v, torch.Tensor) and v.is_complex():
        if type(v) is not torch.Tensor:
            raise UnsupportedModel("a complex parameter or buffer is not supported; keep its real and imaginary parts and use torch.view_as_complex")
        return Pair(constant(lambda: v.detach().real.contiguous().clone()), constant(lambda: v.detach().imag.contiguous().clone()))
    v = v if isinstance(v, torch.Tensor) else torch.tensor(float(v))
    return Pair(v, torch.zeros_like(v))


def root(square):
    """The square root, with a gradient of 0 at 0: what torch gives a distance or a complex size of 0."""
    zero = square == 0
    return square.masked_fill(zero, 1.0).sqrt().masked_fill(zero, 0.0)


class Pair:
    def __init__(self, re, im):
        self.parts = (re, im)

    real, imag = property(lambda self: self.parts[0]), property(lambda self: self.parts[1])
    shape, ndim, device = (property(lambda self, name=name: getattr(self.parts[0], name)) for name in ("shape", "ndim", "device"))
    dtype = torch.complex64

    def __len__(self):
        return len(self.parts[0])

    def __getitem__(self, at):
        return Pair(self.parts[0][at], self.parts[1][at])

    def __setitem__(self, at, value):
        value = pair(value)
        for part, v in zip(self.parts, value.parts):
            part[at] = v

    def __getattr__(self, name):  # x.abs() as torch.abs(x), and so on
        if name in ("T", "mT"):
            return Pair(*(getattr(p, name) for p in self.parts))
        if name in ("dim", "size", "numel"):
            return getattr(self.parts[0], name)
        if name.startswith("__") or not hasattr(torch.Tensor, name):
            raise AttributeError(name)
        return lambda *args, **kwargs: apply(getattr(torch.Tensor, name), (self, *args), kwargs)

    __torch_function__ = classmethod(lambda cls, func, types, args=(), kwargs=None: apply(func, args, kwargs or {}))


for _name in ("add", "sub", "mul", "truediv", "matmul"):
    setattr(Pair, f"__{_name}__", lambda a, b, name=_name: apply(getattr(torch.Tensor, name.removeprefix("true")), (a, b), {}))
    setattr(Pair, f"__r{_name}__", lambda a, b, name=_name: apply(getattr(torch.Tensor, name.removeprefix("true")), (pair(b), a), {}))
Pair.__neg__ = lambda a: Pair(-a.real, -a.imag)


def apply(func, args, kwargs):
    """torch's `func` with Pairs among its arguments."""
    name = func.__name__.strip("_").removeprefix("fft_")
    name = {"rmul": "mul", "div": "truediv", "divide": "truediv", "true_divide": "truediv", "absolute": "abs", "conj_physical": "conj",
            "resolve_conj": "clone", "subtract": "sub", "to": "clone"}.get(name, name)
    if func.__name__ == "to" and any(isinstance(v, torch.dtype) and not v.is_complex for v in (*args, *kwargs.values())):
        raise UnsupportedModel("a complex tensor turned into a real type is not supported; use .real")
    if name in PARTWISE:
        if name == "clone":
            args, kwargs = args[:1], {}
        if name in ("cat", "concat", "stack"):
            args = ([pair(v) for v in args[0]], *args[1:])
        part = getattr(torch.Tensor, name, None) or getattr(torch, name, None) or getattr(torch.fft, name)
        re, im = (part(*_parts(args, k), **kwargs) for k in (0, 1))
        return tuple(Pair(a, b) for a, b in zip(re, im)) if isinstance(re, (list, tuple)) else Pair(re, im)
    if name in BILINEAR:
        head = args[:1] if name == "einsum" else ()
        a, b, *rest = args[len(head):]
        product = lambda x, y: getattr(torch, name)(*head, x, y, *rest, **kwargs)  # noqa: E731
        if not isinstance(b, Pair) and not (isinstance(b, complex) or isinstance(b, torch.Tensor) and b.is_complex()):
            return Pair(product(a.real, b), product(a.imag, b))
        a, b = pair(a), pair(b)
        return Pair(product(a.real, b.real) - product(a.imag, b.imag), product(a.real, b.imag) + product(a.imag, b.real))
    if name in ("add", "sub", "rsub"):
        a, b = (pair(v) for v in (args[:2] if name != "rsub" else args[1::-1]))
        return Pair(*(x + y if name == "add" else x - y for x, y in zip(a.parts, b.parts)))
    if name == "truediv":
        a, b = args
        if not isinstance(b, Pair):
            return Pair(a.real / b, a.imag / b)
        size = b.real * b.real + b.imag * b.imag
        top = pair(a) * Pair(b.real, -b.imag)
        return Pair(top.real / size, top.imag / size)
    a = args[0]
    one = {"abs": lambda: root(a.real * a.real + a.imag * a.imag), "angle": lambda: torch.atan2(a.imag, a.real), "conj": lambda: Pair(a.real, -a.imag),
           "real": lambda: a.real, "imag": lambda: a.imag, "view_as_real": lambda: torch.stack(a.parts, -1), "is_complex": lambda: True,
           "exp": lambda: Pair(a.real.exp() * a.imag.cos(), a.real.exp() * a.imag.sin())}.get(name)
    if one is None:
        raise UnsupportedModel(f"{name} of a complex tensor is not supported")
    return one()


def _turns(rows, cols, n):
    """cos and sin of 2 pi row * col / n."""
    if len(rows) * len(cols) > 2**24:
        raise UnsupportedModel(f"a Fourier transform of length {n} is not supported (up to 4,096; its cost grows with the square)")
    angle = 2 * math.pi * ((rows[:, None] * cols) % n).double() / n
    return angle.cos().float(), angle.sin().float()


def _along(x, dim, matrix):
    y = x.movedim(dim, -1)
    return (y.reshape(-1, y.shape[-1]) @ matrix.t()).view(*y.shape[:-1], matrix.shape[0]).movedim(-1, dim)


def _scale(n, norm, inverse):
    return {"ortho": n ** -0.5, "backward": 1 / n if inverse else 1.0, "forward": 1.0 if inverse else 1 / n}[norm or "backward"]


def _dft(x, n, dim, norm, *, inverse=False, half=False):
    n = x.shape[dim] if n is None else n
    x = x.narrow(dim, 0, min(n, x.shape[dim]))  # longer is cut; shorter counts as padded with zeros
    scale, used = _scale(n, norm, inverse), x.shape[dim]
    cos, sin = constant(lambda: [m * scale for m in _turns(torch.arange(n // 2 + 1 if half else n), torch.arange(used), n)])
    sin = sin if inverse else constant(lambda: -sin)
    if not isinstance(x, Pair):
        return Pair(_along(x, dim, cos), _along(x, dim, sin))
    return Pair(_along(x.real, dim, cos) - _along(x.imag, dim, sin), _along(x.real, dim, sin) + _along(x.imag, dim, cos))


def _irfft(x, n, dim, norm):
    x = pair(x)
    n = 2 * (x.shape[dim] - 1) if n is None else n
    x = x.narrow(dim, 0, min(n // 2 + 1, x.shape[dim]))

    def matrices():
        k = torch.arange(x.shape[dim])
        twice = torch.where((k == 0) | (2 * k == n), 1.0, 2.0) * _scale(n, norm, True)  # the bins left out mirror these
        return [m * twice for m in _turns(torch.arange(n), k, n)]
    cos, sin = constant(matrices)
    return _along(x.real, dim, cos) - _along(x.imag, dim, sin)


def _dims(x, s, dim):
    dims = list(dim) if dim is not None else list(range(-(len(s) if s is not None else x.dim()), 0))
    return dims, list(s) if s is not None else [None] * len(dims)


def _fftn(inverse, last=None):
    def transform(x, s=None, dim=last, norm=None):
        dims, sizes = _dims(x, s, dim)
        for d, n in zip(dims, sizes):
            x = _dft(x, n, d, norm, inverse=inverse)
        return x
    return transform


def _rfftn(last=None):
    def transform(x, s=None, dim=last, norm=None):
        dims, sizes = _dims(x, s, dim)
        x = _dft(x, sizes[-1], dims[-1], norm, half=True)
        for d, n in zip(dims[:-1], sizes[:-1]):
            x = _dft(x, n, d, norm)
        return x
    return transform


def _irfftn(last=None):
    def transform(x, s=None, dim=last, norm=None):
        dims, sizes = _dims(x, s, dim)
        for d, n in zip(dims[:-1], sizes[:-1]):
            x = _dft(x, n, d, norm, inverse=True)
        return _irfft(x, sizes[-1], dims[-1], norm)
    return transform


def _stft(x, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect", normalized=False, onesided=None,
          return_complex=None, align_to_window=None):
    win_length = win_length or n_fft
    if align_to_window is not None or isinstance(x, Pair):
        raise UnsupportedModel("stft with align_to_window, or of a complex signal, is not supported")
    if center:
        shape = x.shape
        x = torch.nn.functional.pad(x.reshape(1, -1, shape[-1]), (n_fft // 2, n_fft // 2), pad_mode).view(*shape[:-1], -1)
    frames = x.unfold(-1, n_fft, hop_length or n_fft // 4)
    window = torch.ones(win_length) if window is None else window
    before = (n_fft - win_length) // 2
    frames = frames * torch.nn.functional.pad(window, (before, n_fft - win_length - before))
    out = _dft(frames, None, -1, "ortho" if normalized else None, half=onesided is not False).transpose(-1, -2)
    return out if return_complex else torch.stack(out.parts, -1)


def _filled(original):
    def make(*size, dtype=None, **options):  # a complex tensor of zeros to write into
        if dtype not in (torch.complex64, torch.cfloat):
            return original(*size, dtype=dtype, **options)
        return Pair(original(*size, **options), torch.zeros(*size, **options) if original is not torch.zeros_like else original(*size, **options))
    return make


FUNCTIONS = {
    torch.fft.fft: lambda x, n=None, dim=-1, norm=None: _dft(x, n, dim, norm), torch.fft.ifft: lambda x, n=None, dim=-1, norm=None: _dft(x, n, dim, norm, inverse=True),
    torch.fft.rfft: lambda x, n=None, dim=-1, norm=None: _dft(x, n, dim, norm, half=True), torch.fft.irfft: lambda x, n=None, dim=-1, norm=None: _irfft(x, n, dim, norm),
    torch.fft.fft2: _fftn(False, (-2, -1)), torch.fft.ifft2: _fftn(True, (-2, -1)), torch.fft.fftn: _fftn(False), torch.fft.ifftn: _fftn(True),
    torch.fft.rfft2: _rfftn((-2, -1)), torch.fft.rfftn: _rfftn(), torch.fft.irfft2: _irfftn((-2, -1)), torch.fft.irfftn: _irfftn(),
    torch.stft: _stft, torch.complex: Pair, torch.polar: lambda size, angle: Pair(size * angle.cos(), size * angle.sin()),
    torch.view_as_complex: lambda x: Pair(x[..., 0], x[..., 1]), torch.zeros: _filled(torch.zeros), torch.ones: _filled(torch.ones),
}
