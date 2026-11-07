import torch

from host.models.spiral import make_spiral, spiral_mlp


def test_spiral_shapes_and_determinism():
    x, y = make_spiral()
    assert x.shape == (900, 2) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and set(y.tolist()) == {0, 1, 2}
    x2, y2 = make_spiral()
    assert torch.equal(x, x2) and torch.equal(y, y2)
    m1, m2 = spiral_mlp(), spiral_mlp()
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
