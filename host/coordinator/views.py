"""Model-specific dashboard views (assumptions.md, dashboard item 5). The dashboard core stays model-agnostic:
it shows a view panel only when the run's model has an entry here."""
import torch


def spiral_boundary(model: torch.nn.Module, weights: dict, test_x: torch.Tensor, test_y: torch.Tensor,
                    n: int = 48) -> dict:
    """The model's class at each cell of an n x n grid over the spiral's square (row-major, row 0 at y = +1.1),
    plus the test points [x, y, label] to draw on top."""
    lo, hi = -1.1, 1.1
    xs = torch.linspace(lo, hi, n + 1)[:-1] + (hi - lo) / n / 2  # cell centres
    ys = xs.flip(0)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    with torch.no_grad():
        logits = torch.func.functional_call(model, weights, (torch.stack([gx.reshape(-1), gy.reshape(-1)], 1),))
    points = [[round(a, 3), round(b, 3), int(c)] for (a, b), c in zip(test_x.tolist(), test_y.tolist())]
    return {"kind": "boundary", "extent": [lo, hi], "n": n, "grid": logits.argmax(1).tolist(), "points": points}


VIEWS = {"spiral": ("boundary", spiral_boundary)}  # model name -> (kind, view(model, weights, test_x, test_y) -> dict)
