"""Evaluation on the host's test set: loss and accuracy (the argmax of the last dim, per row or per position)."""
import torch
from torch.func import functional_call

TOKEN_BATCH = 64  # rows per forward pass for token models (attention memory grows with block^2)


def evaluate(model: torch.nn.Module, loss_fn, weights: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor) -> dict:
    """Image and feature rows run in one pass, as before; token rows (an integer x) in batches, with the loss averaged
    over rows (every row has the same number of positions)."""
    step = TOKEN_BATCH if not x.is_floating_point() else max(1, len(x))
    loss, correct = 0.0, 0.0
    labels = not y.is_floating_point()  # float targets (regression) have no accuracy: reported as 0
    with torch.no_grad():
        for i in range(0, len(x), step):
            logits = functional_call(model, weights, (x[i:i + step],))
            n = len(logits)
            loss += loss_fn(logits, y[i:i + step]).item() * n
            if labels:
                correct += (logits.argmax(-1) == y[i:i + step]).float().mean().item() * n
    return {"loss": loss / len(x), "accuracy": correct / len(x)}
