"""Evaluation on the host's test set: loss and accuracy (the argmax of the last dim, per row or per position)."""
import torch
from torch.func import functional_call

IMAGE_BATCH = 4096  # rows per forward pass: a ResNet's activations for all 14,000 MNIST test rows take gigabytes
TOKEN_BATCH = 64  # the same for token models (attention memory grows with block^2)


def evaluate(model: torch.nn.Module, loss_fn, weights: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor) -> dict:
    """Rows run in batches (smaller ones for tokens, an integer x), with the loss averaged over rows
    (every row has the same number of positions)."""
    step = IMAGE_BATCH if x.is_floating_point() else TOKEN_BATCH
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
