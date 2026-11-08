"""Score global weights on the held-out test set with the real nn.Module."""
import torch
from torch.func import functional_call


def evaluate(model: torch.nn.Module, loss_fn, weights: dict[str, torch.Tensor], x: torch.Tensor, y: torch.Tensor) -> dict:
    with torch.no_grad():
        logits = functional_call(model, weights, (x,))
        return {"loss": loss_fn(logits, y).item(), "accuracy": (logits.argmax(1) == y).float().mean().item()}
