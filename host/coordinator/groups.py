"""Streaming mode's weight groups: round r averages group r mod F (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md)."""
import torch


def groups(weights: dict[str, torch.Tensor], f: int) -> list[list[str]]:
    """Each tensor, in order, goes to the group with the fewest values so far (ties: the lowest index)."""
    if type(f) is not int or not 1 <= f <= len(weights):
        raise ValueError(f"fragments must be 1..{len(weights)} (the model's weight tensors), not {f!r}")
    out, sizes = [[] for _ in range(f)], [0] * f
    for name, t in weights.items():
        i = min(range(f), key=lambda j: (sizes[j], j))
        out[i].append(name)
        sizes[i] += t.numel()
    return out
