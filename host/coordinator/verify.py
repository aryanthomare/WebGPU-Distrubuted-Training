"""Live verification (build step 5b): redo a device's GPU work with M3 and measure how far apart they are.
Quick checks (losses): max |gpu - ref| / (1 + |ref|) against verify_tolerance. Full checks (a whole round's weights):
||gpu - ref|| / ||ref - start|| against round_tolerance (docs/assumptions.md, "Live verification")."""
import math

import torch

from host.interp import run_chunk
from host.transfer import sim_change


def rel_err(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> float:
    # torch's max keeps a NaN from any tensor (Python's max() drops one unless it comes first)
    return torch.stack([((got[k] - ref[k]).abs() / (1 + ref[k].abs())).max() for k in ref]).max().item()


def round_err(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], start: dict[str, torch.Tensor]) -> float:
    """The share of the round's update the device got wrong, over all weights at once (L2). Element-wise errors can't
    verify adaptive optimizers: Adam turns float differences into weight differences that grow with the steps.
    0 when nothing should move and nothing did; inf when nothing should move but something did; NaN stays NaN."""
    sq = lambda a, b: torch.stack([(a[k].double() - b[k].double()).square().sum() for k in ref]).sum().sqrt()
    diff, move = sq(got, ref), sq(ref, start)
    return 0.0 if diff == 0 else (diff / move).item()


def _round(ir: dict, weights: dict, probe_batch: dict, chunk_batch: dict, hyper: dict):
    """A device's round with M3: the probe, then the chunk, continuing from the probe's params and optimizer state.
    `weights` holds the params and the graph's consts. Returns (final params, probe losses, chunk losses)."""
    state = {}  # zeros: the device starts every round's optimizer state from zero (spec/ir.md)
    w, probe_losses = run_chunk(ir, weights, probe_batch, hyper, state=state)
    consts = {k: v for k, v in weights.items() if k not in w}
    final, losses = run_chunk(ir, {**w, **consts}, chunk_batch, hyper, state=state)
    return final, probe_losses, losses


def quick_check(ir: dict, weights: dict, probe_batch: dict, first_batch: dict, hyper: dict,
                probe_loss: float, first_loss: float) -> float:
    """The probe step and the chunk's first step (2 steps): checks the forward pass, then backprop + update."""
    _, (ref_probe,), (ref_first,) = _round(ir, weights, probe_batch, first_batch, hyper)
    t = lambda v: torch.tensor(v, dtype=torch.float32)
    return rel_err({"probe": t(probe_loss), "step1": t(first_loss)}, {"probe": t(ref_probe), "step1": t(ref_first)})


def full_check(ir: dict, weights: dict, probe_batch: dict, chunk_batch: dict, hyper: dict,
               final_weights: dict, change: bool = False) -> float:
    """The device's whole round (probe + every chunk step), compared on the final weights. change (float16 runs):
    final_weights is start + the device's decoded change, so M3's change goes through the same scale and rounding."""
    ref, _, _ = _round(ir, weights, probe_batch, chunk_batch, hyper)
    if change:
        ref = {k: weights[k] + c for k, c in sim_change(ref, weights).items()}
    return round_err(final_weights, ref, weights)


def verdict(error: float, tolerance: float) -> tuple[float | None, bool]:
    """(error, passed); a non-finite error becomes None (events.jsonl must stay valid JSON) and fails."""
    return (error, error <= tolerance) if math.isfinite(error) else (None, False)
