"""Live verification (build step 5b): redo a device's GPU work with M3 and measure how far apart they are.
Error = max |gpu - ref| / (1 + |ref|), compared with the run's tolerance (docs/assumptions.md, "Live verification")."""
import math

import torch

from host.interp import run_chunk


def rel_err(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> float:
    # torch's max keeps a NaN from any tensor (Python's max() drops one unless it comes first)
    return torch.stack([((got[k] - ref[k]).abs() / (1 + ref[k].abs())).max() for k in ref]).max().item()


def quick_check(ir: dict, weights: dict, probe_batch: dict, first_batch: dict, hyper: dict,
                probe_loss: float, first_loss: float) -> float:
    """The probe step and the chunk's first step (2 steps): checks the forward pass, then backprop + update."""
    w, (ref_probe,) = run_chunk(ir, weights, probe_batch, hyper)
    _, (ref_first,) = run_chunk(ir, w, first_batch, hyper)
    t = lambda v: torch.tensor(v, dtype=torch.float32)
    return rel_err({"probe": t(probe_loss), "step1": t(first_loss)}, {"probe": t(ref_probe), "step1": t(ref_first)})


def full_check(ir: dict, weights: dict, probe_batch: dict, chunk_batch: dict, hyper: dict,
               final_weights: dict) -> float:
    """The device's whole round (probe + every chunk step), compared on the final weights."""
    w, _ = run_chunk(ir, weights, probe_batch, hyper)
    ref, _ = run_chunk(ir, w, chunk_batch, hyper)
    return rel_err(final_weights, ref)


def verdict(error: float, tolerance: float) -> tuple[float | None, bool]:
    """(error, passed); a non-finite error becomes None (events.jsonl must stay valid JSON) and fails."""
    return (error, error <= tolerance) if math.isfinite(error) else (None, False)
