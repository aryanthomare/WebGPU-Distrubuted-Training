"""Live verification: redo the first steps of a device's round with M3 and measure how far apart they are
(docs/superpowers/specs/2026-11-16-verification-on-join-design.md). Each replayed step's loss:
max |gpu - ref| / (1 + |ref|) against verify_tolerance. A check that replays the whole round also compares the final
weights: ||gpu - ref|| / ||ref - start|| against round_tolerance (docs/assumptions.md, "Live verification")."""
import math
from dataclasses import dataclass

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


@dataclass
class Check:
    steps: int  # steps replayed, the probe step included
    error: float  # loss error, max over the replayed steps (NaN if any is not finite)
    first_bad_step: int | None  # first step (0 = probe) whose loss error is above tolerance or not finite
    weights_error: float | None  # None when weights weren't compared; NaN when compared and not finite


def _loss_err(got: float, ref: float) -> float:
    if not (math.isfinite(got) and math.isfinite(ref)):
        return math.nan
    return abs(got - ref) / (1 + abs(ref))


def check(ir: dict, weights: dict, probe_batch: dict, chunk_batch: dict, hyper: dict, probe_loss: float,
          losses: list[float], steps: int, tolerance: float, final_weights: dict | None = None,
          change: bool = False) -> Check:
    """Replay the probe and the chunk's first steps - 1 steps (continuing the probe's params and optimizer state) and
    compare each step's loss with the device's. When the whole round fits in `steps`, final_weights (start + the
    device's change in float16 runs, `change`) is compared too. `weights` holds the start params and the consts."""
    b = len(next(iter(probe_batch.values())))
    n = len(next(iter(chunk_batch.values()))) // b
    k = min(steps - 1, n)
    state = {}  # zeros: the device starts every round's optimizer state from zero (spec/ir.md)
    w, ref = run_chunk(ir, weights, probe_batch, hyper, state=state)
    ref = list(ref)
    whole = 1 + n <= steps and final_weights is not None
    if k:
        consts = {name: v for name, v in weights.items() if name not in w}
        w, chunk_ref = run_chunk(ir, {**w, **consts}, {name: v[:k * b] for name, v in chunk_batch.items()}, hyper,
                                 state=state)
        ref += list(chunk_ref)
    got = [probe_loss] + list(losses[:k])
    got += [math.nan] * (len(ref) - len(got))  # a loss the device didn't report fails
    errs = [_loss_err(float(g), float(r)) for g, r in zip(got, ref)]
    first_bad = next((i for i, e in enumerate(errs) if not e <= tolerance), None)
    error = math.nan if any(math.isnan(e) for e in errs) else max(errs)
    weights_error = None
    if whole:
        if change:
            w = {name: weights[name] + c for name, c in sim_change(w, weights).items()}
        weights_error = round_err(final_weights, w, weights)
    return Check(1 + k, error, first_bad, weights_error)


QUICK_STEPS = 2  # the every-round check: the probe step and the first job step
LEVELS = ("join", "periodic", "quick")  # a device picked by several rules is checked once, at the first of these


def pick_checks(r: int, ids: list[str], new: set[str], every: int, quick: bool, steps: int) -> dict[str, tuple[str, int]]:
    """Which devices to check in round r, and how: device -> (level, steps). ids: the devices with a result; new: those
    not yet join-checked. Join: every new device. Periodic: in rounds divisible by `every`, one device in rotation
    (none if that device is new). Quick: every device, 2 steps. Each device once, at the most steps asked for."""
    asks: dict[str, list[tuple[str, int]]] = {}
    for did in sorted(new):
        asks.setdefault(did, []).append(("join", steps))
    if every and ids and r % every == 0:
        pick = sorted(ids)[(r // every) % len(ids)]
        if pick not in new:
            asks.setdefault(pick, []).append(("periodic", steps))
    if quick:
        for did in sorted(ids):
            asks.setdefault(did, []).append(("quick", QUICK_STEPS))
    return {did: (min(a, key=lambda x: LEVELS.index(x[0]))[0], max(n for _, n in a)) for did, a in sorted(asks.items())}


def verdict(error: float, tolerance: float) -> tuple[float | None, bool]:
    """(error, passed); a non-finite error becomes None (events.jsonl must stay valid JSON) and fails."""
    return (error, error <= tolerance) if math.isfinite(error) else (None, False)
