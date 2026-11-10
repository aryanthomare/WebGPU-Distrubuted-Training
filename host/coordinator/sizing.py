"""Chunk sizing: round time = fixed + per_sample * samples, fitted from the probe and the previous chunk
(a device's first chunk: from the probe's GPU time)."""
import math

MAX_STEPS = 65536  # matches device/data.js


def fit_timing(probe: tuple[int, float], chunk: tuple[int, float] | None) -> tuple[float, float]:
    """(samples, seconds) points -> (fixed_s, per_sample_s). First round: probe alone, all cost per sample."""
    probe_n, probe_s = probe
    if chunk is None:
        return 0.0, probe_s / probe_n
    chunk_n, chunk_s = chunk
    if chunk_n != probe_n:
        per = (chunk_s - probe_s) / (chunk_n - probe_n)
        if per > 0:
            return max(0.0, probe_s - per * probe_n), per
    # noisy or degenerate measurements: fall back to an all-per-sample estimate from the slower-looking point
    return 0.0, max(probe_s, chunk_s) / max(probe_n, chunk_n)


def first_round(probe_n: int, gpu_ms: float | None, target_s: float, probe_s: float = 0.0,
                deadline_s: float = math.inf) -> tuple[float, float, float] | None:
    """A device's first chunk (no previous chunk to fit): (fixed_s, per_sample_s, budget_s) from the probe's GPU time,
    or None when the device reported none. The probe's whole time is mostly the graph download and compile, which a
    chunk doesn't pay again, so sizing from it gives a tiny chunk. GPU time leaves out per-sample costs such as
    downloading the samples, so the chunk aims at half the target, and after a slow probe at no more than half the
    time left before the deadline; the growth cap takes over from round 2."""
    if gpu_ms is None or not math.isfinite(gpu_ms) or gpu_ms <= 0:
        return None
    return 0.0, gpu_ms / 1000 / probe_n, max(0.0, min(target_s, deadline_s - probe_s) / 2)


def chunk_rows(fixed_s: float, per_sample_s: float, target_s: float, batch: int,
               last: tuple[int, float] | None = None) -> int:
    """Rows that fit in target_s, as whole batches, at least two batches and at most MAX_STEPS batches.
    The two-batch floor keeps every chunk a different size from the one-batch probe, so the next round's fit
    can always separate fixed cost from per-sample cost (otherwise a slow device gets stuck at the floor).
    `last` (rows, seconds) is the previous chunk: growth is capped at last rows x target_s / last seconds, which
    counts all of that chunk's time as per-sample cost, so a noisy probe can't make the fit overshoot."""
    floor = 2 * batch
    rows = (target_s - fixed_s) / per_sample_s if per_sample_s > 0 else math.nan
    if last is not None and last[1] > 0 and math.isfinite(rows):
        rows = min(rows, last[0] * target_s / last[1])
    if not math.isfinite(rows) or rows < floor:
        return floor
    return min(int(rows) // batch * batch, MAX_STEPS * batch)
