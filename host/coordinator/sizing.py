"""Chunk sizing: round time = fixed + per_sample * samples, fitted from the probe and the previous chunk."""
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


def chunk_rows(fixed_s: float, per_sample_s: float, target_s: float, batch: int) -> int:
    """Rows that fit in target_s, as whole batches, at least one batch and at most MAX_STEPS batches."""
    rows = (target_s - fixed_s) / per_sample_s if per_sample_s > 0 else math.nan
    if not math.isfinite(rows) or rows < batch:
        return batch
    return min(int(rows) // batch * batch, MAX_STEPS * batch)
