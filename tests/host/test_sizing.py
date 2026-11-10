import pytest

import math

from host.coordinator.sizing import MAX_STEPS, chunk_rows, first_round, fit_timing


def test_first_round_uses_probe_only():
    assert fit_timing((8, 0.08), None) == (0.0, 0.01)


def test_fit_recovers_fixed_and_per_sample():
    fixed, per = fit_timing((8, 0.05 + 8e-3), (320, 0.05 + 320e-3))
    assert fixed == pytest.approx(0.05, abs=1e-9) and per == pytest.approx(1e-3, abs=1e-9)


def test_fit_falls_back_on_bad_slope():                 # Review Focus 4
    fixed, per = fit_timing((8, 0.5), (320, 0.4))
    assert fixed == 0 and per > 0


def test_chunk_rows_hits_target():
    assert chunk_rows(0.05, 1e-3, 2.0, 8) == 1944


def test_chunk_rows_clamps():                           # Review Focus 4
    # the floor is two batches, so a chunk never matches the probe's size and the fit always has two sizes
    assert chunk_rows(3.0, 1e-3, 2.0, 8) == 16
    assert chunk_rows(0, 1e-12, 2.0, 8) == MAX_STEPS * 8 == 65536 * 8
    assert chunk_rows(0, 0.0, 2.0, 8) == 16


def test_chunk_grows_at_most_in_proportion_to_last_chunk_speed():
    # LeNet-5 LAN run, Mac round 6: a slow probe (0.38 s, usually ~0.1 s) flattened the fit to ~4e-5 s per
    # sample (real ~1.7e-4), sizing 37,656 rows that missed the deadline. Capped: last rows x time left / last time.
    last, probe_s = (2168, 0.46), 0.38
    fixed, per = fit_timing((8, probe_s), last)
    rows = chunk_rows(fixed, per, 2.0 - probe_s, 8, last)
    assert last[0] < rows <= last[0] * (2.0 - probe_s) / last[1]
    assert rows % 8 == 0


def test_cap_does_not_raise_a_shrinking_chunk():
    # the device slowed down: the fit asks for fewer rows than the proportional cap, so the fit wins
    assert chunk_rows(0.5, 4e-4, 1.9, 8, (10000, 4.5)) == chunk_rows(0.5, 4e-4, 1.9, 8)


def test_first_round_sizes_from_gpu_time():
    # LeNet-5 LAN run, round-1 probes of 8 rows: the Mac reported 4.9 ms of GPU time (0.74 s whole probe, mostly the
    # graph download and compile), the iPhone 13 ms (2.16 s). Sized from the whole probe, both got 16 rows.
    fixed, per, budget = first_round(8, 4.9, 2.0)
    assert (fixed, budget) == (0.0, 1.0)
    assert chunk_rows(fixed, per, budget, 8) == 1632
    assert chunk_rows(*first_round(8, 13.0, 2.0), 8) == 608


def test_first_round_falls_back_without_gpu_time():
    for bad in (None, 0, 0.0, -1.0, math.nan, math.inf):
        assert first_round(8, bad, 2.0) is None


def test_first_round_leaves_room_before_the_deadline_after_a_slow_probe():
    # review fix: a first probe can take most of the deadline (3.65 s of 6 s seen on a LAN run); the chunk then gets
    # at most half of what is left, so probe + chunk can't run past the deadline and drop the device
    assert first_round(8, 5.0, 2.0, probe_s=0.7, deadline_s=6.0)[2] == 1.0   # a normal probe: half the target
    assert first_round(8, 5.0, 2.0, probe_s=5.0, deadline_s=6.0)[2] == 0.5   # half of the 1 s left
    assert first_round(8, 5.0, 2.0, probe_s=6.5, deadline_s=6.0)[2] == 0.0   # nothing left: chunk_rows gives the floor
    assert chunk_rows(*first_round(8, 5.0, 2.0, probe_s=6.5, deadline_s=6.0), 8) == 16
