import pytest

from host.coordinator.sizing import MAX_STEPS, chunk_rows, fit_timing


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
