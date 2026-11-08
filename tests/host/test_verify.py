"""Live verification against M3 (build step 5b): the checks themselves, and the engine running them."""

import pytest

from host.coordinator.engine import build_run
from host.coordinator.verify import full_check, quick_check, verdict
from host.experiments.config import RunConfig, load_config
from host.interp import run_chunk

HYPER = {"lr": 0.1}


@pytest.fixture(scope="module")
def setup():
    return build_run(RunConfig())


def _batch(s, start, rows):
    idx = s.train_idx[start:start + rows]
    return {"x": s.x[idx], "y": s.y[idx]}


def test_quick_check_matches_m3(setup):
    probe, first = _batch(setup, 0, 8), _batch(setup, 8, 8)
    w, (probe_loss,) = run_chunk(setup.ir, setup.weights, probe, HYPER)
    _, (first_loss,) = run_chunk(setup.ir, w, first, HYPER)
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss, first_loss) == 0.0


def test_quick_check_catches_wrong_loss(setup):
    probe, first = _batch(setup, 0, 8), _batch(setup, 8, 8)
    w, (probe_loss,) = run_chunk(setup.ir, setup.weights, probe, HYPER)
    _, (first_loss,) = run_chunk(setup.ir, w, first, HYPER)
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss + 0.01, first_loss) > 1e-3
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss, first_loss + 1e-3) > 1e-4


def test_full_check_matches_and_catches(setup):
    probe, chunk = _batch(setup, 0, 8), _batch(setup, 8, 24)
    w, _ = run_chunk(setup.ir, setup.weights, probe, HYPER)
    final, _ = run_chunk(setup.ir, w, chunk, HYPER)
    assert full_check(setup.ir, setup.weights, probe, chunk, HYPER, final) == 0.0
    bad = {k: v.clone() for k, v in final.items()}
    name = next(iter(bad))
    bad[name].view(-1)[0] += 1e-3
    err = full_check(setup.ir, setup.weights, probe, chunk, HYPER, bad)
    assert err > 1e-4
    assert err >= 1e-3 / (1 + abs(final[name].view(-1)[0].item())) * 0.999


def test_verdict_nan():
    assert verdict(float("nan"), 1e-4) == (None, False)
    assert verdict(float("inf"), 1e-4) == (None, False)
    assert verdict(5e-5, 1e-4) == (5e-5, True)
    assert verdict(2e-4, 1e-4)[1] is False


def test_config_verify_keys(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[rounds]\nverify_every = 0\nverify_tolerance = 2e-4\n", encoding="utf-8")
    cfg = load_config(p)
    assert (cfg.verify_every, cfg.verify_tolerance) == (0, 2e-4)
    assert (RunConfig().verify_every, RunConfig().verify_tolerance) == (10, 1e-4)
