"""Sync vs async on simulated devices under the virtual clock (host/experiments/compare.py)."""
from dataclasses import replace

import pytest

from host.experiments.compare import PROFILES, DeviceSpec, compare_modes, pick_devices
from host.experiments.config import RunConfig

CFG = replace(RunConfig(name="cmp"), max_rounds=4, target_seconds=0.3, min_devices=2)
PROFILE = [DeviceSpec("fast", 1.0, 0.05), DeviceSpec("slow", 3.0, 0.05)]


def test_compare_modes_reports_each_run(tmp_path):
    rows = compare_modes(CFG, PROFILE, tmp_path, base_seconds=1e-3)
    assert [(r["mode"], r["buffer"]) for r in rows] == [("sync", None), ("async", 1), ("async", 2), ("async", 2)]
    assert all(r["seconds"] > 0 and r["rows"] > 0 and r["versions"] == 4 and not r["reached"] for r in rows)


def test_compare_is_deterministic(tmp_path):
    assert compare_modes(CFG, PROFILE, tmp_path / "a", base_seconds=1e-3) == \
        compare_modes(CFG, PROFILE, tmp_path / "b", base_seconds=1e-3)


def test_profiles():
    lan = {d.name: d for d in PROFILES["lan"]}
    assert set(lan) == {"rtx5080", "m4", "intel", "iphone"} and lan["rtx5080"].speed == 1.0
    stalls = {d.name: d.stall_every for d in PROFILES["lan-stalls"]}
    assert stalls == {"rtx5080": 0, "m4": 0, "intel": 0, "iphone": 10}


def test_compare_can_run_sync_only_and_reports_the_best_round(tmp_path):
    rows = compare_modes(CFG, "lan", tmp_path, modes=("sync",), base_seconds=1e-3)
    assert [r["mode"] for r in rows] == ["sync"]
    assert 0 <= rows[0]["best_round"] <= rows[0]["versions"] and rows[0]["best_loss"] <= rows[0]["loss"] + 1e-9


def test_pick_devices_keeps_the_named_ones(tmp_path):
    assert [d.name for d in pick_devices(PROFILES["lan"], "rtx5080,m4,iphone")] == ["rtx5080", "m4", "iphone"]
    with pytest.raises(ValueError, match="pixel"):
        pick_devices(PROFILES["lan"], "rtx5080,pixel")


def test_cli_dropout_reaches_the_config_and_is_checked(tmp_path):
    from pathlib import Path
    from host.experiments.compare import parse_args
    root = Path(__file__).resolve().parents[2] / "configs"
    cfg, profile, modes, runs = parse_args([str(root / "nanogpt-baby-lan.toml"), "--dropout", "0.1", "--modes", "sync",
                                            "--devices", "rtx5080,iphone"])
    assert cfg.dropout == 0.1 and modes == ("sync",) and [d.name for d in profile] == ["rtx5080", "iphone"]
    with pytest.raises(ValueError, match="dropout"):
        parse_args([str(root / "spiral-lan.toml"), "--dropout", "0.1"])


def test_cli_set_overrides(tmp_path):
    from pathlib import Path
    from host.experiments.compare import parse_args
    root = Path(__file__).resolve().parents[2] / "configs"
    cfg, *_ = parse_args([str(root / "nanogpt-baby-lan.toml"), "--set", "strategy=fedopt",
                          "--set", "server_optimizer=nesterov"])
    assert (cfg.strategy, cfg.server_optimizer) == ("fedopt", "nesterov")
    with pytest.raises(ValueError, match="lamb"):
        parse_args([str(root / "nanogpt-baby-lan.toml"), "--set", "strategy=fedopt", "--set", "server_optimizer=lamb"])


def test_compare_streaming_row(tmp_path):
    rows = compare_modes(replace(CFG, target_seconds=0.3), PROFILE, tmp_path, modes=("sync", "streaming"),
                         base_seconds=1e-3, seconds_to=10.0)
    assert [r["mode"] for r in rows] == ["sync", "streaming"] and all(r["rows"] > 0 for r in rows)
    assert all(r["seconds_to"] is not None and 0 < r["rows_to"] <= r["rows"] for r in rows)  # 10.0 is met at once


def test_merge_delay_reaches_the_devices(tmp_path):
    import json
    compare_modes(CFG, PROFILE, tmp_path, modes=("streaming",), base_seconds=1e-3, merge_delay=0.5)
    ev = [json.loads(x) for f in tmp_path.glob("*/events.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    merges = [e for e in ev if e["event"] == "merge"]
    assert merges and all(e["delay_s"] >= 0.5 - 1e-9 for e in merges)


def test_crossing_on_a_known_curve():
    from host.experiments.compare import crossing
    assert crossing([(10, 1.6, 100), (20, 1.4, 200)], 1.45) == (17.5, 175.0)
    assert crossing([(10, 1.4, 100), (20, 1.3, 200)], 1.45) == (10, 100)
    assert crossing([(10, 1.6, 100), (20, 1.5, 200)], 1.45) is None


def test_cli_streaming_options(tmp_path):
    from pathlib import Path
    from host.experiments.compare import _parse
    root = Path(__file__).resolve().parents[2] / "configs"
    cfg, profile, modes, runs, opts = _parse([str(root / "nanogpt-baby-lan.toml"), "--modes", "sync,streaming",
                                              "--fragments", "4", "--merge-alpha", "0", "--merge-delay", "7.5",
                                              "--seconds-to", "1.45"])
    assert modes == ("sync", "streaming") and cfg.mode == "sync"
    assert opts == {"fragments": 4, "merge_alpha": 0.0, "merge_delay": 7.5, "seconds_to": 1.45}
    with pytest.raises(ValueError, match="fragments"):
        _parse([str(root / "nanogpt-baby-lan.toml"), "--modes", "streaming", "--fragments", "0"])
