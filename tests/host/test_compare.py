"""Sync vs async on simulated devices under the virtual clock (host/experiments/compare.py)."""
from dataclasses import replace

from host.experiments.compare import PROFILES, DeviceSpec, compare_modes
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
