"""The virtual clock for simulated runs: devices wait their simulated seconds without real time passing."""
import asyncio
import json
import time
from dataclasses import replace

from host.coordinator.engine import Coordinator
from host.coordinator.sim import SimDevice
from host.coordinator.simclock import run_virtual
from host.experiments.config import RunConfig

BASE = RunConfig(name="clock", target_seconds=0.3, max_rounds=2, timing_override=True, fixed_s=0.05,
                 per_sample_s=1e-3, min_devices=2)


def _events(run_dir):
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def test_virtual_sleep_takes_no_real_time():
    t0 = time.perf_counter()
    result, seconds = run_virtual(asyncio.sleep(3600, result="done"))
    assert result == "done" and abs(seconds - 3600.0) < 1e-6
    assert time.perf_counter() - t0 < 1.0


def test_sync_round_lasts_as_long_as_its_slowest_device(tmp_path):
    fast, slow = SimDevice("a", 0.05, 1e-3, wait=True), SimDevice("b", 0.05, 2e-3, wait=True)
    c = Coordinator(BASE, [fast, slow], tmp_path)
    summary, seconds = run_virtual(c.run_async())
    ev = _events(summary.run_dir)
    slow_s = sum(e["seconds"] for e in ev if e["event"] in ("probe", "result") and e["device"] == "b")
    assert summary.rounds == 2
    assert slow_s <= seconds < slow_s + 0.5, (slow_s, seconds)


def test_virtual_runs_are_deterministic(tmp_path):
    def once(d):
        devs = [SimDevice("a", 0.05, 1e-3, wait=True), SimDevice("b", 0.05, 2e-3, wait=True)]
        summary, seconds = run_virtual(Coordinator(replace(BASE, max_rounds=3), devs, tmp_path / d).run_async())
        return [{k: v for k, v in e.items() if k != "t"} for e in _events(summary.run_dir)], seconds

    assert once("x") == once("y")


def test_stall_past_deadline_drops(tmp_path):
    stalls = iter([10 * BASE.target_seconds])
    slow = SimDevice("b", 0.05, 1e-3, wait=True, stalls=lambda: next(stalls, 0.0))
    c = Coordinator(BASE, [SimDevice("a", 0.05, 1e-3, wait=True), slow], tmp_path)
    summary, _ = run_virtual(c.run_async())
    drops = [e for e in _events(summary.run_dir) if e["event"] == "dropped"]
    assert [(e["device"], e["reason"], e["phase"]) for e in drops] == [("b", "deadline", "probe")]
