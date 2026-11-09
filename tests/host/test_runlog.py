"""Compact run log (build step 5e): lists in binary files, written by a background thread (docs/assumptions.md)."""
import json
import time
from pathlib import Path

import pytest
import torch

from host.experiments.config import load_config
from host.experiments.runlog import RunLog, load_losses, load_samples

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "spiral-sim.toml")


def lines(log):
    return [json.loads(line) for line in (log.dir / "events.jsonl").read_text().splitlines()]


def test_lists_go_to_binary_files(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.event("job", device="a", samples=torch.tensor([5, 1, 9]), steps=1)
    log.event("result", device="a", losses=[0.5, 0.25], seconds=1.0)
    log.close()
    job, result = lines(log)
    assert job["n_samples"] == 3 and job["samples_at"] == [0, 3] and "samples" not in job
    assert (result["n_losses"], result["first_loss"], result["last_loss"], result["losses_at"]) == (2, 0.5, 0.25, [0, 2])
    assert "losses" not in result
    assert load_samples(log.dir, job) == [5, 1, 9] and load_losses(log.dir, result) == [0.5, 0.25]
    assert (log.dir / "samples.bin").stat().st_size == 12


def test_offsets_continue_across_events_and_a_reopened_run(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.event("job", device="a", samples=torch.tensor([1, 2, 3]), steps=1)
    log.event("job", device="b", samples=[4, 5], steps=1)
    log.close()
    again = RunLog(tmp_path, CFG, run_dir=log.dir)        # a resumed run appends
    again.event("job", device="a", samples=torch.tensor([6, 7, 8, 9]), steps=1)
    again.close()
    ev = lines(again)
    assert [e["samples_at"] for e in ev] == [[0, 3], [3, 2], [5, 4]]
    assert [load_samples(log.dir, e) for e in ev] == [[1, 2, 3], [4, 5], [6, 7, 8, 9]]


def test_old_logs_still_load(tmp_path):
    assert load_samples(tmp_path, {"event": "job", "samples": [1, 2]}) == [1, 2]
    assert load_losses(tmp_path, {"event": "result", "losses": [0.5]}) == [0.5]


def test_empty_losses(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.event("result", device="a", losses=[], seconds=1.0)
    log.close()
    (e,) = lines(log)
    assert (e["n_losses"], e["first_loss"], e["last_loss"], e["losses_at"]) == (0, None, None, [0, 0])
    assert load_losses(log.dir, e) == []


def test_event_does_not_wait_for_the_disk(tmp_path, monkeypatch):
    real = RunLog._write

    def slow(self, f, data):
        time.sleep(0.3)
        real(self, f, data)

    monkeypatch.setattr(RunLog, "_write", slow)
    log = RunLog(tmp_path, CFG)
    start = time.perf_counter()
    for i in range(5):
        log.event("eval", round=i)
    assert time.perf_counter() - start < 0.1
    log.close()
    assert time.perf_counter() - start >= 1.0
    assert [e["round"] for e in lines(log)] == [0, 1, 2, 3, 4]


def test_listeners_get_the_compact_event_at_once(tmp_path):
    log = RunLog(tmp_path, CFG)
    seen = []
    log.listeners.append(seen.append)
    log.event("job", device="a", samples=torch.tensor([3]), steps=1)
    assert seen[0]["samples_at"] == [0, 1] and "samples" not in seen[0]
    log.close()


def test_nan_still_raises_where_it_is_logged(tmp_path):
    log = RunLog(tmp_path, CFG)
    with pytest.raises(ValueError):
        log.event("eval", loss=float("nan"))
    log.close()


def test_write_error_is_raised(tmp_path, monkeypatch):
    def broken(self, f, data):
        raise OSError("disk full")

    monkeypatch.setattr(RunLog, "_write", broken)
    log = RunLog(tmp_path, CFG)
    log.event("eval", round=1)
    with pytest.raises(OSError, match="disk full"):
        log.flush()
        log.event("eval", round=2)
    with pytest.raises(OSError, match="disk full"):
        log.close()


def test_events_after_close_are_ignored(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.close()
    log.event("left", device="a")                         # a device disconnecting after the run
    assert lines(log) == []
