"""Compact run log (build step 5e): lists in binary files, written by a background thread (docs/assumptions.md)."""
import json
import time
from pathlib import Path

import pytest
import torch

from host.experiments.config import RunConfig, load_config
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
    with pytest.raises(OSError, match="disk full"):   # final review: event() itself raises it too
        log.event("eval", round=2)
    with pytest.raises(OSError, match="disk full"):
        log.close()


def test_events_after_close_are_ignored(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.close()
    log.event("left", device="a")                         # a device disconnecting after the run
    assert lines(log) == []


# ---- Task 2: the engine logs compact events; replay and the dashboard history read them ----
from host.coordinator.engine import Coordinator
from host.experiments.replay import replay
from test_engine import BASE, devices


def test_engine_log_is_compact_and_replays(tmp_path):
    c = Coordinator(BASE, devices(), tmp_path)
    s = c.run()
    ev = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text().splitlines()]
    assert not any("samples" in e or "losses" in e for e in ev)
    assert all("samples_at" in e for e in ev if e["event"] in ("probe", "job"))
    assert all("losses_at" in e for e in ev if e["event"] == "result")
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_replay_reads_an_old_style_log(tmp_path):
    c = Coordinator(BASE, devices(), tmp_path)
    s = c.run()
    path = s.run_dir / "events.jsonl"
    old = []
    for e in (json.loads(line) for line in path.read_text().splitlines()):
        if "samples_at" in e:
            e["samples"] = load_samples(s.run_dir, e)
            del e["samples_at"], e["n_samples"]
        if "losses_at" in e:
            e["losses"] = load_losses(s.run_dir, e)
            del e["losses_at"], e["n_losses"], e["first_loss"], e["last_loss"]
        old.append(json.dumps(e))
    path.write_text("\n".join(old) + "\n")
    (s.run_dir / "samples.bin").unlink()
    (s.run_dir / "losses.bin").unlink()
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_attach_history_includes_queued_events(tmp_path, monkeypatch):
    from host.coordinator.server import Server
    from test_net import NET
    real = RunLog._write

    def slow(self, f, data):
        time.sleep(0.2)
        real(self, f, data)

    monkeypatch.setattr(RunLog, "_write", slow)
    c = Coordinator(NET, [], tmp_path, wait_for_devices=True)
    c.log.event("stop_requested", source="test", force=False)
    server = Server(c)
    assert any(e["event"] == "stop_requested" for e in server.history)
    c.log.close()


# ---- final review fixes ----
def test_checkpoint_is_written_after_the_events_before_it(tmp_path, monkeypatch):   # Important 1
    real = RunLog._write

    def slow(self, f, data):
        time.sleep(0.1)
        real(self, f, data)

    monkeypatch.setattr(RunLog, "_write", slow)
    log = RunLog(tmp_path, CFG)
    for r in range(3):
        log.event("round_start", round=r)
    log.checkpoint(2, {"w": torch.zeros(1)}, {"round": 2})
    assert [e["round"] for e in lines(log)] == [0, 1, 2]   # on disk before the checkpoint that covers them
    log.close()


def test_reopen_after_a_torn_write_keeps_pointers_right(tmp_path):                   # Important 2
    log = RunLog(tmp_path, CFG)
    log.event("job", device="a", samples=torch.tensor([1, 2]), steps=1)
    log.close()
    with open(log.dir / "samples.bin", "ab") as f:
        f.write(bytes([7, 0]))                                # half an int32 left by a crash or a full disk
    again = RunLog(tmp_path, CFG, run_dir=log.dir)
    again.event("job", device="a", samples=torch.tensor([3, 4, 5]), steps=1)
    again.close()
    assert [load_samples(log.dir, e) for e in lines(again)] == [[1, 2], [3, 4, 5]]


def test_reopen_drops_a_torn_last_event(tmp_path):
    log = RunLog(tmp_path, CFG)
    log.event("a")
    log.event("b")
    log.close()
    events = log.dir / "events.jsonl"
    events.write_bytes(events.read_bytes()[:-5])              # a crash cut the last line short
    again = RunLog(tmp_path, CFG, run_dir=log.dir)
    again.event("c")
    again.close()
    assert [e["event"] for e in lines(again)] == ["a", "c"]


@pytest.mark.parametrize("files_done", [0, 1, 2])
def test_crash_while_saving_a_checkpoint_keeps_the_previous_one(tmp_path, monkeypatch, files_done):
    from host.experiments import runlog
    log = RunLog(tmp_path, CFG)
    log.checkpoint(1, {"w": torch.ones(2)}, {"round": 1}, optimizer={"m/w": torch.ones(2)})
    done, real = [], runlog.os.replace

    def crash(src, dst):
        if len(done) == files_done:
            raise KeyboardInterrupt
        done.append(real(src, dst))

    monkeypatch.setattr(runlog.os, "replace", crash)
    with pytest.raises(KeyboardInterrupt):
        log.checkpoint(2, {"w": torch.zeros(2)}, {"round": 2}, optimizer={"m/w": torch.zeros(2)})
    log.close()
    rnd, weights, state = RunLog.read_latest_checkpoint(log.dir)
    assert rnd == 1 and state == {"round": 1} and torch.equal(weights["w"], torch.ones(2))


def test_load_optimizer_missing_is_empty(tmp_path):                                  # server optimizers
    from host.experiments.runlog import load_optimizer
    log = RunLog(tmp_path, CFG)
    log.checkpoint(2, {"w": torch.zeros(1)}, {"round": 2})
    log.checkpoint(3, {"w": torch.zeros(1)}, {"round": 3}, optimizer={"m/w": torch.ones(2)})
    log.close()
    assert load_optimizer(log.dir, 2) == {}
    assert torch.equal(load_optimizer(log.dir, 3)["m/w"], torch.ones(2))


def test_best_round_files(tmp_path):
    log = RunLog(tmp_path, RunConfig(name="b"))
    assert RunLog.read_best(log.dir) is None
    log.best(3, {"w": torch.ones(2)}, {"loss": 0.5})
    log.best(7, {"w": torch.zeros(2)}, {"loss": 0.4})
    rnd, weights, info = RunLog.read_best(log.dir)
    assert rnd == 7 and info == {"round": 7, "loss": 0.4} and weights["w"].tolist() == [0.0, 0.0]
    assert sorted(p.name for p in (log.dir / "checkpoints").glob("best*")) == ["best-00007.wgts", "best.json"]
    assert RunLog.read_latest_checkpoint(log.dir) is None  # best files are not periodic checkpoints
    log.close()
