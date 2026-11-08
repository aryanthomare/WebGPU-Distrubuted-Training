import json
from collections import Counter
from dataclasses import replace

import pytest
import torch

from host.coordinator.engine import Coordinator
from host.coordinator.sim import SimDevice
from host.encoding import decode_tensor_set
from host.experiments.config import RunConfig
from host.interp import run_chunk
from host.models import MODELS

BASE = RunConfig(name="t", target_seconds=0.3, max_rounds=3, checkpoint_every=2, min_devices=2)


def devices():
    return [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3)]


def events(summary):
    return [json.loads(line) for line in (summary.run_dir / "events.jsonl").read_text().splitlines()]


def checkpoint(summary, rnd):
    return decode_tensor_set((summary.run_dir / "checkpoints" / f"round-{rnd:05d}.wgts").read_bytes())


def test_runs_rounds_and_logs(tmp_path):
    s = Coordinator(BASE, devices(), tmp_path).run()
    assert s.rounds == 3 and s.stopped_by == "max_rounds"
    kinds = Counter(e["event"] for e in events(s))
    assert kinds == {"run_start": 1, "round_start": 3, "eval": 3, "probe": 6, "job": 6, "result": 6,
                     "checkpoint": 2, "run_end": 1}
    assert (s.run_dir / "checkpoints" / "round-00002.wgts").exists()
    assert (s.run_dir / "checkpoints" / "round-00003.wgts").exists()


def test_sizing_evens_round_times(tmp_path):            # PoC criterion 3
    devs = [SimDevice("fast", 0.02, 5e-4), SimDevice("slow", 0.1, 2e-3)]
    s = Coordinator(replace(BASE, max_rounds=4), devs, tmp_path).run()
    per_round = {}
    rnd = 0
    for e in events(s):
        if e["event"] == "round_start":
            rnd = e["round"]
        elif e["event"] in ("probe", "result"):
            per_round.setdefault(rnd, Counter())[e["device"]] += e["seconds"]
    trained = {e["device"]: e["samples_trained"] for e in events(s) if e["event"] == "result"}
    for r in range(2, 5):
        times = per_round[r]
        assert max(times.values()) <= 1.2 * min(times.values()), (r, times)
    assert trained["fast"] > trained["slow"]


def test_dropped_device_samples_return(tmp_path):        # Review Focus 2
    devs = [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3, drop_rounds={2}, drop_phase="train")]
    cfg = replace(BASE, min_devices=1, checkpoint_every=1)
    s = Coordinator(cfg, devs, tmp_path).run()
    ev = events(s)
    by = lambda kind, dev, r: next(e for i, e in enumerate(ev) if e["event"] == kind and e.get("device") == dev
                                   and _round_of(ev, i) == r)
    returned = by("probe", "b", 2)["samples"] + by("job", "b", 2)["samples"]
    served = by("probe", "a", 3)["samples"] + by("job", "a", 3)["samples"]
    assert served[:len(returned)] == returned
    assert not any(e["event"] == "result" and e["device"] == "b" and _round_of(ev, i) == 2 for i, e in enumerate(ev))
    # round 2's average is a's weights alone
    model_fn, loss_fn, data_fn = MODELS["spiral"]
    x, y = data_fn()
    ir = Coordinator(cfg, devices(), tmp_path / "scratch").ir
    w, _ = run_chunk(ir, checkpoint(s, 1), _batch(x, y, by("probe", "a", 2)["samples"]), {"lr": cfg.lr})
    w, _ = run_chunk(ir, w, _batch(x, y, by("job", "a", 2)["samples"]), {"lr": cfg.lr})
    assert all(torch.equal(w[k], v) for k, v in checkpoint(s, 2).items())


def test_everyone_dropped_keeps_weights(tmp_path):        # Review Focus 3
    devs = [SimDevice("a", 0.05, 1e-3, drop_rounds={2}), SimDevice("b", 0.05, 1e-3, drop_rounds={2})]
    s = Coordinator(replace(BASE, max_rounds=5, checkpoint_every=1), devs, tmp_path).run()
    assert s.stopped_by == "no_devices" and s.rounds == 2
    assert all(torch.equal(checkpoint(s, 1)[k], v) for k, v in checkpoint(s, 2).items())


def test_deadline_drops_slow_device(tmp_path):
    s = Coordinator(replace(BASE, deadline_factor=0.01), devices(), tmp_path).run()
    dropped = [e for e in events(s) if e["event"] == "dropped"]
    assert len(dropped) == 2 and all(e["reason"] == "deadline" for e in dropped)
    assert s.stopped_by == "no_devices"


class StoppingDevice(SimDevice):
    coordinator = None

    def train(self, rnd, chunk, hyper):
        if rnd == 2:
            self.coordinator.stop()
        return super().train(rnd, chunk, hyper)


def test_target_accuracy_and_stop(tmp_path):
    s = Coordinator(replace(BASE, target_accuracy=0.01), devices(), tmp_path / "t").run()
    assert s.stopped_by == "target_accuracy" and s.rounds == 1
    stopper = StoppingDevice("a", 0.05, 1e-3)
    c = Coordinator(replace(BASE, max_rounds=10), [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "s")
    stopper.coordinator = c
    s = c.run()
    assert s.stopped_by == "stop" and s.rounds == 2


def test_training_improves_accuracy(tmp_path):
    cfg = replace(BASE, timing_override=True, lr=0.5, max_rounds=30)
    s = Coordinator(cfg, devices(), tmp_path).run()
    evals = [e for e in events(s) if e["event"] == "eval"]
    assert evals[-1]["accuracy"] > evals[0]["accuracy"] + 0.2, (evals[0], evals[-1])
    assert evals[-1]["loss"] < evals[0]["loss"]


def _round_of(ev, i):
    return next(e["round"] for e in reversed(ev[:i + 1]) if e["event"] == "round_start")


def _batch(x, y, idx):
    idx = torch.tensor(idx)
    return {"x": x[idx], "y": y[idx]}


def test_replay_reproduces_run(tmp_path):
    from host.experiments.replay import replay
    devs = [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3, drop_rounds={2}, drop_phase="train")]
    c = Coordinator(replace(BASE, min_devices=1), devs, tmp_path)
    s = c.run()
    replayed = replay(s.run_dir)
    assert list(replayed) == list(c.weights)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_resume_equals_uninterrupted(tmp_path):            # Review Focus 5
    cfg = replace(BASE, timing_override=True, max_rounds=4)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 1e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "b")
    stopper.coordinator = b1
    first = b1.run()
    assert first.stopped_by == "stop" and first.rounds == 2
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=first.run_dir)
    second = b2.run()
    assert second.rounds == 4 and second.run_dir == first.run_dir
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)
    assert any(e["event"] == "run_resumed" for e in events(second))


# review fixes
class CrashingDevice(SimDevice):
    def train(self, rnd, chunk, hyper):
        if rnd == 3:
            raise RuntimeError("host crash simulated in round 3")
        return super().train(rnd, chunk, hyper)


def test_crash_resume_replay(tmp_path):                  # Critical 1 + Important 4
    import os
    from host.experiments.replay import replay
    cfg = replace(BASE, max_rounds=4, checkpoint_every=2)
    c1 = Coordinator(cfg, [CrashingDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3)], tmp_path)
    with pytest.raises(RuntimeError):
        c1.run()
    log = c1.log.dir / "events.jsonl"
    os.replace(log, log.with_suffix(".moved"))           # fails on Windows if the handle leaked
    os.replace(log.with_suffix(".moved"), log)
    c2 = Coordinator(cfg, devices(), tmp_path, resume_from=c1.log.dir)
    c2.run()
    replayed = replay(c1.log.dir)
    assert all(torch.equal(replayed[k], c2.weights[k]) for k in c2.weights)


def test_override_ignores_measured_probe(tmp_path):       # Important 2
    devs = [SimDevice("fast", 0.02, 5e-4), SimDevice("slow", 0.1, 2e-3)]
    s = Coordinator(replace(BASE, timing_override=True, deadline_factor=100), devs, tmp_path).run()
    steps = {}
    for e in events(s):
        if e["event"] == "job":
            steps.setdefault(e["device"], []).append(e["steps"])
    assert steps["fast"] == steps["slow"]


def test_resume_refuses_changed_config(tmp_path):         # Important 5
    s = Coordinator(replace(BASE, max_rounds=2), devices(), tmp_path).run()
    with pytest.raises(ValueError, match="lr"):
        Coordinator(replace(BASE, max_rounds=4, lr=0.2), devices(), tmp_path, resume_from=s.run_dir)
    Coordinator(replace(BASE, max_rounds=4), devices(), tmp_path, resume_from=s.run_dir).run()  # stop fields may change
