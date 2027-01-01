import asyncio
import json
import threading
import time
from collections import Counter
from dataclasses import replace

import pytest
import torch

from host.coordinator import engine
from host.coordinator.engine import Coordinator, better, build_run, decision
from host.coordinator.sim import SimDevice
from host.coordinator.simclock import run_virtual
from host.encoding import decode_tensor_set
from host.data import SamplePool
from host.experiments.runlog import RunLog, load_samples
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
    assert 1 <= kinds.pop("best") <= 4  # round 0, then each round that improved
    assert kinds == {"run_start": 1, "round_start": 3, "eval": 3, "probe": 6, "job": 6, "result": 6,
                     "checkpoint": 2, "verify": 2, "run_end": 1}  # verify: each device's join check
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
    # round 1 is sized from the probe's GPU time at half the target, round 2 is held by the growth cap: even from 3
    for r in range(3, 5):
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
    smp = lambda e: load_samples(s.run_dir, e)
    returned = smp(by("probe", "b", 2)) + smp(by("job", "b", 2))
    served = smp(by("probe", "a", 3)) + smp(by("job", "a", 3))
    assert served[:len(returned)] == returned
    assert not any(e["event"] == "result" and e["device"] == "b" and _round_of(ev, i) == 2 for i, e in enumerate(ev))
    # round 2's average is a's weights alone
    model_fn, loss_fn, data_fn = MODELS["spiral"]
    x, y = data_fn()
    ir = Coordinator(cfg, devices(), tmp_path / "scratch").ir
    w, _ = run_chunk(ir, checkpoint(s, 1), _batch(x, y, smp(by("probe", "a", 2))), {"lr": cfg.lr})
    w, _ = run_chunk(ir, w, _batch(x, y, smp(by("job", "a", 2))), {"lr": cfg.lr})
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

    def train(self, rnd, chunk, hyper, **kw):
        if rnd == 2:
            self.coordinator.stop()
        return super().train(rnd, chunk, hyper, **kw)


def test_target_accuracy_and_stop(tmp_path):
    s = Coordinator(replace(BASE, target_accuracy=0.01), devices(), tmp_path / "t").run()
    assert s.stopped_by == "target_accuracy" and s.rounds == 2  # met in round 1, read while round 2 trains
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
    def train(self, rnd, chunk, hyper, **kw):
        if rnd == 3:
            raise RuntimeError("host crash simulated in round 3")
        return super().train(rnd, chunk, hyper, **kw)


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


# build step 3b: async engine
class TrackingDevice(SimDevice):                         # records start/end of each probe
    trace = []

    async def probe(self, *a, **kw):
        self.trace.append(("start", self.device_id))
        await asyncio.sleep(0.05)
        r = await super().probe(*a, **kw)
        self.trace.append(("end", self.device_id))
        return r


def test_probes_run_in_parallel(tmp_path):
    TrackingDevice.trace = []
    devs = [TrackingDevice("a", .05, 1e-3), TrackingDevice("b", .05, 1e-3)]
    Coordinator(replace(BASE, max_rounds=1), devs, tmp_path).run()
    assert [k for k, _ in TrackingDevice.trace] == ["start", "start", "end", "end"]


class HangingDevice(SimDevice):
    async def probe(self, *a, **kw):
        await asyncio.Event().wait()


def test_hung_device_dropped_by_host_timeout(tmp_path):
    cfg = replace(BASE, max_rounds=1, min_devices=1, target_seconds=0.1, deadline_factor=1.0)
    s = Coordinator(cfg, [SimDevice("a", 0.01, 1e-5), HangingDevice("b", 0, 0)], tmp_path).run()
    assert [(e["device"], e["reason"]) for e in events(s) if e["event"] == "dropped"] == [("b", "deadline")]
    assert sum(e["event"] == "result" for e in events(s)) == 1


def test_waits_for_devices_then_runs(tmp_path):
    states = []

    async def main():
        c = Coordinator(replace(BASE, max_rounds=1), [], tmp_path, wait_for_devices=True,
                        on_state=lambda st, r: states.append(st))
        task = asyncio.create_task(c.run_async())
        while "waiting" not in states:  # setup can take longer than any fixed sleep when the tests run in parallel
            await asyncio.sleep(0.01)
        c.join(SimDevice("a", .05, 1e-3))
        await asyncio.sleep(0.05)
        assert c.round == 0
        c.join(SimDevice("b", .05, 1e-3))
        return await task

    s = asyncio.run(main())
    assert s.rounds == 1 and s.stopped_by == "max_rounds"
    assert states[0] == "waiting" and "running" in states and states[-1] == "done"


def test_stop_while_waiting(tmp_path):                   # Review Focus 3
    async def main():
        c = Coordinator(BASE, [], tmp_path, wait_for_devices=True)
        task = asyncio.create_task(c.run_async())
        await asyncio.sleep(0.05)
        c.stop()
        return await asyncio.wait_for(task, 2)

    assert asyncio.run(main()).stopped_by == "stop"


class RejoinTrigger(SimDevice):                          # in round 2, a fresh "b" joins mid-round
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 2:
            self.coordinator.join(SimDevice("b", .05, 1e-3))
        return await super().train(rnd, chunk, hyper, **kw)


def test_rejoin_mid_round_keeps_new_connection(tmp_path):  # Review Focus 1
    a = RejoinTrigger("a", .05, 1e-3)
    b = SimDevice("b", .05, 1e-3, drop_rounds={2}, drop_phase="train")
    c = Coordinator(replace(BASE, min_devices=1), [a, b], tmp_path)
    a.coordinator = c
    s = c.run()
    r3 = next(e for e in events(s) if e["event"] == "round_start" and e["round"] == 3)
    assert r3["devices"] == ["a", "b"]


def test_replay_accepts_config_without_newer_fields(tmp_path):
    from host.experiments.replay import replay
    c = Coordinator(BASE, devices(), tmp_path)
    s = c.run()
    meta = json.loads((s.run_dir / "config.json").read_text())
    del meta["per_sample_s"]                             # as if logged before the field existed (default value)
    (s.run_dir / "config.json").write_text(json.dumps(meta))
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_join_and_leave_after_run_end_are_ignored(tmp_path):  # devices disconnect after the log is closed
    c = Coordinator(BASE, devices(), tmp_path)
    s = c.run()
    late = SimDevice("late", .05, 1e-3)
    c.join(late)
    c.leave(late)
    assert not any(e["device"] == "late" for e in events(s) if "device" in e)


def test_sim_events_carry_gpu_ms(tmp_path):              # build step 5a
    s = Coordinator(replace(BASE, max_rounds=1), devices(), tmp_path).run()
    for e in events(s):
        if e["event"] in ("probe", "result"):
            assert abs(e["gpu_ms"] - e["seconds"] * 1000) < 1e-6


# server-side optimizers (fedopt)
ADAM = replace(BASE, strategy="fedopt", server_optimizer="adam", server_lr=0.05)


def test_fedopt_resume_equals_uninterrupted(tmp_path):
    cfg = replace(ADAM, timing_override=True, max_rounds=4)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 1e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "b")
    stopper.coordinator = b1
    first = b1.run()
    assert first.rounds == 2 and (first.run_dir / "checkpoints" / "opt-round-00002.wgts").exists()
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=first.run_dir)
    b2.run()
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)
    assert b2.strategy.steps == 4


NESTEROV = replace(BASE, strategy="fedopt", server_optimizer="nesterov")


def test_nesterov_resume_and_replay_are_exact(tmp_path):
    from host.experiments.replay import replay
    cfg = replace(NESTEROV, timing_override=True, max_rounds=4)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 1e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "b")
    stopper.coordinator = b1
    first = b1.run()
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=first.run_dir)
    s = b2.run()
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], a.weights[k]) for k in a.weights)


def test_resume_refuses_changed_server_optimizer(tmp_path):
    s = Coordinator(replace(ADAM, max_rounds=2), devices(), tmp_path).run()
    with pytest.raises(ValueError, match="server_optimizer"):
        Coordinator(replace(ADAM, max_rounds=4, server_optimizer="yogi"), devices(), tmp_path, resume_from=s.run_dir)


def test_fedavg_writes_no_optimizer_file(tmp_path):
    s = Coordinator(BASE, devices(), tmp_path).run()
    assert not list((s.run_dir / "checkpoints").glob("opt-round-*"))


def test_fedopt_replay_reproduces_run(tmp_path):
    from host.experiments.replay import replay
    devs = [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3, drop_rounds={2}, drop_phase="train")]
    c = Coordinator(replace(BASE, min_devices=1, strategy="fedopt", server_optimizer="yogi"), devs, tmp_path)
    s = c.run()
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_fedopt_crash_resume_replay(tmp_path):
    from host.experiments.replay import replay
    cfg = replace(BASE, max_rounds=4, checkpoint_every=2, strategy="fedopt", server_optimizer="momentum")
    c1 = Coordinator(cfg, [CrashingDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3)], tmp_path)
    with pytest.raises(RuntimeError):
        c1.run()
    c2 = Coordinator(cfg, devices(), tmp_path, resume_from=c1.log.dir)
    c2.run()
    replayed = replay(c1.log.dir)
    assert all(torch.equal(replayed[k], c2.weights[k]) for k in c2.weights)


def test_fedopt_compare_per_round_is_exact(tmp_path):
    from host.experiments.replay import compare
    s = Coordinator(replace(ADAM, checkpoint_every=1, max_rounds=3), devices(), tmp_path).run()
    assert compare(s.run_dir)["per_round"] == {"1": 0.0, "2": 0.0, "3": 0.0}


COSINE = replace(BASE, max_rounds=4, lr=0.1, lr_schedule="cosine", lr_min=0.01, lr_warmup=1, verify_every=1,
                 quick_checks=True)


def test_cosine_lr_reaches_devices_checks_and_replay(tmp_path):
    from host.experiments.config import lr_at
    from host.experiments.replay import replay
    c = Coordinator(replace(COSINE, min_devices=1), devices(), tmp_path)
    s = c.run()
    ev = events(s)
    assert [e["lr"] for e in ev if e["event"] == "round_start"] == [lr_at(COSINE, r) for r in range(1, 5)]
    checks = [e for e in ev if e["event"] == "verify"]
    assert {e["level"] for e in checks} >= {"quick", "periodic"} and all(e["ok"] for e in checks)
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_cosine_resume_continues_the_schedule(tmp_path):
    from host.experiments.config import lr_at
    cfg = replace(COSINE, timing_override=True)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 1e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "b")
    stopper.coordinator = b1
    first = b1.run()
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=first.run_dir)
    second = b2.run()
    ev = events(second)
    resumed = next(i for i, e in enumerate(ev) if e["event"] == "run_resumed")
    after = [(e["round"], e["lr"]) for e in ev[resumed:] if e["event"] == "round_start"]
    assert after and all(lr == lr_at(cfg, r) for r, lr in after)
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)


def test_build_run_text_split():
    from host.coordinator.engine import build_run
    from host.data import split_train_test
    from host.models.shakespeare import read_text, windows
    cfg = RunConfig(model="gpt-tiny", test_fraction=0.1)
    plain = build_run(cfg)
    assert torch.equal(plain.x, windows(read_text(), 16)[0])
    want_train, _, want_test = split_train_test(len(plain.x), 0.1, 0)
    assert torch.equal(plain.train_idx, want_train) and torch.equal(plain.test_idx, want_test)
    strided = build_run(replace(cfg, window_stride=4))
    x_text = torch.cat([strided.x[i] for i in strided.test_idx[:3]])  # test windows are consecutive text
    assert torch.equal(x_text[16:32], strided.x[strided.test_idx[1]])
    assert 3.5 < len(strided.train_idx) / len(plain.train_idx) < 4.5
    end_train = (strided.train_idx.max() * 4 + 16 + 1).item()                 # last character a train row covers
    assert end_train <= (strided.test_idx.min() * 4).item()                  # before the first test row starts


def test_cosine_continued_with_more_rounds_replays_exactly(tmp_path):    # final review I1
    from host.experiments.replay import replay
    first = Coordinator(replace(COSINE, min_devices=1), devices(), tmp_path)
    s = first.run()
    more = Coordinator(replace(COSINE, min_devices=1, max_rounds=8), devices(), tmp_path, resume_from=s.run_dir)
    more.run()
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], more.weights[k]) for k in more.weights)


def test_resume_refuses_a_new_key_an_old_run_did_not_have(tmp_path):   # final review I2
    s = Coordinator(BASE, devices(), tmp_path).run()
    path = s.run_dir / "config.json"
    saved = json.loads(path.read_text())
    del saved["lr_schedule"], saved["window_stride"]                # a run folder from before these keys
    path.write_text(json.dumps(saved))
    Coordinator(BASE, devices(), tmp_path, resume_from=s.run_dir)   # defaults: same run, accepted
    with pytest.raises(ValueError, match="lr_schedule"):
        Coordinator(replace(BASE, lr_schedule="cosine"), devices(), tmp_path, resume_from=s.run_dir)


def test_defaults_keep_the_old_split_and_no_validation_set(tmp_path):
    c = Coordinator(BASE, devices(), tmp_path / "a")
    setup = build_run(BASE)
    perm = torch.randperm(len(setup.x), generator=torch.Generator().manual_seed(BASE.seed))
    n_test = round(len(setup.x) * BASE.test_fraction)
    assert setup.test_idx.tolist() == perm[:n_test].tolist() and setup.train_idx.tolist() == perm[n_test:].tolist()
    assert len(setup.val_idx) == 0 and c.val_x is None
    c.log.close()


def test_empty_validation_set_is_refused():
    with pytest.raises(ValueError, match="no validation rows"):
        build_run(replace(BASE, val_fraction=1e-6))


def test_eval_events_carry_validation_metrics(tmp_path):
    s = Coordinator(replace(BASE, val_fraction=0.2), devices(), tmp_path / "v").run()
    evals = [e for e in events(s) if e["event"] == "eval"]
    assert len(evals) == 3 and all({"loss", "accuracy", "val_loss", "val_accuracy"} <= set(e) for e in evals)
    s0 = Coordinator(BASE, devices(), tmp_path / "n").run()
    assert all("val_loss" not in e for e in events(s0))


def test_targets_read_the_validation_set(tmp_path, monkeypatch):
    real = engine.evaluate

    def fake(model, loss_fn, weights, x, y):  # the validation set is the smaller one at 0.1 vs 0.2
        m = real(model, loss_fn, weights, x, y)
        return {**m, "accuracy": 1.0} if len(x) == n_val else {**m, "accuracy": 0.0}
    cfg = replace(BASE, val_fraction=0.1, target_accuracy=0.9, max_rounds=5)
    n_val = len(build_run(cfg).val_idx)
    monkeypatch.setattr(engine, "evaluate", fake)
    s = Coordinator(cfg, devices(), tmp_path / "t").run()
    assert s.stopped_by == "target_accuracy" and s.rounds == 2 and s.accuracy == 0.0


def test_better_ignores_nan():
    nan = float("nan")
    assert better(0.5, None) and better(0.5, nan) and better(0.4, 0.5)
    assert not better(nan, 0.5) and not better(nan, None) and not better(0.5, 0.5)


def test_best_tracks_the_lowest_validation_loss(tmp_path, monkeypatch):
    slow_evaluation(monkeypatch, 0.05)  # the next round's weights exist by the time a round's best is written
    cfg = replace(BASE, val_fraction=0.2, max_rounds=6, checkpoint_every=1)
    s = Coordinator(cfg, devices(), tmp_path / "b").run()
    ev = events(s)
    losses = {e["round"]: e["val_loss"] for e in ev if e["event"] in ("eval", "best")}  # round 0 comes from `best`
    lowest = min(losses, key=lambda r: (losses[r], r))
    rnd, weights, info = RunLog.read_best(s.run_dir)
    assert rnd == lowest == s.best_round and info["val_loss"] == losses[lowest] and s.best_loss == info["loss"]
    if rnd:
        assert all(torch.equal(weights[k], v) for k, v in checkpoint(s, rnd).items())
    seen, running = [], float("inf")
    for r in sorted(losses):
        if losses[r] < running:
            running = losses[r]
            seen.append(r)
    assert [e["round"] for e in ev if e["event"] == "best"] == seen
    assert next(e for e in ev if e["event"] == "run_end")["best_round"] == rnd


def test_without_a_validation_set_the_test_loss_picks_the_best(tmp_path):
    s = Coordinator(BASE, devices(), tmp_path / "t").run()
    assert RunLog.read_best(s.run_dir)[2]["loss"] == s.best_loss and "val_loss" not in RunLog.read_best(s.run_dir)[2]


def test_resume_keeps_the_best_so_far(tmp_path):
    cfg = replace(BASE, val_fraction=0.2, checkpoint_every=2, timing_override=True)  # resumed == uninterrupted
    full = Coordinator(replace(cfg, max_rounds=6), devices(), tmp_path / "full").run()
    part = Coordinator(replace(cfg, max_rounds=4), devices(), tmp_path / "part").run()
    resumed = Coordinator(replace(cfg, max_rounds=6), devices(), tmp_path / "part", resume_from=part.run_dir).run()
    assert RunLog.read_best(resumed.run_dir)[2] == RunLog.read_best(full.run_dir)[2]


def test_resume_from_a_checkpoint_older_than_the_best(tmp_path, monkeypatch):  # Review Focus 1
    cfg = replace(BASE, val_fraction=0.1, checkpoint_every=2, max_rounds=3, timing_override=True)
    n_val, val_losses = len(build_run(cfg).val_idx), iter([4.0, 3.0, 2.0, 1.0])  # rounds 0..3: best at round 3

    def falling(model, loss_fn, weights, x, y):
        return {"loss": next(val_losses) if len(x) == n_val else 1.0, "accuracy": 0.5}
    monkeypatch.setattr(engine, "evaluate", falling)
    s = Coordinator(cfg, devices(), tmp_path / "c").run()
    assert RunLog.read_best(s.run_dir)[0] == 3
    for p in (s.run_dir / "checkpoints").glob("round-00003.*"):  # as if it crashed after round 3's best
        p.unlink()
    monkeypatch.setattr(engine, "evaluate", lambda *a: {"loss": 5.0, "accuracy": 0.5})  # never beats round 3
    r = Coordinator(replace(cfg, max_rounds=10, patience=2), devices(), tmp_path / "c", resume_from=s.run_dir).run()
    ev = events(r)
    resumed = next(i for i, e in enumerate(ev) if e["event"] == "run_resumed")
    assert (r.stopped_by, r.rounds, r.best_round) == ("patience", 6, 3)  # counted from round 3, not from round 2; read a round late
    assert not [e for e in ev[resumed:] if e["event"] == "best"] and RunLog.read_best(r.run_dir)[0] == 3


# a constant loss, so no round beats round 0. lr = 0 is not enough: FedAvg sums w * n_i / total, which changes the
# last bits of the weights unless the devices trained equal sample counts.
def flat(monkeypatch):
    monkeypatch.setattr(engine, "evaluate", lambda *a: {"loss": 1.0, "accuracy": 0.5})


def test_patience_stops_after_rounds_without_improvement(tmp_path, monkeypatch):
    flat(monkeypatch)
    cfg = replace(BASE, val_fraction=0.2, patience=2, max_rounds=10)
    s = Coordinator(cfg, devices(), tmp_path / "p").run()
    assert (s.stopped_by, s.rounds, s.best_round) == ("patience", 3, 0)  # two rounds without a better one, read a round late
    off = Coordinator(replace(cfg, patience=0, max_rounds=4), devices(), tmp_path / "o").run()
    assert (off.stopped_by, off.rounds) == ("max_rounds", 4)


def test_resume_may_change_patience(tmp_path, monkeypatch):
    flat(monkeypatch)
    cfg = replace(BASE, checkpoint_every=1, max_rounds=2)
    s = Coordinator(cfg, devices(), tmp_path / "r").run()
    r = Coordinator(replace(cfg, max_rounds=10, patience=3), devices(), tmp_path / "r", resume_from=s.run_dir).run()
    assert (r.stopped_by, r.rounds) == ("patience", 4)


def test_build_run_checks_the_held_out_fractions():  # a config built in code skips load_config's check
    for bad in ({"val_fraction": -0.1}, {"val_fraction": 0.5, "test_fraction": 0.5}):
        with pytest.raises(ValueError, match="val_fraction"):
            build_run(replace(BASE, **bad))


DROP = RunConfig(name="d", model="gpt-tiny", optimizer="adamw", lr=1e-3, dropout=0.2, max_rounds=3, verify_every=1,
                 quick_checks=True, target_seconds=0.3, min_devices=2, test_fraction=0.1)


def test_dropout_run_checks_and_replays(tmp_path):                         # Review Focus 3
    from host.experiments.replay import replay
    c = Coordinator(DROP, devices(), tmp_path)
    s = c.run()
    ev = events(s)
    checks = [e for e in ev if e["event"] == "verify"]
    assert {e["level"] for e in checks} >= {"quick", "join", "periodic"} and all(e["ok"] for e in checks)
    seeds = [(e["device"], e["seed"]) for e in ev if e["event"] == "probe"]
    assert len(seeds) == 6 and len({sd for _, sd in seeds}) == 6
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_evaluation_has_dropout_off(tmp_path):                             # Review Focus 5
    from host.coordinator.evaluate import evaluate
    setup = build_run(DROP)
    assert not setup.model.training
    x, y = setup.x[setup.test_idx[:16]], setup.y[setup.test_idx[:16]]
    first, second = (evaluate(setup.model, setup.loss_fn, setup.weights, x, y) for _ in range(2))
    assert first == second


# float16 transfers (docs/superpowers/specs/2026-11-13-float16-transfer-design.md)
F16 = replace(BASE, weights="float16")


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compress_uploads"])
def test_float16_run_trains_from_float16_weights_and_replays_exactly(tmp_path, compress):
    from host.experiments.replay import replay
    from host.transfer import representable
    c = Coordinator(replace(F16, max_rounds=4, checkpoint_every=1, compress_uploads=compress), devices(), tmp_path)
    s = c.run()
    assert all(v["ok"] for v in (e for e in events(s) if e["event"] == "verify"))
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)
    assert not all(representable(t) for t in c.weights.values())  # the master keeps float32 bits


def test_float16_resume_and_fedopt_replay_exactly(tmp_path):
    from host.experiments.replay import replay
    cfg = replace(ADAM, weights="float16", timing_override=True, max_rounds=4)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 1e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 1e-3)], tmp_path / "b")
    stopper.coordinator = b1
    first = b1.run()
    assert first.rounds == 2
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=first.run_dir)
    s = b2.run()
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], a.weights[k]) for k in a.weights)


@pytest.mark.parametrize("was, now", [(F16, BASE), (BASE, F16), (F16, replace(F16, compress_uploads=True))],
                         ids=["float16 -> float32", "float32 -> float16", "compress_uploads off -> on"])
def test_resume_refuses_a_changed_weights_setting(tmp_path, was, now):  # Review Focus 4; final review, Minor 5
    s = Coordinator(replace(was, max_rounds=2), devices(), tmp_path).run()
    with pytest.raises(ValueError, match="config differs from the run.s config.json in (weights|compress_uploads)"):
        Coordinator(replace(now, max_rounds=4), devices(), tmp_path, resume_from=s.run_dir)


def test_weights_too_big_for_float16_are_refused(tmp_path, monkeypatch):
    real = engine.build_run

    def big(cfg):
        setup = real(cfg)
        k = next(iter(setup.weights))
        setup.weights[k] = setup.weights[k].clone().fill_(7e4)
        return setup
    monkeypatch.setattr(engine, "build_run", big)
    with pytest.raises(ValueError, match="float16"):
        Coordinator(F16, devices(), tmp_path)


# ---- evaluation while the next round trains (docs/superpowers/specs/2026-12-25-background-evaluation-design.md) ----
def slow_evaluation(monkeypatch, seconds, running=None):
    """engine.evaluate takes `seconds` more; running: a list that gets the number of evaluations at once."""
    real, lock, now = engine.evaluate, threading.Lock(), [0]

    def slow(*a):
        with lock:
            now[0] += 1
            if running is not None:
                running.append(now[0])
        time.sleep(seconds)
        try:
            return real(*a)
        finally:
            with lock:
                now[0] -= 1
    monkeypatch.setattr(engine, "evaluate", slow)


def test_next_round_does_not_wait_for_evaluation(tmp_path, monkeypatch):
    slow_evaluation(monkeypatch, 0.3)
    s = Coordinator(BASE, devices(), tmp_path).run()
    order = [(e["event"], e["round"]) for e in events(s) if e["event"] in ("round_start", "eval", "run_end")]
    assert order.index(("round_start", 2)) < order.index(("eval", 1))
    assert [r for k, r in order if k == "eval"] == [1, 2, 3] and order[-1] == ("run_end", 3)
    last = [e for e in events(s) if e["event"] == "eval"][-1]
    assert events(s)[-1]["loss"] == last["loss"] == s.loss


def test_slow_evaluations_stay_in_order(tmp_path, monkeypatch):            # Review Focus 3
    running = []
    slow_evaluation(monkeypatch, 0.2, running)
    s = Coordinator(replace(BASE, max_rounds=5), devices(), tmp_path).run()
    assert max(running) == 1 and [e["round"] for e in events(s) if e["event"] == "eval"] == [1, 2, 3, 4, 5]


def test_target_stops_one_round_later(tmp_path):
    s = Coordinator(replace(BASE, max_rounds=10, target_accuracy=0.01, checkpoint_every=10), devices(), tmp_path).run()
    assert (s.stopped_by, s.rounds) == ("target_accuracy", 2)
    ev = events(s)
    assert [e["round"] for e in ev if e["event"] == "eval"] == [1, 2] and ev[-1]["round"] == 2
    assert RunLog.read_latest_checkpoint(s.run_dir)[0] == 2                 # the round after is kept


def test_target_met_on_the_last_round(tmp_path):                            # Review Focus 4
    s = Coordinator(replace(BASE, max_rounds=1, target_accuracy=0.01), devices(), tmp_path).run()
    assert (s.stopped_by, s.rounds) == ("target_accuracy", 1)


def test_target_met_before_a_pause_ends_the_run(tmp_path, monkeypatch):     # Review Focus 1
    slow_evaluation(monkeypatch, 0.2)
    devs = [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3, drop_rounds={1})]
    c = Coordinator(replace(BASE, target_accuracy=0.01), devs, tmp_path, wait_for_devices=True)

    async def main():
        return await asyncio.wait_for(c.run_async(), 10)

    s = asyncio.run(main())
    assert (s.stopped_by, s.rounds) == ("target_accuracy", 1)
    assert not [e for e in events(s) if e["event"] == "paused"]


def test_force_stop_drops_the_running_evaluation(tmp_path, monkeypatch):    # Review Focus 2
    slow_evaluation(monkeypatch, 0.5)
    errors = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: errors.append(ctx))
        c = Coordinator(replace(BASE, max_rounds=50), devices(), tmp_path)
        task = asyncio.create_task(c.run_async())
        while c.round < 2:  # round 1's evaluation runs while round 2 trains
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.8)  # the evaluation's thread finishes after the log closed
        return c

    c = asyncio.run(main())
    assert errors == [] and RunLog.read_best(c.log.dir)[0] == 0
    kinds = [json.loads(x)["event"] for x in (c.log.dir / "events.jsonl").read_text().splitlines()]
    assert "round_start" in kinds and "eval" not in kinds


def test_failed_evaluation_ends_the_run(tmp_path, monkeypatch):
    real, calls = engine.evaluate, []

    def failing(*a):
        calls.append(1)
        if len(calls) == 2:  # the evaluation after round 1
            raise RuntimeError("out of memory")
        return real(*a)
    monkeypatch.setattr(engine, "evaluate", failing)
    with pytest.raises(RuntimeError, match="out of memory"):
        Coordinator(replace(BASE, max_rounds=10), devices(), tmp_path).run()


def test_virtual_time_stops_at_once(tmp_path):  # simulated comparisons keep their stop round and time
    c = Coordinator(replace(BASE, max_rounds=10, target_accuracy=0.01), devices(), tmp_path)
    s, _ = run_virtual(c.run_async())
    assert (s.stopped_by, s.rounds) == ("target_accuracy", 1)


# ---- time between rounds (docs/superpowers/plans/2027-01-01-time-between-rounds.md) ----
def test_evaluation_waits_for_the_next_rounds_first_probe(tmp_path, monkeypatch):  # packing the weights has the CPU first
    TrackingDevice.trace = trace = []
    real = engine.evaluate
    monkeypatch.setattr(engine, "evaluate", lambda *a: (trace.append(("eval", None)), real(*a))[1])
    devs = [TrackingDevice("a", .05, 1e-3), TrackingDevice("b", .05, 1e-3)]
    Coordinator(replace(BASE, max_rounds=2), devs, tmp_path).run()
    at = lambda kind, n: [i for i, (k, _) in enumerate(trace) if k == kind][n]  # noqa: E731
    assert at("eval", 1) > at("end", 2)  # round 1's evaluation, after the first probe of round 2


def test_evaluated_when_every_probe_of_the_next_round_fails(tmp_path):     # Review Focus
    devs = [SimDevice("a", 0.05, 1e-3, drop_rounds={2}), SimDevice("b", 0.05, 1e-3, drop_rounds={2})]
    s = Coordinator(BASE, devs, tmp_path).run()
    assert s.stopped_by == "no_devices" and [e["round"] for e in events(s) if e["event"] == "eval"] == [1, 2]


def slow_and_fast(**slow):
    return [SimDevice("a", 0.1, 2e-3, wait=True, **slow), SimDevice("b", 0.02, 5e-4, wait=True)]


def by_round(s):
    """[(event, device), ...] of each round's probe and job events, in the order they were logged."""
    out = []
    for e in events(s):
        if e["event"] == "round_start":
            out.append([])
        elif e["event"] in ("probe", "job"):
            out[-1].append((e["event"], e["device"]))
    return out


def test_a_fast_devices_job_does_not_wait_for_a_slow_probe(tmp_path):
    from host.experiments.replay import replay
    s, _ = run_virtual(Coordinator(BASE, slow_and_fast(), tmp_path).run_async())
    assert by_round(s) == [[("probe", "b"), ("job", "b"), ("probe", "a"), ("job", "a")]] * 3
    assert all(torch.equal(v, checkpoint(s, 3)[k]) for k, v in replay(s.run_dir).items())


def test_fixed_timing_hands_out_chunks_in_device_order(tmp_path):  # deterministic mode: the same samples every time
    cfg = replace(BASE, timing_override=True, deadline_factor=100)
    s, _ = run_virtual(Coordinator(cfg, slow_and_fast(), tmp_path).run_async())
    assert by_round(s) == [[("probe", "b"), ("probe", "a"), ("job", "a"), ("job", "b")]] * 3


def test_a_slow_probe_dropped_while_another_trains(tmp_path):             # Review Focus
    stalls = iter([100.0])
    devs = slow_and_fast(stalls=lambda: next(stalls, 0.0))
    devs[0].alive = True  # still connected: back in round 2
    s, _ = run_virtual(Coordinator(replace(BASE, max_rounds=2), devs, tmp_path).run_async())
    ev = events(s)
    assert [(e["device"], e["reason"], e["phase"]) for e in ev if e["event"] == "dropped"] == [("a", "deadline", "probe")]
    served = [load_samples(s.run_dir, e) for e in ev if e["event"] in ("probe", "job")]
    assert len(served) == 6  # round 1: b's probe and job; round 2: both devices'
    flat = [i for part in served for i in part]
    assert len(set(flat)) == len(flat)
    assert sorted(flat) == sorted(SamplePool(build_run(BASE).train_idx, BASE.seed).take(len(flat)).tolist())  # a's returned ones included
