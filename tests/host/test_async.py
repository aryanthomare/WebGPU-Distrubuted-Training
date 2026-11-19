"""Asynchronous training (docs/superpowers/specs/2026-11-10-async-design.md): config, engine, replay, resume."""
import asyncio
import json
from dataclasses import replace

import pytest
import torch

from host.coordinator.engine import Coordinator, build_run
from host.coordinator.sim import SimDevice
from host.coordinator.simclock import run_virtual
from host.coordinator.verify import _round
from host.encoding import decode_tensor_set
from host.experiments.config import RunConfig, buffer_size, load_config
from host.experiments.runlog import RunLog, load_samples


def _write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_config_mode_and_buffer(tmp_path):
    cfg = load_config(_write(tmp_path, '[rounds]\nmode = "async"\nbuffer = 3\n'))
    assert (cfg.mode, cfg.buffer) == ("async", 3)
    assert RunConfig().mode == "sync" and RunConfig().buffer is None
    assert buffer_size(RunConfig(mode="async", min_devices=2)) == 2
    assert buffer_size(cfg) == 3
    with pytest.raises(ValueError, match="mode"):
        load_config(_write(tmp_path, '[rounds]\nmode = "both"\n'))
    for bad in ("0", "1.5", "true"):
        with pytest.raises(ValueError, match="buffer"):
            load_config(_write(tmp_path, f'[rounds]\nmode = "async"\nbuffer = {bad}\n'))
    with pytest.raises(ValueError, match="buffer"):
        load_config(_write(tmp_path, '[rounds]\nbuffer = 2\n'))  # sync mode has no buffer


# ---- the async engine (simulated devices on the virtual clock) ----
from host.coordinator.async_engine import AsyncCoordinator, make_coordinator, staleness_weight  # noqa: E402

A = RunConfig(name="async", mode="async", buffer=2, target_seconds=0.3, max_rounds=3, timing_override=True,
              fixed_s=0.05, per_sample_s=1e-3, min_devices=2, checkpoint_every=2, verify_every=2)


def dev(name, per=1e-3, cls=SimDevice, **kw):
    return cls(name, 0.05, per, wait=True, **kw)


def run(cfg, devices, path, **kw):
    c = make_coordinator(cfg, devices, path, **kw)
    for d in devices:
        if hasattr(d, "coordinator"):
            d.coordinator = c
    summary, seconds = run_virtual(c.run_async())
    ev = [json.loads(line) for line in (summary.run_dir / "events.jsonl").read_text().splitlines()]
    return c, summary, ev


def of(ev, kind):
    return [e for e in ev if e["event"] == kind]


def test_make_coordinator_picks_by_mode(tmp_path):
    assert type(make_coordinator(RunConfig(), [], tmp_path / "s")) is Coordinator
    assert type(make_coordinator(A, [], tmp_path / "a")) is AsyncCoordinator


def test_k_results_make_one_version(tmp_path):
    c, s, ev = run(A, [dev("a"), dev("b")], tmp_path)
    applies = of(ev, "apply")
    assert [a["round"] for a in applies] == [1, 2, 3] and all(len(a["jobs"]) == 2 for a in applies)
    assert [e["round"] for e in of(ev, "eval")] == [1, 2, 3]
    assert s.stopped_by == "max_rounds" and s.rounds == 3 and c.round == 3
    assert of(ev, "run_start")[0]["mode"] == "async" and of(ev, "run_start")[0]["buffer"] == 2


def test_staleness_weights_are_applied(tmp_path):
    assert staleness_weight(0) == 1.0 and staleness_weight(3) == 0.5
    cfg = replace(A, buffer=1, max_rounds=6, checkpoint_every=1, strategy="fedavg")
    c, s, ev = run(cfg, [dev("a"), dev("b", 2.5e-3)], tmp_path)
    jobs = {}
    for e in ev:
        if e["event"] in ("probe", "job"):
            jobs.setdefault(e["job"], {})[e["event"]] = load_samples(s.run_dir, e)
    stale = [(a["round"], j) for a in of(ev, "apply") for j in a["jobs"] if j["staleness"] > 0]
    assert any(j["device"] == "b" and j["staleness"] >= 2 for _, j in stale)  # the slow device lags most
    setup = build_run(cfg)
    ckpt = lambda r: setup.weights if r == 0 else decode_tensor_set(  # noqa: E731
        (s.run_dir / "checkpoints" / f"round-{r:05d}.wgts").read_bytes())
    version, j = stale[0]
    start, g = ckpt(j["version"]), ckpt(version - 1)
    batch = lambda idx: {"x": setup.x[torch.tensor(idx)], "y": setup.y[torch.tensor(idx)]}  # noqa: E731
    r, _, _ = _round(setup.ir, {**start, **setup.consts}, batch(jobs[j["job"]]["probe"]), batch(jobs[j["job"]]["job"]),
                     {"lr": cfg.lr})
    w = staleness_weight(j["staleness"])
    assert j["weight"] == w
    got = ckpt(version)
    assert all(torch.equal(got[k], g[k] + w * (r[k] - start[k])) for k in got)


def test_slow_device_does_fewer_jobs_and_reports_stale(tmp_path):
    # fixed chunk sizes (timing_override): the 2.5x slower device can't keep up, and nobody waits for it
    c, s, ev = run(replace(A, buffer=1, max_rounds=20), [dev("a"), dev("b", 2.5e-3)], tmp_path)
    starts = [e["device"] for e in of(ev, "job_start")]
    assert starts.count("a") >= 2 * starts.count("b") > 0


def test_buffer_one_and_fedopt(tmp_path):
    cfg = replace(A, buffer=1, max_rounds=5, strategy="fedopt", server_optimizer="momentum")
    c, s, ev = run(cfg, [dev("a"), dev("b", 2e-3)], tmp_path)
    assert s.stopped_by == "max_rounds" and len(of(ev, "apply")) == 5


class LiveSim(SimDevice):
    alive = True  # still connected after a drop (a network device's deadline miss)


def test_drop_returns_samples_and_device_continues(tmp_path):
    c, s, ev = run(replace(A, max_rounds=4), [dev("a"), dev("b", cls=LiveSim, drop_rounds={2}, drop_phase="train")],
                   tmp_path)
    (drop,) = of(ev, "dropped")
    assert (drop["job"], drop["device"], drop["phase"]) == (2, "b", "train")
    i = ev.index(drop)
    dropped_samples = [x for e in ev[:i] if e["event"] in ("probe", "job") and e["job"] == 2
                       for x in load_samples(s.run_dir, e)]
    next_probe = next(e for e in ev[i:] if e["event"] == "probe")
    assert load_samples(s.run_dir, next_probe) == dropped_samples[:A.batch_size]
    assert any(e["device"] == "b" and e["job"] > 2 for e in of(ev, "job_start"))
    assert c.versions == {} and s.stopped_by == "max_rounds"


class Leaver(SimDevice):
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 1:
            self.coordinator.leave(self)
            asyncio.get_running_loop().call_later(5.0, self.coordinator.join, self)
        return await super().train(rnd, chunk, hyper, **kw)


def test_pause_below_min_devices(tmp_path):
    c, s, ev = run(replace(A, max_rounds=3), [dev("a", cls=Leaver), dev("b")], tmp_path, wait_for_devices=True)
    kinds = [e["event"] for e in ev]
    paused, joined = kinds.index("paused"), kinds.index("joined")
    assert paused < joined and "job_start" not in kinds[paused:joined]
    assert "job_start" in kinds[joined:] and s.stopped_by == "max_rounds"


class Stopper(SimDevice):
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 2:
            self.coordinator.stop()
        return await super().train(rnd, chunk, hyper, **kw)


def test_stop_applies_partial_buffer(tmp_path):
    c, s, ev = run(replace(A, buffer=3, max_rounds=10), [dev("a"), dev("b", cls=Stopper)], tmp_path)
    applies = of(ev, "apply")
    assert len(applies) == 1 and len(applies[0]["jobs"]) == 2
    kinds = [e["event"] for e in ev]
    assert kinds.index("apply") < kinds.index("checkpoint") < kinds.index("run_end")
    assert s.stopped_by == "stop" and of(ev, "checkpoint")[-1]["round"] == 1
    saved = decode_tensor_set((s.run_dir / "checkpoints" / "round-00001.wgts").read_bytes())
    assert all(torch.equal(saved[k], c.weights[k]) for k in c.weights)


def test_target_stop_discards_in_flight(tmp_path):
    c, s, ev = run(replace(A, target_loss=10.0, max_rounds=10), [dev("a"), dev("b")], tmp_path)
    assert s.stopped_by == "target_loss" and len(of(ev, "apply")) == 1
    discarded = of(ev, "discarded")
    assert discarded and all(e["reason"] == "run_end" for e in discarded)
    kinds = [e["event"] for e in ev]
    assert "apply" not in kinds[kinds.index("eval"):]


def test_verification_per_job(tmp_path):
    c, s, ev = run(replace(A, max_rounds=4), [dev("a"), dev("b")], tmp_path / "rules")
    verifies = of(ev, "verify")
    first_job = {}
    for e in of(ev, "result"):
        first_job.setdefault(e["device"], e["job"])
    joins = [e for e in verifies if e["level"] == "join"]
    assert sorted((e["device"], e["job"]) for e in joins) == sorted(first_job.items())
    assert [e["round"] for e in verifies if e["level"] == "periodic"] == [2, 4]
    assert [e for e in verifies if e["level"] == "quick"] == []
    assert all("job" in e and e["ok"] for e in verifies)

    c, s, ev = run(replace(A, max_rounds=4, quick_checks=True), [dev("a"), dev("b")], tmp_path / "quick")
    verifies = of(ev, "verify")
    joined = {e["job"] for e in verifies if e["level"] == "join"}
    quick = [e for e in verifies if e["level"] == "quick"]
    assert sorted(e["job"] for e in quick) == sorted(e["job"] for e in of(ev, "result") if e["job"] not in joined)
    assert all(e["steps"] == 2 for e in quick) and all(e["ok"] for e in verifies)


def test_async_periodic_skips_a_join_checked_job(tmp_path):         # Review Focus 5
    c, s, ev = run(replace(A, verify_every=1, max_rounds=1), [dev("a"), dev("b")], tmp_path)
    (apply,) = of(ev, "apply")
    assert sorted(j["device"] for j in apply["jobs"]) == ["a", "b"]  # version 1 holds both first jobs
    assert sorted((e["level"], e["device"]) for e in of(ev, "verify")) == [("join", "a"), ("join", "b")]


class Rejoiner(SimDevice):
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 1:  # a new connection with the same ID arrives while this job is still running
            self.coordinator.join(SimDevice("a", 0.05, 1e-3, wait=True))
        return await super().train(rnd, chunk, hyper, **kw)


def test_rejoin_does_not_start_a_second_loop(tmp_path):
    c, s, ev = run(replace(A, max_rounds=3), [dev("a", cls=Rejoiner), dev("b")], tmp_path)
    open_jobs = {}
    for e in ev:
        if e["event"] == "job_start":
            assert e["device"] not in open_jobs, f"two jobs at once for {e['device']}"
            open_jobs[e["device"]] = e["job"]
        elif e["event"] in ("result", "dropped") and open_jobs.get(e["device"]) == e["job"]:
            del open_jobs[e["device"]]
    assert any(e["device"] == "a" and e["job"] == 1 and e["reason"] == "replaced" for e in of(ev, "dropped"))
    assert s.stopped_by == "max_rounds"


# ---- replay and resume ----
from host.experiments.replay import compare  # noqa: E402


def test_async_replay_is_exact(tmp_path):
    cfg = replace(A, max_rounds=8, checkpoint_every=1, strategy="fedopt", server_optimizer="adam")
    c, s, ev = run(cfg, [dev("a"), dev("b", 2.5e-3)], tmp_path)
    result = compare(s.run_dir)
    assert result["max_rel_err"] == 0.0 and result["round"] == 8, result
    assert len(result["per_round"]) == 8 and set(result["per_round"].values()) == {0.0}, result


def test_same_start_version_different_staleness(tmp_path):  # Review Focus 2
    c, s, ev = run(replace(A, buffer=1, max_rounds=6, checkpoint_every=1), [dev("a"), dev("b")], tmp_path)
    by_version = {}
    for a in of(ev, "apply"):
        for j in a["jobs"]:
            by_version.setdefault(j["version"], set()).add(j["staleness"])
    assert any(len(st) > 1 for st in by_version.values()), by_version
    result = compare(s.run_dir)
    assert result["max_rel_err"] == 0.0 and set(result["per_round"].values()) == {0.0}, result


class Crasher(SimDevice):
    run_task = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd >= 7 and not self.run_task.done():
            self.run_task.cancel()  # the host dies mid-job
            await asyncio.sleep(1)
        return await super().train(rnd, chunk, hyper, **kw)


def test_async_resume_serves_in_flight_samples_again(tmp_path):  # Review Focus 5
    cfg = replace(A, max_rounds=6, checkpoint_every=2)
    crasher = dev("b", cls=Crasher)

    async def crash():
        c1 = make_coordinator(cfg, [dev("a"), crasher], tmp_path)
        crasher.run_task = task = asyncio.ensure_future(c1.run_async())
        with pytest.raises(asyncio.CancelledError):
            await task
        return c1

    c1, _ = run_virtual(crash())
    run_dir = c1.log.dir
    ev = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    ckpt_at = max(i for i, e in enumerate(ev) if e["event"] == "checkpoint")
    version = ev[ckpt_at]["round"]
    applied = {j["job"] for a in of(ev[:ckpt_at], "apply") for j in a["jobs"]}
    gone = {e["job"] for e in of(ev[:ckpt_at], "dropped")}
    pending = [e["job"] for e in of(ev[:ckpt_at], "job_start") if e["job"] not in applied | gone]
    assert pending, "the crash test needs a job in flight at the checkpoint"
    first_probe = next(e for e in ev if e["event"] == "probe" and e["job"] == pending[0])

    c2, s, ev2 = run(cfg, [dev("a"), dev("b")], tmp_path, resume_from=run_dir)
    resumed = ev2[next(i for i, e in enumerate(ev2) if e["event"] == "run_resumed"):]
    assert resumed[0]["round"] == version
    next_probe = next(e for e in resumed if e["event"] == "probe")
    assert load_samples(run_dir, next_probe) == load_samples(run_dir, first_probe)
    starts = [e["job"] for e in of(ev2, "job_start")]
    assert len(starts) == len(set(starts)), "job numbers repeat after the resume"
    assert s.stopped_by == "max_rounds" and compare(run_dir)["max_rel_err"] == 0.0


# ---- final review fixes ----
import time  # noqa: E402

import host.coordinator.engine as engine  # noqa: E402  (both engines evaluate through engine.evaluate)


def test_error_in_a_device_loop_ends_the_run(tmp_path, monkeypatch):  # final review Important 1
    real, calls = engine.evaluate, []

    def flaky(*a):
        calls.append(1)
        if len(calls) == 3:  # the evaluation after version 2
            raise RuntimeError("checkpoint folder locked")
        return real(*a)

    monkeypatch.setattr(engine, "evaluate", flaky)
    c = make_coordinator(replace(A, max_rounds=6), [dev("a"), dev("b")], tmp_path)
    with pytest.raises(RuntimeError, match="locked"):
        run_virtual(c.run_async())


def test_devices_do_not_wait_behind_evaluation(tmp_path, monkeypatch):  # final review Important 2
    real = engine.evaluate
    monkeypatch.setattr(engine, "evaluate", lambda *a: (time.sleep(0.3), real(*a))[1])
    c = make_coordinator(replace(A, max_rounds=3), [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3)], tmp_path)
    s = asyncio.run(c.run_async())  # real time: evaluation runs on a worker thread
    ev = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text().splitlines()]
    kinds = [e["event"] for e in ev]
    first_apply = kinds.index("apply")
    assert "job_start" in kinds[first_apply:kinds.index("eval", first_apply)], kinds[first_apply - 3:first_apply + 8]


# ---- prefetching the next job's data (network design, section 4) ----
class Prefetching(SimDevice):
    """A simulated device that accepts prefetches (as network devices do) and records what it was given."""

    async def prefetch(self, job, batch, chunk):
        self.__dict__.setdefault("pre", {})[job] = (batch["x"].clone(), chunk["x"].clone())


P = replace(A, target_seconds=0.15, checkpoint_every=1, max_rounds=4)


def _applied_samples(ev, upto=None):
    done = {j["job"] for a in of(ev, "apply") if upto is None or a["round"] <= upto for j in a["jobs"]}
    return sum(e["n_samples"] for e in ev if e["event"] in ("probe", "job") and e.get("job") in done)


def test_next_job_is_reserved_while_the_current_one_trains(tmp_path):
    devs = [dev("a", cls=Prefetching), dev("b", cls=Prefetching)]
    c, s, ev = run(P, devs, tmp_path)
    reserved = of(ev, "reserved")
    assert reserved
    setup = build_run(P)
    started = {e["job"]: e for e in of(ev, "job_start")}
    for r in reserved:
        i = ev.index(r)
        before = [e for e in ev[:i] if e.get("device") == r["device"] and e["event"] in ("job", "result")]
        assert before and before[-1]["event"] == "job", "reserved outside a running job"
        if r["job"] in started:  # it ran: on exactly the samples the device was given early
            x_batch, x_chunk = next(d for d in devs if d.device_id == r["device"]).pre[r["job"]]
            probe_e = next(e for e in ev if e["event"] == "probe" and e["job"] == r["job"])
            job_e = next(e for e in ev if e["event"] == "job" and e["job"] == r["job"])
            assert torch.equal(setup.x[torch.tensor(load_samples(s.run_dir, probe_e))], x_batch)
            assert torch.equal(setup.x[torch.tensor(load_samples(s.run_dir, job_e))], x_chunk)
    assert any(r["job"] in started for r in reserved)
    result = compare(s.run_dir)
    assert result["max_rel_err"] == 0.0 and set(result["per_round"].values()) == {0.0}, result


def test_unused_reservation_goes_back_to_the_pool(tmp_path):
    c, s, ev = run(P, [dev("a", cls=Prefetching), dev("b", cls=Prefetching)], tmp_path)
    started = {e["job"] for e in of(ev, "job_start")}
    unused = [e for e in of(ev, "reserved") if e["job"] not in started]
    assert unused
    assert sorted(e["job"] for e in of(ev, "discarded") if e["reason"] == "unused_prefetch") == sorted(e["job"] for e in unused)
    assert c._inflight == {} and c._reserved == {} and c.versions == {}
    assert c.pool.epoch == 0, "the test needs a run inside one epoch"
    assert len(c.pool.state()["remaining"]) == len(build_run(P).train_idx) - _applied_samples(ev)  # nothing lost


class PrefetchingCrasher(Prefetching):
    run_task = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd >= 9 and not self.run_task.done():
            self.run_task.cancel()  # the host dies mid-job, with jobs reserved
            await asyncio.sleep(1)
        return await super().train(rnd, chunk, hyper, **kw)


def test_reservation_survives_a_checkpoint(tmp_path):  # Review Focus 4
    cfg = replace(P, max_rounds=8)
    crasher = dev("b", cls=PrefetchingCrasher)

    async def crash():
        c1 = make_coordinator(cfg, [dev("a", cls=Prefetching), crasher], tmp_path)
        crasher.run_task = task = asyncio.ensure_future(c1.run_async())
        with pytest.raises(asyncio.CancelledError):
            await task
        return c1

    c1, _ = run_virtual(crash())
    run_dir = c1.log.dir
    ev = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    ckpt_at = max(i for i, e in enumerate(ev) if e["event"] == "checkpoint")
    version = ev[ckpt_at]["round"]
    assert any(e["event"] == "reserved" for e in ev[:ckpt_at])
    state = json.loads((run_dir / "checkpoints" / f"round-{version:05d}.json").read_text())
    assert state["pool"]["epoch"] == 0
    assert len(state["pool"]["remaining"]) == len(build_run(cfg).train_idx) - _applied_samples(ev, upto=version)

    c2, s, ev2 = run(cfg, [dev("a", cls=Prefetching), dev("b", cls=Prefetching)], tmp_path, resume_from=run_dir)
    numbers = [e["job"] for e in of(ev2, "job_start")] + [e["job"] for e in of(ev2, "reserved")
                                                         if e["job"] not in {x["job"] for x in of(ev2, "job_start")}]
    resumed_at = next(i for i, e in enumerate(ev2) if e["event"] == "run_resumed")
    new = {e["job"] for e in ev2[resumed_at:] if e["event"] in ("job_start", "reserved")}
    old = {e["job"] for e in ev2[:resumed_at] if e["event"] in ("job_start", "reserved")}
    assert new and not new & old, "job numbers repeat after the resume"
    assert s.stopped_by == "max_rounds" and compare(run_dir)["max_rel_err"] == 0.0


def test_dropped_device_cancels_its_reservation(tmp_path):
    c, s, ev = run(P, [dev("a", cls=Prefetching), dev("b", cls=Prefetching, drop_rounds={2}, drop_phase="train")],
                   tmp_path)
    (drop,) = of(ev, "dropped")
    assert (drop["job"], drop["device"]) == (2, "b")
    mine = [e["job"] for e in of(ev, "reserved") if e["device"] == "b"]
    assert mine and [e["job"] for e in of(ev, "discarded") if e["device"] == "b"] == mine
    assert c._inflight == {} and c._reserved == {}


def test_sim_devices_without_prefetch_are_unchanged(tmp_path):
    c, s, ev = run(P, [dev("a"), dev("b")], tmp_path)
    assert of(ev, "reserved") == [] and s.stopped_by == "max_rounds"


class SlowPrefetching(Prefetching):
    async def prefetch(self, job, batch, chunk):
        await asyncio.sleep(1000)  # still on its way when the run ends
        await super().prefetch(job, batch, chunk)


def test_prefetches_still_on_their_way_end_with_the_run(tmp_path):  # final review C1
    """A prefetch finishing after the run would write into the next run's store and log."""
    c, s, ev = run(P, [dev("a", cls=SlowPrefetching), dev("b", cls=SlowPrefetching)], tmp_path)
    assert of(ev, "reserved")
    assert not c._sending


def test_async_refuses_an_lr_schedule(tmp_path):                         # final review I3
    with pytest.raises(ValueError, match="sync"):
        AsyncCoordinator(replace(A, lr_schedule="cosine"), [], tmp_path)


def test_async_eval_events_carry_validation_metrics(tmp_path):
    c, s, ev = run(replace(A, val_fraction=0.2), [dev("a"), dev("b")], tmp_path)
    assert of(ev, "eval") and all("val_loss" in e for e in of(ev, "eval"))


def test_async_stop_considers_the_forced_update_for_best(tmp_path):  # Review Focus 5
    c, s, ev = run(replace(A, buffer=3, max_rounds=10, val_fraction=0.2), [dev("a"), dev("b", cls=Stopper)], tmp_path)
    forced = of(ev, "eval")[-1]  # the evaluation after the forced apply
    best = RunLog.read_best(s.run_dir)[2]
    assert forced["round"] == 1 and best["val_loss"] <= forced["val_loss"] and s.best_round == best["round"]
    assert (best["round"] == 1) == (forced["val_loss"] < of(ev, "best")[0]["val_loss"])


def test_async_patience(tmp_path):  # lr = 0 is exact here (async adds weighted deltas, and every delta is 0)
    c, s, ev = run(replace(A, val_fraction=0.2, lr=0.0, patience=2, max_rounds=20), [dev("a"), dev("b")], tmp_path)
    assert (s.stopped_by, s.rounds, s.best_round) == ("patience", 2, 0)


def test_async_dropout_replays(tmp_path):
    from host.experiments.replay import replay_async
    cfg = replace(A, model="gpt-tiny", optimizer="adamw", lr=1e-3, dropout=0.2, test_fraction=0.1, verify_every=1)
    c, s, ev = run(cfg, [dev("a"), dev("b")], tmp_path)
    assert all(e["ok"] for e in of(ev, "verify")) and all("seed" in e for e in of(ev, "probe"))
    replayed = replay_async(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compress_uploads"])
def test_async_float16_replays_exactly(tmp_path, compress):
    from host.experiments.replay import replay_async
    c, s, ev = run(replace(A, weights="float16", max_rounds=6, compress_uploads=compress), [dev("a"), dev("b")], tmp_path)
    replayed = replay_async(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)
